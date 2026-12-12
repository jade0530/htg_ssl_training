"""Evaluate frozen per-cell representations with matched Leiden clustering."""
import argparse
import copy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import resource
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import torch
from torch_geometric.loader import DataLoader
import yaml

from clustering_figures import comparison, plot_embedding
from expression import CPM_SCALE, bundle_expression_layer
from hierarchical import FrozenHierarchy, reference_groups
from model import Cells, HGT, VARIANTS
from prepare import reactome, write_json
from train import context_encoding


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_bundle(path):
    cells = pd.read_csv(path / 'cells.csv', dtype=str, keep_default_na=False)
    genes = pd.read_csv(path / 'genes.csv', dtype=str, keep_default_na=False)
    id_column = next((column for column in ('soma_joinid', 'cell_id') if column in cells), None)
    if id_column is None or (cells[id_column] == '').any() or cells[id_column].duplicated().any():
        raise ValueError('Evaluation needs nonempty, unique cell identifiers.')
    cells.insert(0, '_evaluation_id', cells[id_column])
    counts = sparse.load_npz(path / 'counts.npz').tocsr()
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    if counts.shape != (len(cells), len(genes)) or genes.feature_id.duplicated().any():
        raise ValueError('Sparse count coordinates must match the cell and unique gene tables.')
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError('Expected finite, nonnegative expression.')
    return counts, cells, genes


def load_checkpoint(variant, spec, default_data, device):
    path = Path(spec['checkpoint'])
    state = torch.load(path, map_location='cpu', weights_only=True)
    config = copy.deepcopy(state['config'])
    graph = config['graph']
    hierarchical = config.get('hierarchical_encoder', {}).get('enabled', False)
    if hierarchical != (variant == 'H1'):
        raise ValueError(f'{variant} does not match the checkpoint hierarchy settings.')
    selection = graph.get('visible_gene_selection', 'random') if graph.get('visible_gene_budget') is not None else None
    expected_selection = {'C0-B': 'random', 'C0-C': 'learned'}.get(variant)
    if (selection != expected_selection
            or (graph['fi_mode'], graph['fi_relation_mode']) != VARIANTS['C0' if hierarchical else variant]):
        raise ValueError(f'{variant} graph settings do not match {path}.')
    training = Path(spec.get('training_data', default_data))
    hashes = state['input_hashes']
    for filename in ('genes.csv', 'cells.csv', 'provenance.json'):
        if sha256(training / filename) != hashes[filename]:
            raise ValueError(f'{variant} training {filename} does not match the checkpoint.')
    genes = pd.read_csv(training / 'genes.csv', dtype=str, keep_default_na=False)
    cells = pd.read_csv(training / 'cells.csv', keep_default_na=False)
    rows = np.flatnonzero(cells.split == 'train')
    if not len(rows):
        raise ValueError(f'{variant} has no verified training rows.')
    vocab = state.get('context_vocabularies')
    if vocab is None:
        _, vocab = context_encoding(cells, rows)
    adjacency = {}
    if graph['fi_mode'] != 'none':
        adjacency, fi_info = reactome(Path(spec['fi']), genes)
        if fi_info['sha256'] != state['fi']['sha256']:
            raise ValueError(f'{variant} FI file differs from its checkpoint.')
    model = HGT(len(genes), [len(values) + 2 for values in vocab.values()], config)
    if hierarchical:
        model = FrozenHierarchy(model, config)
    model.load_state_dict(state['model'], strict=True)
    config['mask']['enabled'] = False
    for augmentation in config['augmentation'].values():
        augmentation['enabled'] = False
    return {
        'model': model.eval().to(device), 'config': config, 'adjacency': adjacency,
        'vocabulary': vocab, 'gene_ids': pd.Index(genes.feature_id),
        'training_datasets': set(state.get('training_datasets', cells.dataset_id.iloc[rows].astype(str))),
        'checkpoint': str(path), 'checkpoint_sha256': sha256(path),
        'parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def common_rows(counts, cells, methods, eval_genes, cfg):
    candidate = np.ones(len(cells), dtype=bool)
    if cfg['split'] != 'all':
        candidate &= cells.split.eq(cfg['split']).to_numpy()
    exclusions = pd.DataFrame({'cell_id': cells._evaluation_id, 'requested_split': candidate})
    empty_counts = counts.getnnz(axis=1) == 0
    exclusions['empty_counts'] = empty_counts
    candidate &= ~empty_counts
    for variant, method in methods.items():
        mapping = method['gene_ids'].get_indexer(eval_genes)
        method['mapping'] = mapping
        missing = mapping < 0
        incompatible = counts[:, missing].getnnz(axis=1) > 0 if missing.any() else np.zeros(len(cells), bool)
        excludes = cells.dataset_id.isin(method['training_datasets']).to_numpy() if cfg['held_out'] else np.zeros(len(cells), bool)
        exclusions[f'{variant}_unmapped_detected_gene'] = incompatible
        exclusions[f'{variant}_training_dataset'] = excludes
        candidate &= ~(incompatible | excludes)
    rows = np.flatnonzero(candidate)
    maximum = cfg.get('max_cells')
    if maximum is not None and len(rows) > maximum:
        rows = np.sort(np.random.default_rng(cfg['seed']).choice(rows, maximum, replace=False))
    exclusions['included'] = np.isin(np.arange(len(cells)), rows)
    return rows, exclusions


@torch.no_grad()
def extract(counts, cells, rows, method, batch_size, device, return_original=False, expression_layer='raw'):
    config, model = method['config'], method['model']
    model.eval()
    mapping = method['mapping']
    coo = counts[rows].tocoo(copy=False)
    present = mapping[coo.col] >= 0
    aligned = sparse.csr_matrix(
        (coo.data[present], (rows[coo.row[present]], mapping[coo.col[present]])),
        shape=(len(cells), len(method['gene_ids'])),
    )
    context = np.zeros((len(cells), 2), dtype=np.int64)
    for i, column in enumerate(('tissue', 'disease')):
        if column in cells:
            context[:, i] = cells[column].map(method['vocabulary'][column]).fillna(0).to_numpy()
    cell_keys = cells.soma_joinid.to_numpy(dtype=np.int64) if config.get('data', {}).get('train_fraction') is not None else None
    dataset = Cells(aligned, context, rows, method['adjacency'], config, cell_keys=cell_keys,
                    expression_layer=expression_layer)
    hgt = model.hgt if isinstance(model, FrozenHierarchy) else model
    embeddings = np.empty((len(rows), config['model']['hidden_dim']), dtype=np.float32)
    cursor = 0
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        genes = batch['gene']
        vectors = hgt.encode(genes.gene_id, genes.expression, genes.status,
                               batch['cell'].context, batch.edge_index_dict)
        stop = cursor + batch.num_graphs
        embeddings[cursor:stop] = vectors.cpu().numpy()
        cursor = stop
    if cursor != len(rows) or not np.isfinite(embeddings).all():
        raise ValueError('Embedding extraction returned incomplete or non-finite results.')
    if isinstance(model, FrozenHierarchy):
        groups = reference_groups(cells.iloc[rows], model.graph['neighbor_scope'],
                                  model.graph.get('study_column', 'dataset_id'))
        bank = model.build_bank(torch.as_tensor(embeddings, device=device), groups)
        refined = np.empty_like(embeddings)
        for start in range(0, len(rows), batch_size):
            stop = min(start + batch_size, len(rows))
            _, updated = model.encode(bank, torch.arange(start, stop))
            refined[start:stop] = updated.cpu().numpy()
        if not np.isfinite(refined).all():
            raise ValueError('GraphSAGE returned non-finite embeddings.')
        return (refined, embeddings) if return_original else refined
    return embeddings


def expression_pca(counts, genes, methods, cfg, expression_layer='raw'):
    common = np.ones(counts.shape[1], dtype=bool)
    for method in methods.values():
        common &= method['mapping'] >= 0
    if not common.any():
        raise ValueError('PCA needs a nonempty shared gene vocabulary.')
    matrix = counts[:, common].astype(np.float32)
    if expression_layer == 'normalized':
        matrix.data *= CPM_SCALE
    else:
        library_size = np.asarray(counts.sum(1)).ravel()
        matrix = matrix.multiply((CPM_SCALE / library_size)[:, None]).tocsr()
    np.log1p(matrix.data, out=matrix.data)
    # Rank by variance of log-normalized expression, including observed zeros.
    variance = np.asarray(matrix.power(2).mean(0) - np.square(matrix.mean(0))).ravel()
    ranked = np.argsort(-variance, kind='stable')
    selected = ranked[variance[ranked] > 0][:cfg['pca']['highly_variable_genes']]
    components = min(cfg['pca']['components'], len(selected) - 1, matrix.shape[0] - 1)
    if components < 1:
        raise ValueError('PCA requires two or more variable genes and evaluation cells.')
    embeddings = sc.pp.pca(matrix[:, selected], n_comps=components, svd_solver='arpack',
                           zero_center=True, random_state=cfg['seed'])
    return embeddings, genes[common][selected].tolist()


def cluster(embedding, cfg, umap=False):
    data = ad.AnnData(shape=(len(embedding), 0))
    data.obsm['X_rep'] = embedding
    k = min(cfg['n_neighbors'], len(data))
    backend = cfg['neighbor_backend']
    sc.pp.neighbors(data, use_rep='X_rep', n_neighbors=k, metric=cfg['metric'],
                    transformer=None if backend == 'auto' else backend, random_state=cfg['seed'])
    sc.tl.leiden(data, resolution=cfg['resolution'], random_state=cfg['seed'],
                 key_added='leiden', flavor='igraph', n_iterations=2, directed=False)
    if umap:
        sc.tl.umap(data, random_state=cfg['seed'], init_pos='random')
    return data, k


def label_metrics(labels, clusters, usable):
    usable = np.asarray(usable, dtype=bool)
    labels = np.asarray(labels)[usable]
    annotated_types = len(np.unique(labels))
    result = {'n_annotated_cells': len(labels), 'n_cell_types': annotated_types,
              'annotation_pct': 100 * len(labels) / len(clusters),
              'n_clusters': len(np.unique(clusters)), 'ari': None, 'nmi': None}
    if annotated_types >= 2:
        predicted = np.asarray(clusters)[usable]
        result.update(ari=adjusted_rand_score(labels, predicted),
                      nmi=normalized_mutual_info_score(labels, predicted))
    return result


def evaluate(cfg, output):
    start = time.perf_counter()
    path = Path(cfg['data'])
    if cfg['held_out'] and not cfg['models']:
        raise ValueError('Held-out evaluation requires a checkpoint to verify dataset separation.')
    if cfg.get('max_cells') is not None and cfg['max_cells'] < 3:
        raise ValueError('Evaluation subsampling requires at least three cells.')
    if (cfg['n_neighbors'] < 2 or cfg['resolution'] <= 0 or cfg['min_study_cells'] < 3
            or cfg['min_study_cell_types'] < 2):
        raise ValueError('Require at least two neighbours, three study cells, two study cell types and positive resolution.')
    bundle_info = json.loads((path / 'provenance.json').read_text())
    expression_layer = bundle_expression_layer(bundle_info)
    counts, cells, genes = read_bundle(path)
    if 'dataset_id' not in cells or cells.dataset_id.eq('').any():
        raise ValueError('Evaluation requires dataset IDs for every cell.')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device'] == 'auto' else cfg['device'])
    torch.set_num_threads(cfg.get('cpu_threads', 2))
    methods = {variant: load_checkpoint(variant, spec, path, 'cpu')
               for variant, spec in cfg['models'].items()}
    rows, exclusions = common_rows(counts, cells, methods, pd.Index(genes.feature_id), cfg)
    output.mkdir(parents=True, exist_ok=False)
    exclusions.to_csv(output / 'cell_selection.csv', index=False)
    (output / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    if len(rows) < 3:
        raise ValueError('Fewer than three common evaluation cells. See cell_selection.csv.')
    metadata = cells.iloc[rows].set_index('_evaluation_id').copy()
    metadata.index.name = 'evaluation_id'
    for column in ('cell_type', 'cell_type_ontology_term_id', 'tissue', 'disease'):
        if column not in metadata:
            metadata[column] = ''
    labels = metadata.cell_type.str.strip()
    usable = ~labels.str.casefold().isin({s.casefold() for s in cfg['missing_cell_types']} | {''})
    metadata['usable_cell_type'] = usable
    metadata.to_csv(output / 'evaluation_cells.csv')
    result = ad.AnnData(obs=metadata)
    studies = list(metadata.groupby('dataset_id', sort=True).indices.items())
    global_rows, study_rows, assessments = [], [], []
    for dataset, positions in studies:
        types = labels.iloc[positions][usable.iloc[positions]].nunique()
        reason = ('insufficient_cells' if len(positions) < cfg['min_study_cells'] else
                  'insufficient_cell_types' if types < cfg['min_study_cell_types'] else 'eligible')
        assessments.append({'dataset_id': dataset, 'n_cells': len(positions), 'n_cell_types': types, 'status': reason})

    overlap = {variant: sorted(set(metadata.dataset_id) & method['training_datasets'])
               for variant, method in methods.items()}
    scope = ('held_out_datasets' if cfg['held_out'] else
             'includes_training_datasets' if any(overlap.values()) else 'held_out_check_disabled')
    pca_genes = None
    for variant in [*methods, *(['PCA'] if cfg['pca']['enabled'] else [])]:
        method = methods.get(variant)
        if method is None:
            embedding, pca_genes = expression_pca(counts[rows], pd.Index(genes.feature_id), methods, cfg,
                                                  expression_layer)
        else:
            method['model'].to(device)
            if variant == 'H1':
                embedding, original = extract(counts, cells, rows, method, cfg['batch_size'], device,
                                              return_original=True, expression_layer=expression_layer)
                result.obsm['X_H1_hgt'] = original
            else:
                embedding = extract(counts, cells, rows, method, cfg['batch_size'], device,
                                    expression_layer=expression_layer)
            method['model'].to('cpu')
        result.obsm[f'X_{variant}'] = embedding
        clustered, k = cluster(embedding, cfg, umap=True)
        result.obsm[f'X_umap_{variant}'] = clustered.obsm['X_umap']
        assignments = clustered.obs['leiden'].to_numpy().astype(str)
        result.obs[f'leiden_{variant}'] = pd.Categorical(assignments)
        base = {'model': variant, 'checkpoint': method['checkpoint'] if method else '',
                'checkpoint_sha256': method['checkpoint_sha256'] if method else '',
                'parameters': method['parameters'] if method else None,
                'data_split': cfg['split'], 'evaluation_scope': scope,
                'held_out_verified': bool(cfg['held_out']),
                'encoder_reference_scope': (
                    f"transductive_{method['model'].graph['neighbor_scope']}" if variant == 'H1' else ''
                ),
                'embedding_dim': embedding.shape[1], 'seed': cfg['seed'],
                'metric': cfg['metric'], 'resolution': cfg['resolution'],
                'neighbor_backend': cfg['neighbor_backend']}
        global_rows.append({**base, 'n_neighbors': k, 'n_cells': len(embedding),
                            **label_metrics(labels, assignments, usable)})
        figures = output / 'figures' / variant
        figures.mkdir(parents=True)
        cluster_metadata = metadata.assign(cell_type=labels.where(usable, 'Unannotated'),
                                           leiden=assignments)
        composition = pd.crosstab(assignments[usable], labels[usable])
        pd.Series(assignments).value_counts().rename_axis('cluster').rename('n_cells').to_csv(
            output / f'cluster_sizes_{variant}.csv')
        composition.to_csv(output / f'cluster_composition_{variant}.csv')
        plot_embedding(result.obsm[f'X_umap_{variant}'], cluster_metadata, composition, figures)
        for (dataset, positions), assessment in zip(studies, assessments):
            if len(positions) < cfg['min_study_cells']:
                continue
            # Clustering for size-eligible datasets is independent of label availability.
            local, k_local = cluster(embedding[positions], cfg)
            if assessment['status'] == 'eligible':
                study_rows.append({**base, 'dataset_id': dataset, 'n_neighbors': k_local, 'n_cells': len(positions),
                                   **label_metrics(labels.iloc[positions], local.obs.leiden, usable.iloc[positions])})
    if not global_rows:
        raise ValueError('Enable at least one checkpoint or PCA.')
    result.write_h5ad(output / 'embeddings.h5ad', compression='gzip')
    global_metrics = pd.DataFrame(global_rows)
    study_metrics = pd.DataFrame(study_rows, columns=[*global_metrics.columns, 'dataset_id'])
    global_metrics.to_csv(output / 'metrics.csv', index=False)
    study_metrics.to_csv(output / 'metrics_by_study.csv', index=False)
    pd.DataFrame(assessments).to_csv(output / 'study_eligibility.csv', index=False)
    study_metrics.groupby('model').agg(n_studies=('dataset_id', 'size'), ari=('ari', 'mean'),
                                      nmi=('nmi', 'mean')).to_csv(output / 'study_macro_average.csv')
    if pca_genes is not None:
        pd.Series(pca_genes, name='feature_id').to_csv(output / 'pca_genes.csv', index=False)
    comparison(global_metrics, output / 'figures' / 'ari_nmi_comparison.png')
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(output / 'run.json', {
        'elapsed_seconds': time.perf_counter() - start,
        'peak_process_rss_bytes': peak_rss if sys.platform == 'darwin' else 1024 * peak_rss,
        'input_provenance': bundle_info,
        'device': str(device), 'scanpy_version': version('scanpy'),
        'cell_type_ontology_ids_available': bool(metadata.cell_type_ontology_term_id.ne('').any()),
        'training_dataset_counts': {variant: len(method['training_datasets']) for variant, method in methods.items()},
        'evaluated_datasets': sorted(metadata.dataset_id.unique()),
        'training_dataset_overlap': overlap,
    })
    return global_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    arguments = parser.parse_args()
    print(evaluate(yaml.safe_load(arguments.config.read_text()), arguments.output).to_string(index=False))


if __name__ == '__main__':
    main()
