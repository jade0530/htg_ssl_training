"""Inspect a pinned Census release, then fetch a bounded sparse pilot."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from shutil import copyfileobj
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml

from expression import EXPRESSION_LAYERS, add_expression_qc

KEYWORDS = ('cancer carcinoma melanoma tumor tumour lymphoma leukemia leukaemia '
            'glioma sarcoma neoplasm malignancy malignant adenocarcinoma').split()
GONDAL_TITLE = 'integrated cancer cell-specific single-cell rna-seq datasets of immune checkpoint blockade-treated patients'
GONDAL_DOIS = ('10.1038/s41597-025-04381-6', '10.5281/zenodo.10407125',
               '10.5281/zenodo.14511579', '10.5281/zenodo.14036112')
FI_RELEASE = 'FIsInGene_04142025_with_annotations.txt.zip'
FI_URL = 'https://reactome.org/download/tools/ReactomeFIs/' + FI_RELEASE
OBS = ['soma_joinid', 'dataset_id', 'donor_id', 'tissue', 'tissue_ontology_term_id',
       'disease', 'disease_ontology_term_id', 'assay', 'assay_ontology_term_id',
       'cell_type', 'cell_type_ontology_term_id', 'is_primary_data', 'raw_sum', 'nnz']


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + '\n')


def batches(table, columns, query=None):
    for chunk in table.read(column_names=columns, value_filter=query):
        yield chunk.to_pandas()


def groups(ids, size):
    # Bound each SOMA value filter independently of cohort size.
    for offset in range(0, len(ids), size):
        yield ids[offset:offset + size]


def select(census, cfg, release, output):
    data = cfg['data']
    organism = census['census_data']['homo_sapiens']
    fields = set(organism.obs.schema.names)
    pattern = '|'.join(map(re.escape, data.get('cancer_keywords', KEYWORDS)))
    candidate_ids = set()
    all_assays = Counter()
    group_counts = Counter()
    dimensions = ['dataset_id', 'disease', 'assay', 'is_primary_data']
    for frame in batches(organism.obs, dimensions):
        group_counts.update(frame.groupby(dimensions, observed=True, dropna=False).size().to_dict())
        all_assays.update(frame.assay.value_counts().to_dict())
        if data['cancer_associated_only']:
            frame = frame[frame.disease.str.contains(pattern, case=False, na=False)]
        candidate_ids.update(frame.dataset_id.unique())
    manifest = census['census_info']['datasets'].read().concat().to_pandas()
    manifest = manifest[manifest.dataset_id.isin(candidate_ids)].copy()
    confirmed = dict(data.get('confirmed_gondal_exclusions', {}))
    if any(not str(evidence).strip() for evidence in confirmed.values()):
        raise ValueError('Document evidence for every manually confirmed exclusion.')
    ambiguous = {}
    if data['exclude_studies']:
        verified_fields = [col for col in manifest if any(
            term in col for term in ('title', 'name', 'citation', 'doi', 'url')
        )]
        for row in manifest.to_dict('records'):
            evidence = {key: str(row[key]) for key in verified_fields}
            combined = ' '.join(evidence.values()).lower()
            if GONDAL_TITLE in combined or any(doi in combined for doi in GONDAL_DOIS):
                confirmed[row['dataset_id']] = evidence
            elif 'gondal' in combined:
                ambiguous[row['dataset_id']] = evidence
    else:
        verified_fields = []
        confirmed = {}
    eligible_ids = sorted(candidate_ids - set(confirmed))
    stages = defaultdict(lambda: {'cells': 0, 'datasets': set()})
    assay_cells, disease = Counter(), Counter()
    assay_datasets = defaultdict(set)
    seed = cfg['experiment']['seed']
    rng = np.random.default_rng(seed)
    limit = data['pilot_max_cells']
    columns = [col for col in OBS if col in fields]
    required = {'soma_joinid', 'dataset_id', 'assay', 'disease', 'is_primary_data'}
    if not required <= fields:
        raise ValueError(f'Missing Census metadata columns: {required - fields}')

    def record(stage, frame):
        stages[stage]['cells'] += int(frame.cells.sum())
        stages[stage]['datasets'].update(frame.dataset_id.unique())

    primary_query = 'is_primary_data == True' if data['primary_data_only'] else None
    assay_query = 'assay in ' + json.dumps(data['assays'])
    frame = pd.DataFrame([(*values, count) for values, count in group_counts.items()],
                         columns=[*dimensions, 'cells'])
    record('all_human_observations', frame)
    frame = frame[frame.dataset_id.isin(candidate_ids)]
    record('cancer_datasets', frame)
    frame = frame[frame.dataset_id.isin(eligible_ids)]
    record('after_study_exclusion', frame)
    if data['primary_data_only']:
        frame = frame[frame.is_primary_data]
    record('after_primary_filter', frame)
    frame = frame[frame.assay.isin(data['assays'])]
    record('after_exact_assay_filter', frame)
    assay_cells.update(frame.groupby('assay', observed=True).cells.sum().to_dict())
    disease.update(frame.groupby('disease', observed=True).cells.sum().to_dict())
    for assay, by_assay in frame.groupby('assay', observed=True):
        assay_datasets[assay].update(by_assay.dataset_id.unique())
    final_ids = sorted(stages['after_exact_assay_filter']['datasets'])
    split_column = data['split_by']
    if split_column not in {'dataset_id', 'collection_id'}:
        raise ValueError('Choose dataset_id or collection_id for a group-disjoint split.')
    if split_column not in manifest:
        raise ValueError(f'Census manifest has no {split_column}.')
    grouping = manifest.set_index('dataset_id', drop=False).loc[final_ids, split_column]
    keys = sorted(grouping.unique())
    validation_fraction = data.get('validation_fraction', 0.2)
    val_size = min(len(keys) - 1, max(1, round(len(keys) * validation_fraction)))
    if len(keys) < 2 or limit < 2 or not 0 < validation_fraction < 1:
        raise ValueError('Pilot needs at least two split groups, two cells and a valid validation fraction.')
    validation = set(rng.permutation(keys)[:val_size])
    records = []
    for split in ('train', 'validation'):
        split_ids = sorted(i for i in final_ids if (grouping[i] in validation) == (split == 'validation'))
        valid_cells = max(1, min(limit - 1, round(limit * validation_fraction)))
        cap = valid_cells if split == 'validation' else limit - valid_cells
        sample = pd.DataFrame()
        for ids in groups(split_ids, size=300):
            query = ' and '.join(filter(None, ('dataset_id in ' + json.dumps(ids),
                                               assay_query, primary_query)))
            for frame in batches(organism.obs, columns, query):
                frame['_priority'] = rng.random(len(frame))
                sample = pd.concat([sample, frame.nsmallest(cap, '_priority')], ignore_index=True)
                sample = sample.nsmallest(cap, '_priority')
        sample['split'] = split
        records.append(sample.drop(columns='_priority'))
    sample = pd.concat(records, ignore_index=True).sort_values('soma_joinid')
    report = {
        'census_release': release, 'selection_unit': 'dataset_id',
        'cancer_keywords': data.get('cancer_keywords', KEYWORDS),
        'stage_counts': {k: {'cells': v['cells'], 'datasets': len(v['datasets'])}
                         for k, v in stages.items()},
        'observed_human_assays': dict(all_assays),
        'retained_assays': {a: {'cells': assay_cells[a], 'datasets': len(assay_datasets[a])}
                            for a in data['assays']},
        'disease_counts': dict(disease), 'candidate_dataset_ids': sorted(candidate_ids),
        'final_dataset_ids': final_ids,
        'gondal': {'confirmed_in_candidates': {i: confirmed[i] for i in confirmed.keys() & candidate_ids},
                   'ambiguous_not_excluded': ambiguous, 'manifest_fields_reviewed': verified_fields},
        'missing_optional_obs_columns': sorted(set(OBS) - fields),
        'unresolved': [
            'Keyword matching may miss cancer datasets with generic disease labels.',
            'Census release manifest metadata cannot establish absence of subject or source-cohort overlap with Gondal et al.',
        ],
        'split_by': split_column, 'pilot_seed': seed,
        'validation_dataset_ids': sorted(grouping[grouping.isin(validation)].index),
        'primary_data_only': data['primary_data_only'],
        'pilot_counts': sample.groupby('split').size().to_dict(),
    }
    sample.to_csv(output / 'selected_cells.csv', index=False)
    manifest.to_csv(output / 'candidate_datasets.csv', index=False)
    write_json(output / 'selection_report.json', report)
    return report


def fetch(census, cli, selection, output):
    import cellxgene_census
    from scipy import sparse

    layer = cli.expression_layer
    obs_columns = ['soma_joinid', 'raw_sum', 'nnz'] if layer == 'normalized' else ['soma_joinid']
    rows = pd.read_csv(selection / 'selected_cells.csv', keep_default_na=False)
    limit = cli.max_cells
    if limit is not None and not 2 <= limit <= len(rows):
        raise ValueError('--max-cells must be between 2 and the selected pilot size.')
    if limit is not None:
        quota = {'train': max(1, limit - max(1, limit // 5))}
        quota['validation'] = limit - quota['train']
        report = json.loads((selection / 'selection_report.json').read_text())
        rng = np.random.default_rng(report['pilot_seed'])
        pieces = [group.sample(n=min(len(group), quota[split]), random_state=rng)
                  for split, group in rows.groupby('split')]
        rows = pd.concat(pieces).sort_values('soma_joinid')
    if cli.chunk_size < 1 or set(rows.split) != {'train', 'validation'}:
        raise ValueError('Fetch requires a positive chunk size and both pilot splits.')
    matrices, metadata = [], []
    vocab = None
    for offset in range(0, len(rows), cli.chunk_size):
        chunk = rows.iloc[offset:offset + cli.chunk_size].set_index('soma_joinid')
        adata = cellxgene_census.get_anndata(
            census, organism='homo_sapiens', X_name=layer,
            obs_coords=chunk.index.to_numpy(), obs_column_names=obs_columns,
            var_column_names=['feature_id', 'feature_name'],
        )
        genes = adata.var[['feature_id', 'feature_name']].reset_index(drop=True)
        if vocab is not None and not vocab.equals(genes):
            raise ValueError('Census returned inconsistent gene coordinates between chunks.')
        vocab = genes
        matrices.append(sparse.csr_matrix(adata.X))
        chunk = chunk.loc[adata.obs.soma_joinid].reset_index()
        for column in obs_columns[1:]:
            chunk[column] = adata.obs[column].to_numpy()
        metadata.append(chunk)
    counts = sparse.vstack(matrices, format='csr')
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    if not np.all(np.isfinite(counts.data)) or np.any(counts.data < 0):
        raise ValueError('Invalid Census expression.')
    meta = pd.concat(metadata, ignore_index=True)
    add_expression_qc(meta, counts, layer)
    keep = meta.detected_gene_count > 0
    if set(meta.loc[keep, 'split']) != {'train', 'validation'}:
        raise ValueError('Both splits need at least one nonempty expression profile.')
    if vocab.feature_id.duplicated().any():
        raise ValueError('Census returned duplicate stable gene IDs.')
    sparse.save_npz(output / 'counts.npz', counts[keep.to_numpy()])
    vocab.to_csv(output / 'genes.csv', index=False)
    meta.loc[keep].to_csv(output / 'cells.csv', index=False)
    report = json.loads((selection / 'selection_report.json').read_text())
    write_json(output / 'provenance.json', {
        'census_release': report['census_release'], 'split_by': report['split_by'], 'expression_layer': layer,
        'pilot_seed': report['pilot_seed'], 'source_datasets': sorted(meta.loc[keep, 'dataset_id'].unique()),
        'zero_count_rows_removed': int((~keep).sum()),
        'selection_report_sha256': hashlib.sha256((selection / 'selection_report.json').read_bytes()).hexdigest(),
    })


def reactome(path, genes):
    # Only exact stable IDs or unambiguous Census symbols map to the vocabulary.
    lookup = {key: i for i, key in enumerate(genes.feature_id)}
    symbols = genes.feature_name
    unique_symbols = ~symbols.duplicated(keep=False)
    lookup.update({key: i for i, key in enumerate(symbols)
                   if key and unique_symbols.iat[i] and key not in lookup})
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, compression='infer')
    names = {re.sub(r'[^a-z0-9]', '', c.lower()): c for c in table.columns}
    endpoints = next(((names[a], names[b]) for a, b in (
        ('gene1', 'gene2'), ('genea', 'geneb'), ('source', 'target')
    ) if a in names and b in names), None)
    if endpoints is None:
        raise ValueError(f'Unknown Reactome FI endpoint columns: {list(table.columns)}')
    pairs = set()
    mapped = 0
    for a, b in table[list(endpoints)].itertuples(index=False, name=None):
        a, b = lookup.get(a.strip()), lookup.get(b.strip())
        if a is not None and b is not None:
            mapped += 1
            if a != b:
                pairs.add(tuple(sorted((a, b))))
    if not pairs:
        raise ValueError('No non-self Reactome FI pairs mapped to the vocabulary.')
    adjacency = defaultdict(set)
    for a, b in pairs:
        adjacency[a].add(b)
        adjacency[b].add(a)
    with path.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    return dict(adjacency), {'file': path.name, 'sha256': digest, 'rows': len(table),
                             'mapped_rows': mapped, 'unique_interactions': len(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.yaml'))
    subparsers = parser.add_subparsers(dest='command', required=True)
    select_parser = subparsers.add_parser('select')
    select_parser.add_argument('output', type=Path)
    fetch_parser = subparsers.add_parser('fetch')
    fetch_parser.add_argument('selection', type=Path)
    fetch_parser.add_argument('output', type=Path)
    fetch_parser.add_argument('--max-cells', type=int)
    fetch_parser.add_argument('--chunk-size', type=int, default=512)
    fetch_parser.add_argument('--expression-layer', choices=EXPRESSION_LAYERS, default='normalized')
    fi_parser = subparsers.add_parser('reactome')
    fi_parser.add_argument('output', type=Path)
    cli = parser.parse_args()
    if cli.command == 'reactome':
        cli.output.mkdir(parents=True, exist_ok=False)
        archive = cli.output / FI_RELEASE
        request = Request(FI_URL, headers={'User-Agent': 'curl/8.7.1'})
        with urlopen(request, timeout=30) as source, archive.open('wb') as destination:
            copyfileobj(source, destination)
        with ZipFile(archive) as handle:
            member, = [name for name in handle.namelist() if Path(name).name == FI_RELEASE[:-4]]
            (cli.output / Path(member).name).write_bytes(handle.read(member))
        write_json(cli.output / 'source.json', {'url': FI_URL, 'release': '2025-04-14'})
        return

    import cellxgene_census
    cfg = yaml.safe_load(cli.config.read_text())
    if cli.command == 'select':
        version = cellxgene_census.get_census_version_description(cfg['data']['census_version'])
        release = version['release_build']
    else:
        report = json.loads((cli.selection / 'selection_report.json').read_text())
        release = report['census_release']
    cli.output.mkdir(parents=True, exist_ok=False)
    with cellxgene_census.open_soma(census_version=release) as census:
        if cli.command == 'select':
            select(census, cfg, release, cli.output)
        else:
            fetch(census, cli, cli.selection, cli.output)


if __name__ == '__main__':
    import sys

    if sys.argv[1:2] == ['cancer-v2']:
        from cancer_v2.cli import main as cancer_v2_main

        cancer_v2_main(sys.argv[2:])
    else:
        main()
