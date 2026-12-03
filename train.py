"""Train the fixed-neighbourhood HGT baseline on a prepared sparse pilot."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch_geometric.loader import DataLoader
import yaml

from model import Cells, HGT, VARIANTS, per_cell_mean, reconstruction_loss
from prepare import reactome, write_json
from subsets import get_manifest_rows, manifest_path

STATS = ('detected_genes', 'functional_neighbours', 'candidate_fi', 'retained_fi',
         'observed_fi', 'expansion_fi', 'nodes', 'directed_edges', 'candidate_retention_pct')


def context_encoding(cells, train_rows, fixed_vocabulary=None):
    codes, vocabularies = [], {}
    for column in ('tissue', 'disease'):
        series = cells.get(column, pd.Series('', index=cells.index)).fillna('').astype(str)
        vocab = (fixed_vocabulary[column] if fixed_vocabulary is not None else
                 {value: i for i, value in enumerate(sorted(set(series.iloc[train_rows]) - {''}), 2)})
        codes.append(series.map(vocab).fillna(0).to_numpy(dtype=np.int64))
        vocabularies[column] = vocab
    return np.column_stack(codes), vocabularies


def gene_mean(counts, train_rows):
    sums = np.zeros(counts.shape[1], dtype=np.float64)
    seen = np.zeros(counts.shape[1], dtype=np.int64)
    for row in train_rows:
        start, end = counts.indptr[row:row + 2]
        ids = counts.indices[start:end]
        raw = counts.data[start:end].astype(np.float64)
        values = np.log1p(10000 * raw / raw.sum())
        sums[ids] += values
        seen[ids] += 1
    return torch.tensor(np.divide(sums, seen, out=np.full_like(sums, sums.sum() / seen.sum()),
                                  where=seen > 0), dtype=torch.float32)


def epoch_metrics(model, loader, optimizer, baseline, cfg, device):
    training = optimizer is not None
    model.train(training)
    training_cfg = cfg['training']
    bf16 = (device.type == 'cuda' and training_cfg['mixed_precision'] == 'bf16'
            and torch.cuda.is_bf16_supported())
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    sums = np.zeros(5)
    graph_stats = np.zeros(len(STATS))
    cells, targets = 0, 0
    for batch in loader:
        if cfg['evaluation']['log_graph_statistics']:
            graph_stats += batch.stats.sum(0).numpy()
        size = batch.num_graphs
        batch = batch.to(device)
        target = batch['gene'].target
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                predictions, owner, ids = model(batch)
            loss = reconstruction_loss(predictions, target, owner, size, cfg['loss'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite reconstruction loss.')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), training_cfg['gradient_clip'],
                                               error_if_nonfinite=True)
                optimizer.step()
        error = predictions.detach().float() - target
        reference = baseline[ids] - target
        scores = torch.stack((loss.detach(),
                              per_cell_mean(error.square(), owner, size),
                              per_cell_mean(error.abs(), owner, size),
                              per_cell_mean(reference.square(), owner, size),
                              per_cell_mean(reference.abs(), owner, size)))
        sums += scores.cpu().numpy() * size
        cells += size
        targets += target.numel()
    result = dict(zip(('loss', 'mse', 'mae', 'gene_mean_mse', 'gene_mean_mae'), (sums / cells).tolist()))
    if not cfg['evaluation']['compare_gene_mean_baseline']:
        result.pop('gene_mean_mse')
        result.pop('gene_mean_mae')
    result.update(cells=cells, masked_targets=targets, cells_per_second=cells / (time.perf_counter() - started))
    if cfg['evaluation']['log_graph_statistics']:
        result['mean_graph_stats'] = dict(zip(STATS, (graph_stats / cells).tolist()))
    if device.type == 'cuda' and cfg['evaluation']['log_peak_memory']:
        result['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
    return result


def run(data, output, cfg, variant=None, fi=None, device_name='auto', resume=False):
    cfg = copy.deepcopy(cfg)
    if variant:
        cfg['graph']['fi_mode'], cfg['graph']['fi_relation_mode'] = VARIANTS[variant]
    if not cfg['mask']['enabled']:
        raise ValueError('Training requires expression masking. Cells supports unmasked graphs for encoding.')
    graph, model, training = cfg['graph'], cfg['model'], cfg['training']
    if graph['fi_mode'] not in {v[0] for v in VARIANTS.values()} or graph['fi_relation_mode'] not in {'shared', 'split'}:
        raise ValueError('Invalid FI mode or relation mode.')
    if graph['max_gg_edges'] < 0 or not 0 <= cfg['mask']['probability'] <= 1:
        raise ValueError('Invalid FI edge budget or mask probability.')
    if cfg['loss']['type'] not in {'mse', 'huber'} or cfg['loss']['huber_delta'] <= 0:
        raise ValueError('Invalid loss configuration.')
    if model['hidden_dim'] % model['heads']:
        raise ValueError('Model hidden dimension must be divisible by the head count.')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device_name == 'auto' else device_name)
    if device.type == 'cpu':
        torch.set_num_threads(training.get('cpu_threads', 2))
    seed = cfg['experiment']['seed']
    files = [data / name for name in ('counts.npz', 'genes.csv', 'cells.csv', 'provenance.json')]
    counts = sparse.load_npz(files[0]).tocsr()
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    genes, cells = (pd.read_csv(p, keep_default_na=False) for p in files[1:3])
    if counts.shape != (len(cells), len(genes)) or genes.feature_id.duplicated().any():
        raise ValueError('Count coordinates do not match unique gene and cell metadata.')
    if not np.isfinite(counts.data).all() or np.any(counts.data < 0) or np.any(counts.getnnz(1) == 0):
        raise ValueError('Expected finite nonnegative raw counts and nonempty cells.')
    train_rows, val_rows = (np.flatnonzero(cells.split == split) for split in ('train', 'validation'))
    if min(len(train_rows), len(val_rows)) == 0 or len(train_rows) + len(val_rows) != len(cells):
        raise ValueError('Every cell must belong to one nonempty train or validation split.')
    data_cfg = cfg.get('data', {})
    fraction = data_cfg.get('train_fraction')
    cell_keys, fixed_vocabulary, manifest_files = None, None, []
    if fraction is not None:
        directory = Path(data_cfg.get('subsets_dir', 'data/subsets'))
        manifest_files = [manifest_path(directory, fraction), directory / 'validation.csv',
                          directory / 'manifest_info.json']
        info = json.loads(manifest_files[-1].read_text())
        if info['census_release'] != json.loads(files[3].read_text()).get('census_release'):
            raise ValueError('Manifest and prepared counts must use the same Census release.')
        train_rows, val_rows = get_manifest_rows(cells, directory, fraction)
        fixed_vocabulary = info['context_vocabularies']
        cell_keys = cells.soma_joinid.to_numpy(dtype=np.int64)
    if set(cells.dataset_id.iloc[train_rows]) & set(cells.dataset_id.iloc[val_rows]):
        raise ValueError('Dataset IDs overlap across splits.')
    if graph['fi_mode'] != 'none' and fi is None:
        raise ValueError('Provide a versioned Reactome FI file with --fi.')
    adjacency, fi_info = reactome(fi, genes) if graph['fi_mode'] != 'none' else ({}, None)
    contexts, vocabulary = context_encoding(cells, train_rows, fixed_vocabulary)
    train_set = Cells(counts, contexts, train_rows, adjacency, cfg, training=True, cell_keys=cell_keys)
    val_set = Cells(counts, contexts, val_rows, adjacency, cfg, cell_keys=cell_keys)
    baseline = gene_mean(counts, train_rows).to(device)
    torch.manual_seed(seed)
    network = HGT(len(genes), [len(values) + 2 for values in vocabulary.values()], cfg).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=training['learning_rate'],
                                  weight_decay=training['weight_decay'])
    parameters = sum(p.numel() for p in network.parameters() if p.requires_grad)
    hashes = {}
    for path in [*files, *manifest_files]:
        with path.open('rb') as handle:
            hashes[path.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    provenance = {'inputs_sha256': hashes, 'reactome': fi_info, 'device': str(device),
                  'source': json.loads(files[3].read_text()), 'parameters': parameters,
                  'torch': str(torch.__version__)}
    signature = copy.deepcopy(cfg)
    signature['training'].pop('max_epochs')
    if fraction is None:
        for key in ('train_fraction', 'subsets_dir'):
            signature.get('data', {}).pop(key, None)
    output.mkdir(parents=True, exist_ok=resume)
    checkpoint = output / 'checkpoint.pt'
    history = []
    if resume:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state['config'] != signature or state['input_hashes'] != hashes or state['fi'] != fi_info:
            raise ValueError('Resume requires the same inputs, FI and configuration except max_epochs.')
        network.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history = state['history']
    write_json(output / 'run.json', {'config': cfg, 'context_vocabularies': vocabulary, **provenance})
    val_loader = DataLoader(val_set, batch_size=training['batch_size'])
    for epoch in range(len(history), training['max_epochs']):
        torch.manual_seed(seed + epoch)
        train_set.epoch = epoch
        loader = DataLoader(train_set, batch_size=training['batch_size'], shuffle=True,
                            generator=torch.Generator().manual_seed(seed + epoch))
        train_scores = epoch_metrics(network, loader, optimizer, baseline, cfg, device)
        val_scores = epoch_metrics(network, val_loader, None, baseline, cfg, device)
        result = {'epoch': epoch + 1, 'train': train_scores, 'validation': val_scores}
        history.append(result)
        temporary = checkpoint.with_suffix('.tmp')
        torch.save({'config': signature, 'model': network.state_dict(), 'optimizer': optimizer.state_dict(),
                    'history': history, 'input_hashes': hashes, 'fi': fi_info,
                    'context_vocabularies': vocabulary,
                    'training_datasets': sorted(cells.dataset_id.iloc[train_rows].unique())}, temporary)
        temporary.replace(checkpoint)
        write_json(output / 'metrics.json', history)
        print(f"epoch {epoch + 1}: train MSE {train_scores['mse']:.5f}, "
              f"validation MSE {val_scores['mse']:.5f}, parameters {parameters:,}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.yaml'))
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--fi', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--train-fraction', type=float)
    parser.add_argument('--subsets', type=Path)
    cli = parser.parse_args()
    cfg = yaml.safe_load(cli.config.read_text())
    if cli.epochs is not None:
        cfg['training']['max_epochs'] = cli.epochs
    if cli.train_fraction is not None:
        cfg['data']['train_fraction'] = cli.train_fraction
    if cli.subsets is not None:
        cfg['data']['subsets_dir'] = str(cli.subsets)
    run(cli.data, cli.output, cfg, cli.variant, cli.fi, cli.device, cli.resume)


if __name__ == '__main__':
    main()
