"""Train the fixed-neighbourhood HGT baseline on a prepared sparse pilot."""
import argparse
from contextlib import nullcontext
import copy
from dataclasses import asdict, dataclass
import hashlib
from itertools import islice
import json
from math import ceil, isfinite
import os
from pathlib import Path
from shutil import copyfile
import time

import numpy as np
import pandas as pd
from scipy import sparse
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader
import yaml

from hierarchical import FrozenHierarchy, build_ssl_bank, reference_groups
from expression import bundle_expression_layer, log_expression
from model import C0_B_GENE_BUDGET, Cells, HGT, VARIANTS, per_cell_mean, reconstruction_loss
from prepare import reactome, write_json
from subsets import get_manifest_rows, manifest_path

STATS = ('detected_genes', 'functional_neighbours', 'candidate_fi', 'retained_fi',
         'observed_fi', 'expansion_fi', 'nodes', 'directed_edges', 'candidate_retention_pct')


@dataclass
class TrainingProgress:
    epoch: int = 0
    updates_in_epoch: int = 0
    optimizer_steps: int = 0
    best_validation_mse: float | None = None
    best_epoch: int | None = None
    best_optimizer_step: int | None = None
    patience_reference_mse: float | None = None
    checks_without_improvement: int = 0
    stop_reason: str | None = None

    def record_validation(self, mse, epoch, min_relative_improvement):
        if not isfinite(mse):
            raise FloatingPointError('Non-finite validation reconstruction MSE.')
        best = self.best_validation_mse is None or mse < self.best_validation_mse
        if best:
            self.best_validation_mse = mse
            self.best_epoch = epoch
            self.best_optimizer_step = self.optimizer_steps
        reference = self.patience_reference_mse
        if reference is None or (mse < reference and mse <= reference * (1 - min_relative_improvement)):
            self.patience_reference_mse = mse
            self.checks_without_improvement = 0
        else:
            self.checks_without_improvement += 1
        return best


def save_best_checkpoint(latest, best):
    temporary = best.with_suffix('.tmp')
    copyfile(latest, temporary)
    temporary.replace(best)


def context_encoding(cells, train_rows, fixed_vocabulary=None):
    codes, vocabularies = [], {}
    for column in ('tissue', 'disease'):
        series = cells.get(column, pd.Series('', index=cells.index)).fillna('').astype(str)
        vocab = (fixed_vocabulary[column] if fixed_vocabulary is not None else
                 {value: i for i, value in enumerate(sorted(set(series.iloc[train_rows]) - {''}), 2)})
        codes.append(series.map(vocab).fillna(0).to_numpy(dtype=np.int64))
        vocabularies[column] = vocab
    return np.column_stack(codes), vocabularies


def gene_mean(counts, train_rows, expression_layer='raw'):
    sums = np.zeros(counts.shape[1], dtype=np.float64)
    seen = np.zeros(counts.shape[1], dtype=np.int64)
    for row in train_rows:
        start, end = counts.indptr[row:row + 2]
        ids = counts.indices[start:end]
        expression = counts.data[start:end]
        values = log_expression(expression, expression_layer, dtype=np.float64)
        sums[ids] += values
        seen[ids] += 1
    return torch.tensor(np.divide(sums, seen, out=np.full_like(sums, sums.sum() / seen.sum()),
                                  where=seen > 0), dtype=torch.float32)


def epoch_metrics(model, loader, optimizer, baseline, cfg, device, bank=None, *,
                  batches=None, start_update=0, update_limit=None):
    training = optimizer is not None
    model.train(training)
    training_cfg = cfg['training']
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    world_size = dist.get_world_size() if distributed else 1
    rank = dist.get_rank() if distributed else 0
    accum_steps = training_cfg.get('grad_accum_steps', 1)
    total_cells = len(loader.dataset)
    effective_batch = loader.batch_size * accum_steps * world_size
    max_steps = training_cfg.get('max_train_steps') if training else None
    if max_steps is not None:
        total_cells = min(total_cells, max_steps * effective_batch)
    # DistributedSampler pads at the end of the permutation before splitting
    # it across ranks. Forward the padding for DDP, with zero weight in loss and metrics.
    local_cells = len(range(rank, total_cells, world_size)) if training else len(loader.sampler)
    num_batches = min(len(loader), max_steps * accum_steps) if max_steps is not None else len(loader)
    start_batch = start_update * accum_steps
    end_batch = num_batches if update_limit is None else min(num_batches, start_batch + update_limit * accum_steps)
    bf16 = (device.type == 'cuda' and training_cfg['mixed_precision'] == 'bf16'
            and torch.cuda.is_bf16_supported())
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    sums = np.zeros(5)
    graph_stats = np.zeros(len(STATS))
    cells, targets, optimizer_steps = 0, 0, 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    batches = iter(loader) if batches is None else batches
    for step, batch in enumerate(islice(batches, end_batch - start_batch), start=start_batch):
        size = min(batch.num_graphs, max(0, local_cells - step * loader.batch_size))
        if cfg['evaluation']['log_graph_statistics']:
            graph_stats += batch.stats[:size].sum(0).numpy()
        update = training and ((step + 1) % accum_steps == 0 or step + 1 == num_batches)
        batch = batch.to(device)
        target = batch['cell'].get('target_expression')
        if target is None:
            target = batch['gene'].target
        sync = model.no_sync() if training and distributed and not update else nullcontext()
        with sync, torch.set_grad_enabled(training):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                predictions, owner, ids = model(batch) if bank is None else model(batch, bank)
            if size != batch.num_graphs:
                valid = owner < size
                predictions, target, owner, ids = predictions[valid], target[valid], owner[valid], ids[valid]
            # A rank with only padding still participates in the backward pass.
            denominator = max(1, size)
            loss = reconstruction_loss(predictions, target, owner, denominator, cfg['loss'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite reconstruction loss.')
            if training:
                group_start = (step // accum_steps) * effective_batch
                group_cells = min(effective_batch, total_cells - group_start)
                # DDP averages gradients across ranks. Weight by actual cells
                # also when the final accumulation window is incomplete.
                (loss * (size * world_size / group_cells)).backward()
        if update:
            torch.nn.utils.clip_grad_norm_(model.parameters(), training_cfg['gradient_clip'],
                                           error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
        error = predictions.detach().float() - target
        reference = baseline[ids] - target
        scores = torch.stack((loss.detach(),
                              per_cell_mean(error.square(), owner, denominator),
                              per_cell_mean(error.abs(), owner, denominator),
                              per_cell_mean(reference.square(), owner, denominator),
                              per_cell_mean(reference.abs(), owner, denominator)))
        sums += scores.cpu().numpy() * size
        cells += size
        targets += target.numel()
    elapsed = torch.tensor(time.perf_counter() - started, dtype=torch.float64, device=device)
    if distributed:
        totals = torch.tensor([cells, targets, *sums, *graph_stats], dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        cells, targets, *statistics = totals.cpu().tolist()
        cells, targets = int(cells), int(targets)
        sums, graph_stats = np.asarray(statistics[:5]), np.asarray(statistics[5:])
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    result = dict(zip(('loss', 'mse', 'mae', 'gene_mean_mse', 'gene_mean_mae'), (sums / cells).tolist()))
    if not cfg['evaluation']['compare_gene_mean_baseline']:
        result.pop('gene_mean_mse')
        result.pop('gene_mean_mae')
    result.update(cells=cells, masked_targets=targets, cells_per_second=cells / elapsed.item())
    if training:
        result['optimizer_steps'] = optimizer_steps
    if cfg['evaluation']['log_graph_statistics']:
        result['mean_graph_stats'] = dict(zip(STATS, (graph_stats / cells).tolist()))
    if device.type == 'cuda' and cfg['evaluation']['log_peak_memory']:
        memory = torch.tensor([torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device),
                               torch.cuda.get_device_properties(device).total_memory], device=device)
        peaks = [memory]
        if distributed:
            peaks = [torch.empty_like(memory) for _ in range(world_size)]
            dist.all_gather(peaks, memory)
        names = ('peak_cuda_allocated_bytes', 'peak_cuda_reserved_bytes', 'device_total_bytes')
        result['cuda_memory_by_rank'] = [
            dict(zip(('rank', *names), (gpu_rank, *peak.tolist()))) for gpu_rank, peak in enumerate(peaks)
        ]
        for name in names[:2]:
            result[name] = max(peak[name] for peak in result['cuda_memory_by_rank'])
    return result


def frozen_checkpoint(path, cfg, hashes, bundle_train_datasets, validation_datasets):
    if path is None:
        raise ValueError('H1 requires a pretrained C0 checkpoint via --c0-checkpoint.')
    source = torch.load(path, map_location='cpu', weights_only=True)
    source_cfg = source['config']
    if (source_cfg['graph']['fi_mode'] != 'none'
            or source_cfg['graph'].get('visible_gene_budget') is not None
            or source_cfg.get('hierarchical_encoder', {}).get('enabled', False)
            or source_cfg['model'] != cfg['model'] or source_cfg['nodes'] != cfg['nodes']):
        raise ValueError('H1 requires a C0 checkpoint with matching HGT model and node settings.')
    if source['input_hashes']['genes.csv'] != hashes['genes.csv']:
        raise ValueError('Pretrained C0 gene vocabulary differs from the H1 bundle.')
    learned_from = source.get('training_datasets')
    if learned_from is None:
        if source['input_hashes']['cells.csv'] != hashes['cells.csv']:
            raise ValueError('C0 training studies cannot be verified without its original cell metadata.')
        learned_from = bundle_train_datasets
    if set(learned_from) & set(validation_datasets):
        raise ValueError('Pretrained C0 training datasets overlap the H1 validation datasets.')
    with Path(path).open('rb') as handle:
        origin = {
            'sha256': hashlib.file_digest(handle, 'sha256').hexdigest(),
            'training_datasets': sorted(set(learned_from)),
        }
    return source, origin


def run(data, output, cfg, variant=None, fi=None, device_name='auto', resume=False, c0_checkpoint=None):
    cfg = copy.deepcopy(cfg)
    if variant:
        graph = cfg['graph']
        graph['fi_mode'], graph['fi_relation_mode'] = VARIANTS[variant]
        if variant in {'C0-B', 'C0-C'}:
            graph['visible_gene_budget'] = C0_B_GENE_BUDGET
        else:
            graph.pop('visible_gene_budget', None)
        if variant == 'C0-C':
            graph['visible_gene_selection'] = 'learned'
        else:
            graph.pop('visible_gene_selection', None)
    if not cfg['mask']['enabled']:
        raise ValueError('Training requires expression masking. Cells supports unmasked graphs for encoding.')
    graph, model, training = cfg['graph'], cfg['model'], cfg['training']
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    grad_accum_steps = training.get('grad_accum_steps', 1)
    for name, value in [('batch_size', training['batch_size']), ('grad_accum_steps', grad_accum_steps)]:
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer.')
    max_train_steps = training.get('max_train_steps')
    max_optimizer_steps = training.get('max_optimizer_steps')
    validation_interval = training.get('validation_every_steps')
    for name, value in [('max_train_steps', max_train_steps), ('max_optimizer_steps', max_optimizer_steps),
                        ('validation_every_steps', validation_interval)]:
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f'{name} must be a positive integer.')
    early_stopping = training.get('early_stopping', {})
    stop_enabled = early_stopping.get('enabled', False)
    patience = early_stopping.get('patience', 5)
    relative_improvement = early_stopping.get('min_relative_improvement', .001)
    if type(stop_enabled) is not bool or type(patience) is not int or patience < 1:
        raise ValueError('Early stopping requires a boolean enabled flag and positive integer patience.')
    if type(relative_improvement) not in (int, float) or not 0 <= relative_improvement < 1:
        raise ValueError('min_relative_improvement must be in [0, 1).')
    hierarchy = cfg.get('hierarchical_encoder', {})
    h1 = hierarchy.get('enabled', False)
    if h1 and (validation_interval is not None or max_optimizer_steps is not None):
        raise ValueError('H1 refreshes reference banks by epoch. Use epoch-based validation and limits for H1.')
    if h1 and distributed:
        raise ValueError('Distributed training is available for the per-cell HGT variants. Run H1 with one process.')
    if h1 and (graph['fi_mode'] != 'none' or graph.get('visible_gene_budget') is not None
               or model['layers'] != 2 or cfg['loss']['type'] != 'mse'):
        raise ValueError('H1 requires C0 (no FI), two HGT layers and the existing MSE objective.')
    if c0_checkpoint is not None and (not h1 or resume):
        raise ValueError('--c0-checkpoint applies when starting a new H1 run.')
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
    bundle_info = json.loads(files[3].read_text())
    expression_layer = bundle_expression_layer(bundle_info)
    if h1 and expression_layer != 'raw':
        raise ValueError('The H1 workflow requires a bundle prepared with --expression-layer raw.')
    counts = sparse.load_npz(files[0]).tocsr()
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    genes, cells = (pd.read_csv(p, keep_default_na=False) for p in files[1:3])
    if counts.shape != (len(cells), len(genes)) or genes.feature_id.duplicated().any():
        raise ValueError('Count coordinates do not match unique gene and cell metadata.')
    if not np.isfinite(counts.data).all() or np.any(counts.data < 0) or np.any(counts.getnnz(1) == 0):
        raise ValueError('Expected finite nonnegative expression and nonempty cells.')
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
        if info['census_release'] != bundle_info.get('census_release'):
            raise ValueError('Manifest and prepared counts must use the same Census release.')
        train_rows, val_rows = get_manifest_rows(cells, directory, fraction)
        fixed_vocabulary = info['context_vocabularies']
        cell_keys = cells.soma_joinid.to_numpy(dtype=np.int64)
    if set(cells.dataset_id.iloc[train_rows]) & set(cells.dataset_id.iloc[val_rows]):
        raise ValueError('Dataset IDs overlap across splits.')
    if graph['fi_mode'] != 'none' and fi is None:
        raise ValueError('Provide a versioned Reactome FI file with --fi.')
    adjacency, fi_info = reactome(fi, genes) if graph['fi_mode'] != 'none' else ({}, None)
    train_datasets = sorted(set(cells.dataset_id.iloc[train_rows].astype(str)))
    validation_datasets = sorted(set(cells.dataset_id.iloc[val_rows].astype(str)))
    hashes = {}
    if rank == 0:
        for path in [*files, *manifest_files]:
            with path.open('rb') as handle:
                hashes[path.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    if distributed:
        shared_hashes = [hashes]
        dist.broadcast_object_list(shared_hashes, src=0, device=device)
        hashes, = shared_hashes
    checkpoint = output / 'checkpoint.pt'
    best_checkpoint = output / 'best_checkpoint.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True) if resume else None
    source = origin = None
    if h1:
        if resume:
            origin = state['c0_origin']
            fixed_vocabulary = state['context_vocabularies']
        else:
            bundle_train = np.flatnonzero(cells.split == 'train')
            bundle_train_datasets = set(cells.dataset_id.iloc[bundle_train].astype(str))
            source, origin = frozen_checkpoint(c0_checkpoint, cfg, hashes, bundle_train_datasets,
                                               validation_datasets)
            fixed_vocabulary = source.get('context_vocabularies')
            if fixed_vocabulary is None:
                if (source['input_hashes']['cells.csv'] != hashes['cells.csv']
                        or source['config'].get('data', {}).get('train_fraction') is not None):
                    raise ValueError('C0 checkpoint lacks a verifiable context vocabulary.')
                _, fixed_vocabulary = context_encoding(cells, bundle_train)

    contexts, vocabulary = context_encoding(cells, train_rows, fixed_vocabulary)
    expression_options = {'cell_keys': cell_keys, 'normalize_visible': h1, 'expression_layer': expression_layer}
    train_set = Cells(counts, contexts, train_rows, adjacency, cfg, training=True, **expression_options)
    val_set = Cells(counts, contexts, val_rows, adjacency, cfg, **expression_options)
    baseline = gene_mean(counts, train_rows, expression_layer).to(device)
    torch.manual_seed(seed)
    network = HGT(len(genes), [len(values) + 2 for values in vocabulary.values()], cfg)
    if source is not None:
        network.load_state_dict(source['model'])
    if h1:
        network = FrozenHierarchy(network, cfg)
    network.to(device)
    trainable = [p for p in network.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable if h1 else network.parameters(), lr=training['learning_rate'],
                                  weight_decay=training['weight_decay'])
    parameters = sum(p.numel() for p in trainable)
    provenance = {'inputs_sha256': hashes, 'reactome': fi_info, 'device': str(device),
                  'source': bundle_info, 'parameters': parameters,
                  'world_size': world_size, 'per_device_batch_size': training['batch_size'],
                  'grad_accum_steps': grad_accum_steps,
                  'effective_batch_size': training['batch_size'] * world_size * grad_accum_steps,
                  'torch': str(torch.__version__)}
    signature = copy.deepcopy(cfg)
    signature['training'].pop('max_epochs')
    signature['training'].pop('max_optimizer_steps', None)
    if validation_interval is None:
        signature['training'].pop('validation_every_steps', None)
    if stop_enabled:
        signature['training']['early_stopping'] = {
            'enabled': True, 'patience': patience, 'min_relative_improvement': relative_improvement,
        }
    else:
        signature['training'].pop('early_stopping', None)
    if grad_accum_steps == 1:
        signature['training'].pop('grad_accum_steps', None)
    if not h1:
        signature.pop('hierarchical_encoder', None)
    if origin:
        provenance['c0_origin'] = origin
        provenance['validation_reference'] = 'transductive_within_validation_split'

    if fraction is None:
        for key in ('train_fraction', 'subsets_dir'):
            signature.get('data', {}).pop(key, None)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=resume)
    history = []
    progress = TrainingProgress()
    rng_states = None
    if resume:
        if (state['config'] != signature or state['input_hashes'] != hashes or state['fi'] != fi_info
                or state.get('world_size', 1) != world_size):
            raise ValueError('Resume requires the same inputs, FI, world size and settings except training limits.')
        network.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history = state['history']
        if 'progress' in state:
            progress = TrainingProgress(**state['progress'])
            rng_states = state.get('rng_states')
            if rank == 0:
                # The checkpoint is authoritative if a write was interrupted.
                if progress.best_optimizer_step == progress.optimizer_steps:
                    save_best_checkpoint(checkpoint, best_checkpoint)
                write_json(output / 'metrics.json', history)
                write_json(output / 'training_summary.json', asdict(progress))
        else:
            progress.epoch = len(history)
            progress.optimizer_steps = sum(record['train'].get(
                'optimizer_steps', ceil(record['train']['cells'] / provenance['effective_batch_size']))
                for record in history)
    if rank == 0:
        write_json(output / 'run.json', {'config': cfg, 'context_vocabularies': vocabulary, **provenance})
    train_model = network
    train_sampler = val_sampler = None
    if distributed:
        train_model = DistributedDataParallel(
            network, device_ids=[device.index] if device.type == 'cuda' else None,
            find_unused_parameters=True, gradient_as_bucket_view=True, broadcast_buffers=False)
        train_sampler = DistributedSampler(train_set, seed=seed)
        val_sampler = range(rank, len(val_set), world_size)
    val_loader = DataLoader(val_set, batch_size=training['batch_size'], sampler=val_sampler,
                            generator=torch.Generator().manual_seed(seed))
    train_bank = val_bank = None
    if h1 and progress.epoch < training['max_epochs']:
        graph_settings = hierarchy['graph']
        groups = {'scope': graph_settings['neighbor_scope'],
                  'study_column': graph_settings.get('study_column', 'dataset_id')}
        train_groups = reference_groups(cells.iloc[train_rows], **groups)
        val_groups = reference_groups(cells.iloc[val_rows], **groups)
        ref_loader = DataLoader(train_set, batch_size=training['batch_size'])
        val_bank, val_bank_metrics = build_ssl_bank(network, val_loader, val_groups, device)
        refresh = graph_settings['refresh_knn']
    steps_per_epoch = ceil(len(train_set) / provenance['effective_batch_size'])
    if max_train_steps is not None:
        steps_per_epoch = min(max_train_steps, steps_per_epoch)
    if progress.stop_reason == 'early_stopping':
        return history
    for epoch in range(progress.epoch, training['max_epochs']):
        if max_optimizer_steps is not None and progress.optimizer_steps >= max_optimizer_steps:
            break
        torch.manual_seed(seed + epoch * world_size + rank)
        train_set.epoch = epoch if not h1 or refresh else 0
        if h1 and (train_bank is None or refresh):
            del train_bank
            train_bank, train_bank_metrics = build_ssl_bank(network, ref_loader, train_groups, device)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        loader = DataLoader(train_set, batch_size=training['batch_size'], shuffle=train_sampler is None,
                            sampler=train_sampler,
                            generator=torch.Generator().manual_seed(seed + epoch))
        if progress.updates_in_epoch:
            skip = progress.updates_in_epoch * grad_accum_steps
            batches = iter(DataLoader(train_set, batch_sampler=islice(loader.batch_sampler, skip, None),
                                      generator=loader.generator))
            cpu_rng, cuda_rng = rng_states[rank]
            torch.set_rng_state(cpu_rng)
            if device.type == 'cuda' and cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
        else:
            batches = iter(loader)
        while progress.epoch == epoch:
            updates = steps_per_epoch - progress.updates_in_epoch
            if validation_interval is not None:
                updates = min(updates, validation_interval - progress.optimizer_steps % validation_interval)
            if max_optimizer_steps is not None:
                updates = min(updates, max_optimizer_steps - progress.optimizer_steps)
            train_scores = epoch_metrics(train_model, loader, optimizer, baseline, cfg, device, train_bank,
                                         batches=batches, start_update=progress.updates_in_epoch, update_limit=updates)
            progress.optimizer_steps += train_scores['optimizer_steps']
            progress.updates_in_epoch += train_scores['optimizer_steps']
            if progress.updates_in_epoch == steps_per_epoch:
                progress.epoch += 1
                progress.updates_in_epoch = 0
            budget_reached = progress.optimizer_steps == max_optimizer_steps
            progress.stop_reason = ('max_optimizer_steps' if budget_reached else
                                    'max_epochs' if progress.epoch == training['max_epochs'] else None)
            val_scores = None
            new_best = False
            if (validation_interval is None or progress.optimizer_steps % validation_interval == 0
                    or progress.stop_reason is not None):
                val_scores = epoch_metrics(network, val_loader, None, baseline, cfg, device, val_bank)
                new_best = progress.record_validation(val_scores['mse'], epoch + 1, relative_improvement)
                if stop_enabled and progress.checks_without_improvement >= patience:
                    progress.stop_reason = 'early_stopping'
            result = {'epoch': epoch + 1, 'optimizer_step': progress.optimizer_steps,
                      'train': train_scores, 'validation': val_scores}
            if h1:
                result['reference_banks'] = {'train': train_bank_metrics, 'validation': val_bank_metrics}
            history.append(result)
            rng_states = None
            if progress.updates_in_epoch:
                rng = (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
                if distributed:
                    rng_states = [None] * world_size
                    dist.all_gather_object(rng_states, rng)
                else:
                    rng_states = [rng]
            if rank == 0:
                temporary = checkpoint.with_suffix('.tmp')
                torch.save({'config': signature, 'model': network.state_dict(), 'optimizer': optimizer.state_dict(),
                            'history': history, 'input_hashes': hashes, 'fi': fi_info, 'world_size': world_size,
                            'context_vocabularies': vocabulary,
                            'training_datasets': sorted(set(train_datasets) | set(origin['training_datasets'])) if h1 else train_datasets,
                            'c0_origin': origin, 'progress': asdict(progress), 'rng_states': rng_states}, temporary)
                temporary.replace(checkpoint)
                if new_best:
                    save_best_checkpoint(checkpoint, best_checkpoint)
                write_json(output / 'metrics.json', history)
                write_json(output / 'training_summary.json', asdict(progress))
                validation = f", validation MSE {val_scores['mse']:.5f}" if val_scores is not None else ''
                print(f"epoch {epoch + 1}, update {progress.optimizer_steps}: train MSE {train_scores['mse']:.5f}"
                      f"{validation}, parameters {parameters:,}", flush=True)
            if progress.stop_reason is not None:
                return history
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
    parser.add_argument('--batch-size', type=int, help='Cells per device in one forward pass.')
    parser.add_argument('--grad-accum-steps', type=int, help='Microbatches per optimizer update.')
    parser.add_argument('--max-train-steps', type=int, help='Limit optimizer updates per epoch for a short probe.')
    parser.add_argument('--max-optimizer-steps', type=int, help='Limit optimizer updates across the entire run.')
    parser.add_argument('--validation-every-steps', type=int, help='Run validation at this optimizer-update interval.')
    parser.add_argument('--early-stopping', action=argparse.BooleanOptionalAction,
                        help='Stop when validation reconstruction MSE plateaus.')
    parser.add_argument('--early-stop-patience', type=int, help='Validation checks without meaningful improvement.')
    parser.add_argument('--early-stop-min-relative-improvement', type=float,
                        help='Minimum relative decrease in validation MSE that resets patience.')
    parser.add_argument('--train-fraction', type=float)
    parser.add_argument('--subsets', type=Path)
    parser.add_argument('--hierarchy-config', type=Path, help='YAML containing the hierarchical_encoder settings.')
    parser.add_argument('--c0-checkpoint', type=Path)
    cli = parser.parse_args()
    cfg = yaml.safe_load(cli.config.read_text())
    if cli.hierarchy_config is not None:
        cfg['hierarchical_encoder'] = yaml.safe_load(cli.hierarchy_config.read_text())['hierarchical_encoder']
    if cli.epochs is not None:
        cfg['training']['max_epochs'] = cli.epochs
    for option in ('batch_size', 'grad_accum_steps', 'max_train_steps', 'max_optimizer_steps',
                   'validation_every_steps'):
        value = getattr(cli, option)
        if value is not None:
            cfg['training'][option] = value
    for key, value in [('enabled', cli.early_stopping), ('patience', cli.early_stop_patience),
                       ('min_relative_improvement', cli.early_stop_min_relative_improvement)]:
        if value is not None:
            cfg['training'].setdefault('early_stopping', {})[key] = value
    if cli.train_fraction is not None:
        cfg['data']['train_fraction'] = cli.train_fraction
    if cli.subsets is not None:
        cfg['data']['subsets_dir'] = str(cli.subsets)
    device = cli.device
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        local_rank = int(os.environ['LOCAL_RANK'])
        if device == 'cuda' or (device == 'auto' and torch.cuda.is_available()):
            if local_rank >= torch.cuda.device_count():
                raise ValueError('Request one visible CUDA GPU per torchrun process.')
            torch.cuda.set_device(local_rank)
            device = f'cuda:{local_rank}'
            dist.init_process_group('nccl')
        else:
            device = 'cpu'
            dist.init_process_group('gloo')
    try:
        run(cli.data, cli.output, cfg, cli.variant, cli.fi, device, cli.resume, cli.c0_checkpoint)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
