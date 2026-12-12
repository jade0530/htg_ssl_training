import copy
import json
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch
from torch_geometric.data import Batch
import yaml

from model import (C0_B_GENE_BUDGET, CG, GC, OO, EX, FI, FUNCTIONAL, MASKED, Cells, HGT, VARIANTS,
                   reconstruction_loss)
from train import run


@pytest.fixture
def fixture():
    cfg = yaml.safe_load(Path(__file__).with_name('config.yaml').read_text())
    cfg['model'].update(hidden_dim=24, dropout=0)
    cfg['nodes'].update(gene_embedding_dim=16, hidden_dim=24)
    cfg['mask']['probability'] = 0.5
    cfg['training']['learning_rate'] = 0.01
    torch.manual_seed(42)
    torch.set_num_threads(2)
    counts = sparse.csr_matrix([[8, 2, 1, 0, 0, 0], [0, 9, 0, 0, 2, 4]])
    adjacency = {0: {1, 3}, 1: {0}, 3: {0, 4}, 4: {3}}
    data = Cells(counts, np.array([[2, 2], [3, 2]]), [0, 1], adjacency, cfg)
    return cfg, data


@pytest.mark.parametrize('variant', ['C0', 'C1', 'C2', 'C3'])
def test_fi_variants_and_disconnected_batch(fixture, variant):
    cfg, data = fixture
    cfg['graph']['fi_mode'], cfg['graph']['fi_relation_mode'] = VARIANTS[variant]
    data = Cells(data.counts, data.contexts, data.rows, data.adjacency, cfg)
    graph = data[0]
    assert graph['cell'].num_nodes == 1
    assert graph[CG].edge_index.tolist() == [[0, 0, 0], [0, 1, 2]]
    assert torch.equal(graph[CG].edge_index.flip(0), graph[GC].edge_index)
    assert 4 not in graph['gene'].gene_id
    if variant == 'C3':
        assert graph[OO].edge_index.tolist() == [[0, 1], [1, 0]]
        assert graph[EX].edge_index.tolist() == [[3], [0]]
        assert graph['gene'].status[3] == FUNCTIONAL
    elif variant in {'C1', 'C2'}:
        assert graph[FI].edge_index.shape[1] == (2 if variant == 'C1' else 4)
    else:
        assert set(graph.edge_types) == {CG, GC}
    batch = Batch.from_data_list([graph, data[1]])
    for a, rel, b in batch.edge_types:
        idx = batch[a, rel, b].edge_index
        assert torch.equal(batch[a].batch[idx[0]], batch[b].batch[idx[1]])
    model = HGT(6, [4, 3], cfg).eval()
    single = model(Batch.from_data_list([graph]))[0]
    assert torch.allclose(single, model(batch)[0][:len(single)], atol=2e-6)
    cfg['graph']['max_gg_edges'] = 0
    assert data[0].stats[0, 3] == 0
    assert torch.isfinite(model(Batch.from_data_list([data[0]]))[0]).all()


def encode(model, graph):
    genes = graph['gene']
    return model.encode(genes.gene_id, genes.expression, genes.status,
                        graph['cell'].context, graph.edge_index_dict)


def test_masks_no_leakage_and_two_hops(fixture):
    cfg, data = fixture
    graph = data[0]
    assert torch.equal(graph['gene'].is_target, data[0]['gene'].is_target)
    cfg['mask']['enabled'] = False
    unmasked = data[0]
    cfg['mask']['enabled'] = True
    for relation in graph.edge_types:
        assert torch.equal(graph[relation].edge_index, unmasked[relation].edge_index)
    assert torch.equal(graph['gene'].target, unmasked['gene'].expression[graph['gene'].is_target, 0])
    assert graph['gene'].expression[graph['gene'].is_target].count_nonzero() == 0
    model = HGT(6, [4, 3], cfg).eval()
    assert not torch.equal(model.status_embedding.weight[MASKED], model.status_embedding.weight[FUNCTIONAL])
    batch = Batch.from_data_list([graph])
    pred = model(batch)[0]
    batch['gene'].target += 20
    assert torch.equal(pred, model(batch)[0])
    before = encode(model, graph)
    with torch.no_grad():
        model.gene_embedding.weight[3, 0] += 5
    assert not torch.allclose(before, encode(model, graph))
    no_expansion = copy.deepcopy(graph)
    no_expansion[EX].edge_index = torch.empty(2, 0, dtype=torch.long)
    before = encode(model, no_expansion)
    with torch.no_grad():
        model.gene_embedding.weight[3, 0] += 5
    assert torch.equal(before, encode(model, no_expansion))
    before = encode(model, graph)
    graph['gene'].expression[graph['gene'].status == 0] += 3
    assert not torch.allclose(before, encode(model, graph))
    one_layer_cfg = copy.deepcopy(cfg)
    one_layer_cfg['model']['layers'] = 1
    one_layer = HGT(6, [4, 3], one_layer_cfg).eval()
    before = encode(one_layer, graph)
    with torch.no_grad():
        one_layer.gene_embedding.weight[3, 0] += 5
    assert torch.equal(before, encode(one_layer, graph))


def test_gradients_and_per_cell_reduction(fixture):
    cfg, data = fixture
    model = HGT(6, [4, 3], cfg)
    batch = Batch.from_data_list([data[0], data[1]])
    predictions, owner, _ = model(batch)
    loss = reconstruction_loss(predictions, batch['gene'].target, owner, 2, cfg['loss'])
    loss.backward()
    for module in (model.gene_embedding, model.status_embedding, model.gene_init,
                   model.cell_token, model.context_init, *model.layers, model.decoder):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    pred, target, owner = torch.tensor([1., 3., 2.]), torch.zeros(3), torch.tensor([0, 0, 1])
    assert reconstruction_loss(pred, target, owner, 2, {'type': 'mse'}) == 4.5
    assert reconstruction_loss(pred, target, owner, 2, {'type': 'huber', 'huber_delta': 1}) == 1.5


def test_train_overfit_and_resume(fixture, tmp_path):
    cfg, data = fixture
    sparse.save_npz(tmp_path / 'counts.npz', sparse.vstack([data.counts] * 8, format='csr'))
    pd.DataFrame({'feature_id': list('ABCDEF'), 'feature_name': list('ABCDEF')}).to_csv(
        tmp_path / 'genes.csv', index=False)
    pd.DataFrame({'split': ['train'] * 12 + ['validation'] * 4,
                  'dataset_id': ['a'] * 12 + ['b'] * 4, 'tissue': ['lung', 'skin'] * 8,
                  'disease': ['cancer'] * 16}).to_csv(tmp_path / 'cells.csv', index=False)
    (tmp_path / 'provenance.json').write_text('{}')
    fi = tmp_path / 'fi.tsv'
    fi.write_text('Gene1\tGene2\nA\tB\nA\tD\nD\tE\n')
    output = tmp_path / 'run'
    cfg['training'].update(max_epochs=15, batch_size=4)
    history = run(tmp_path, output, cfg, 'C3', fi, 'cpu')
    assert history[-1]['train']['mse'] < history[0]['train']['mse'] * 0.1
    assert np.isfinite(history[-1]['validation']['mse'])
    cfg['training']['max_epochs'] += 1
    resumed = run(tmp_path, output, cfg, 'C3', fi, 'cpu', resume=True)
    assert len(resumed) == 16 and resumed[:-1] == history


def test_c0b_samples_visible_genes_and_batches_removed_targets(fixture):
    cfg, _ = fixture
    cfg['graph'].update(fi_mode='none', fi_relation_mode='shared', visible_gene_budget=C0_B_GENE_BUDGET)
    cfg['mask']['probability'] = .15
    original = np.zeros((3, 1300), dtype=np.int32)
    original[0] = np.arange(1, 1301)
    original[1, [50, 800, 1200]] = [3, 5, 7]
    original[2, 1050] = 9
    counts = sparse.csr_matrix(original)
    contexts = np.zeros((3, 2), dtype=np.int64)
    cell_ids = [5131, 5132, 5133]
    validation = Cells(counts, contexts, range(3), {}, cfg, cell_keys=cell_ids)
    graphs = [validation[i] for i in range(3)]
    assert [graph['gene'].num_nodes for graph in graphs] == [512, 2, 0]
    assert [graph['cell'].target_count.item() for graph in graphs] == [195, 1, 1]
    for row, graph in enumerate(graphs):
        genes, targets = graph['gene'], graph['cell']
        detected = np.flatnonzero(original[row])
        rng = np.random.default_rng([cfg['experiment']['seed'], cell_ids[row], 0])
        expected_targets = np.sort(rng.choice(detected, targets.target_count.item(), replace=False))
        assert np.array_equal(targets.target_gene_id.numpy(), expected_targets)
        visible = np.setdiff1d(detected, expected_targets)
        if len(visible) > C0_B_GENE_BUDGET:
            sampler = np.random.default_rng([cfg['experiment']['seed'], cell_ids[row], 0, 1])
            visible = np.sort(sampler.choice(visible, C0_B_GENE_BUDGET, replace=False))
        assert genes.gene_id.tolist() == visible.tolist()
        assert 'target' not in genes and 'is_target' not in genes
        values = torch.from_numpy(np.log1p(10000 * original[row] / original[row].sum()).astype(np.float32))
        assert torch.equal(genes.expression[:, 0], values[genes.gene_id])
        assert torch.equal(targets.target_expression, values[targets.target_gene_id])
        assert graph[CG].edge_index.shape == (2, len(visible))
        assert torch.equal(graph[GC].edge_index, graph[CG].edge_index.flip(0))

    validation.epoch += 1
    assert torch.equal(validation[0]['gene'].gene_id, graphs[0]['gene'].gene_id)
    assert torch.equal(validation[0]['cell'].target_gene_id, graphs[0]['cell'].target_gene_id)
    training = Cells(counts, contexts, range(3), {}, cfg, training=True, cell_keys=cell_ids)
    epoch_zero = training[0]['gene'].gene_id
    training.epoch += 1
    next_epoch = training[0]['gene'].gene_id
    assert not torch.equal(next_epoch, epoch_zero)
    assert torch.equal(training[0]['gene'].gene_id, next_epoch)
    baseline_cfg = copy.deepcopy(cfg)
    baseline_cfg['graph'].pop('visible_gene_budget')
    baseline = Cells(counts, contexts, range(3), {}, baseline_cfg, training=True, cell_keys=cell_ids)
    baseline.epoch = training.epoch
    assert torch.equal(baseline[0]['cell'].context, training[0]['cell'].context)
    assert torch.equal(baseline[0]['gene'].gene_id[baseline[0]['gene'].is_target],
                       training[0]['cell'].target_gene_id)

    model = HGT(counts.shape[1], [2, 2], cfg).eval()
    for graph_list in (graphs, [graphs[-1]]):
        batch = Batch.from_data_list(graph_list)
        prediction, owner, target_ids = model(batch)
        assert target_ids.tolist() == [idx for g in graph_list for idx in g['cell'].target_gene_id.tolist()]
        assert owner.bincount().tolist() == [g['cell'].target_count.item() for g in graph_list]
        assert torch.isfinite(prediction).all()
        # Targets are consumed after encoding and cannot leak as graph features.
        batch['cell'].target_expression += 1
        assert torch.equal(model(batch)[0], prediction)


def test_c0b_training_persists_the_gene_budget(fixture, tmp_path):
    cfg, data = fixture
    cfg['mask']['probability'] = .15
    cfg['training'].update(max_epochs=1, batch_size=2)
    sparse.save_npz(tmp_path / 'counts.npz', sparse.vstack([data.counts] * 2, format='csr'))
    pd.DataFrame({'feature_id': list('ABCDEF'), 'feature_name': list('ABCDEF')}).to_csv(
        tmp_path / 'genes.csv', index=False)
    pd.DataFrame({'split': ['train'] * 2 + ['validation'] * 2, 'dataset_id': ['a'] * 2 + ['b'] * 2,
                  'tissue': ['lung', 'skin'] * 2, 'disease': ['cancer'] * 4}).to_csv(
        tmp_path / 'cells.csv', index=False)
    (tmp_path / 'provenance.json').write_text('{}')
    output = tmp_path / 'run'
    history = run(tmp_path, output, cfg, 'C0-B', device_name='cpu')
    assert history[0]['train']['masked_targets'] == history[0]['validation']['masked_targets'] == 2
    assert np.isfinite(history[0]['validation']['mse'])
    saved = json.loads((output / 'run.json').read_text())
    assert saved['config']['graph']['visible_gene_budget'] == 512
    assert saved['config']['graph']['fi_mode'] == 'none'


def test_c0c_hard_selection_and_scorer_gradients(fixture):
    cfg, _ = fixture
    cfg['graph'].update(fi_mode='none', fi_relation_mode='shared', visible_gene_budget=C0_B_GENE_BUDGET,
                        visible_gene_selection='learned')
    cfg['mask']['probability'] = .15
    matrix = np.zeros((3, 700), dtype=np.int32)
    matrix[0] = np.arange(1, 701)
    matrix[1, :4] = [1, 2, 3, 4]
    matrix[2, 5] = 1
    counts = sparse.csr_matrix(matrix)
    contexts = np.zeros((3, 2), dtype=np.int64)
    learned = Cells(counts, contexts, range(3), {}, cfg)
    random_cfg = copy.deepcopy(cfg)
    random_cfg['graph'].pop('visible_gene_selection')
    random = Cells(counts, contexts, range(3), {}, random_cfg)
    graphs = [learned[i] for i in range(3)]
    for i, graph in enumerate(graphs):
        gene, cell = graph['gene'], graph['cell']
        assert not torch.isin(gene.gene_id, cell.target_gene_id).any()
        assert torch.equal(cell.target_gene_id, random[i]['cell'].target_gene_id)
        assert torch.equal(cell.target_expression, random[i]['cell'].target_expression)
    assert [graph['gene'].num_nodes for graph in graphs] == [595, 3, 0]
    batch = Batch.from_data_list(graphs)
    assert batch.stats[:, 6].tolist() == [513, 4, 1]
    assert batch.stats[:, 7].tolist() == [1024, 6, 0]

    model = HGT(counts.shape[1], [2, 2], cfg).eval()
    selection, logits, encoded = [], [], []

    def capture_logits(_, __, result):
        result.retain_grad()
        logits.append(result)

    handles = [
        model.gene_selector.register_forward_hook(lambda _, __, result: selection.append(result)),
        model.gene_selector.score.register_forward_hook(capture_logits),
        model.layers[0].register_forward_pre_hook(lambda _, args: encoded.append(args)),
    ]
    prediction, owner, target_ids = model(batch)
    for handle in handles:
        handle.remove()
    selected, weights = selection[0]
    assert torch.equal(weights, torch.ones_like(weights))
    assert batch['gene'].batch[selected].bincount(minlength=3).tolist() == [512, 3, 0]
    states, edges = encoded[0]
    assert states['gene'].shape[0] == 515
    assert torch.equal(edges[CG][0], batch['gene'].batch[selected])
    assert torch.equal(edges[GC], edges[CG].flip(0))

    loss = reconstruction_loss(prediction, batch['cell'].target_expression, owner, 3, cfg['loss'])
    loss.backward()
    for parameter in model.gene_selector.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0
    rejected = ~torch.isin(torch.arange(logits[0].numel()), selected)
    assert torch.count_nonzero(logits[0].grad.flatten()[rejected]) > 0

    # Feeding just the retained genes into the same HGT gives the exact same
    # forward result. The selector's summary is used only to pick those genes.
    reference = HGT(counts.shape[1], [2, 2], random_cfg).eval()
    reference.load_state_dict({name: value for name, value in model.state_dict().items()
                               if not name.startswith('gene_selector.')})
    genes = batch['gene']
    with torch.no_grad():
        cell_embedding = reference.encode(genes.gene_id[selected], genes.expression[selected], genes.status[selected],
                                          batch['cell'].context, edges)
        torch.testing.assert_close(reference.decode(cell_embedding, owner, target_ids), prediction, rtol=0, atol=0)


def test_c0c_checkpoint_restores_the_learned_selector(fixture, tmp_path):
    from cluster_eval import load_checkpoint

    cfg, _ = fixture
    cfg['mask']['probability'] = .15
    cfg['training'].update(max_epochs=1, batch_size=2)
    genes = [f'gene-{i}' for i in range(650)]
    rng = np.random.default_rng(42)
    sizes = rng.integers(1, 20, size=(4, len(genes)))
    values = sizes / sizes.sum(axis=1, keepdims=True)
    sparse.save_npz(tmp_path / 'counts.npz', sparse.csr_matrix(values.astype(np.float32)))
    pd.DataFrame({'feature_id': genes}).to_csv(tmp_path / 'genes.csv', index=False)
    pd.DataFrame({'split': ['train'] * 2 + ['validation'] * 2,
                  'dataset_id': ['a'] * 2 + ['b'] * 2}).to_csv(tmp_path / 'cells.csv', index=False)
    (tmp_path / 'provenance.json').write_text('{"expression_layer": "normalized"}')
    output = tmp_path / 'run'
    history = run(tmp_path, output, cfg, 'C0-C', device_name='cpu')
    assert history[0]['train']['mean_graph_stats']['nodes'] == 513
    assert np.isfinite(history[0]['validation']['mse'])
    spec = {'checkpoint': str(output / 'checkpoint.pt')}
    method = load_checkpoint('C0-C', spec, tmp_path, 'cpu')
    assert method['config']['graph']['visible_gene_selection'] == 'learned'
    assert method['model'].gene_selector.budget == 512
    assert not method['config']['mask']['enabled']
    with pytest.raises(ValueError, match='graph settings'):
        load_checkpoint('C0-B', spec, tmp_path, 'cpu')


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason='Requires a CPU Gloo process group.')
@pytest.mark.parametrize(('train_cells', 'batch_size', 'accum_steps'), [(8, 4, 1), (5, 2, 2)])
def test_c0b_ddp_accumulation_matches_single_process(fixture, tmp_path, train_cells, batch_size, accum_steps):
    try:
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
    except PermissionError:
        pytest.skip('The DDP test requires local loopback access.')
    cfg, data = fixture
    # Five training cells produce a partial update and a padding-only
    # microbatch on rank 1. Validation is also uneven across the two ranks.
    validation_cells = 3
    cell_count = train_cells + validation_cells
    counts = sparse.vstack([data.counts] * ((cell_count + 1) // 2), format='csr')[:cell_count]
    sparse.save_npz(tmp_path / 'counts.npz', counts)
    pd.DataFrame({'feature_id': list('ABCDEF')}).to_csv(tmp_path / 'genes.csv', index=False)
    pd.DataFrame({'split': ['train'] * train_cells + ['validation'] * validation_cells,
                  'dataset_id': ['a'] * train_cells + ['b'] * validation_cells,
                  'tissue': (['lung', 'skin'] * cell_count)[:cell_count], 'disease': ['cancer'] * cell_count}).to_csv(
        tmp_path / 'cells.csv', index=False)
    (tmp_path / 'provenance.json').write_text('{}')
    cfg['training'].update(max_epochs=2, batch_size=8, cpu_threads=1)
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    single = tmp_path / 'single'
    expected = run(tmp_path, single, cfg, 'C0-B', device_name='cpu')
    ddp = tmp_path / 'ddp'
    repo = Path(__file__).resolve().parent
    subprocess.run([
        sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2',
        str(repo / 'train.py'), str(tmp_path), str(ddp), '--config', str(config), '--variant', 'C0-B',
        '--device', 'cpu', '--batch-size', str(batch_size), '--grad-accum-steps', str(accum_steps),
    ], check=True, cwd=repo, timeout=120)
    metrics = json.loads((ddp / 'metrics.json').read_text())
    for found, reference in zip(metrics, expected, strict=True):
        assert found['train']['cells'] == train_cells
        assert found['validation']['cells'] == validation_cells
        assert found['train']['optimizer_steps'] == 1
        for split in ('train', 'validation'):
            assert found[split]['masked_targets'] == reference[split]['masked_targets']
            assert found[split]['mse'] == pytest.approx(reference[split]['mse'], rel=1e-5)
    info = json.loads((ddp / 'run.json').read_text())
    assert info['world_size'] == 2 and info['effective_batch_size'] == 8
    weights = torch.load(ddp / 'checkpoint.pt', weights_only=True, map_location='cpu')['model']
    reference = torch.load(single / 'checkpoint.pt', weights_only=True, map_location='cpu')['model']
    torch.testing.assert_close(weights, reference, atol=3e-5, rtol=1e-4)


def test_c0b_single_device_accumulation_and_step_limit(fixture, tmp_path):
    cfg, data = fixture
    sparse.save_npz(tmp_path / 'counts.npz', sparse.vstack([data.counts] * 7, format='csr'))
    pd.DataFrame({'feature_id': list('ABCDEF')}).to_csv(tmp_path / 'genes.csv', index=False)
    pd.DataFrame({'split': ['train'] * 13 + ['validation'], 'dataset_id': ['a'] * 13 + ['b']}).to_csv(
        tmp_path / 'cells.csv', index=False)
    (tmp_path / 'provenance.json').write_text('{}')
    cfg['training'].update(max_epochs=1, batch_size=8)
    single = run(tmp_path, tmp_path / 'single', cfg, 'C0-B', device_name='cpu')
    cfg['training'].update(batch_size=2, grad_accum_steps=4)
    accumulated = run(tmp_path, tmp_path / 'accumulated', cfg, 'C0-B', device_name='cpu')
    assert accumulated[0]['train']['cells'] == 13
    assert accumulated[0]['train']['optimizer_steps'] == 2
    cfg['training']['max_train_steps'] = 1
    probe = run(tmp_path, tmp_path / 'probe', cfg, 'C0-B', device_name='cpu')
    assert probe[0]['train']['cells'] == 8
    assert probe[0]['train']['optimizer_steps'] == 1
    assert probe[0]['validation']['cells'] == 1
    assert accumulated[0]['validation']['mse'] == pytest.approx(single[0]['validation']['mse'], rel=1e-5)
    weights = torch.load(tmp_path / 'accumulated/checkpoint.pt', weights_only=True, map_location='cpu')['model']
    reference = torch.load(tmp_path / 'single/checkpoint.pt', weights_only=True, map_location='cpu')['model']
    torch.testing.assert_close(weights, reference, atol=3e-5, rtol=1e-4)


@pytest.mark.parametrize('variant', ['C0-B', 'C0-C'])
def test_step_early_stopping_and_mid_epoch_resume(fixture, tmp_path, monkeypatch, variant):
    import train

    cfg, data = fixture
    sparse.save_npz(tmp_path / 'counts.npz', sparse.vstack([data.counts] * 11, format='csr'))
    pd.DataFrame({'feature_id': list('ABCDEF')}).to_csv(tmp_path / 'genes.csv', index=False)
    pd.DataFrame({'split': ['train'] * 20 + ['validation'] * 2, 'dataset_id': ['a'] * 20 + ['b'] * 2}).to_csv(
        tmp_path / 'cells.csv', index=False)
    (tmp_path / 'provenance.json').write_text('{}')
    cfg['model']['dropout'] = .2
    cfg['training'].update(max_epochs=4, batch_size=2, grad_accum_steps=2, validation_every_steps=2,
                           max_optimizer_steps=4,
                           early_stopping={'enabled': True, 'patience': 2, 'min_relative_improvement': .001})

    validation_mse = iter([10.0, 9.995, 10.1])
    original = train.epoch_metrics

    def controlled_validation(model, loader, optimizer, *args, **kwargs):
        result = original(model, loader, optimizer, *args, **kwargs)
        if optimizer is None:
            result['mse'] = next(validation_mse)
        return result

    monkeypatch.setattr(train, 'epoch_metrics', controlled_validation)
    resumed_dir = tmp_path / 'resumed'
    initial = run(tmp_path, resumed_dir, cfg, variant, device_name='cpu')
    initial_summary = json.loads((resumed_dir / 'training_summary.json').read_text())
    assert initial_summary['stop_reason'] == 'max_optimizer_steps'
    assert initial_summary['checks_without_improvement'] == 1
    assert initial_summary['epoch'] == 0 and initial_summary['updates_in_epoch'] == 4
    assert initial_summary['best_optimizer_step'] == 4
    cfg['training']['max_optimizer_steps'] = 12
    resumed = run(tmp_path, resumed_dir, cfg, variant, device_name='cpu', resume=True)
    assert resumed[:2] == initial
    assert [record['optimizer_step'] for record in resumed] == [2, 4, 5, 6]
    assert [record['optimizer_step'] for record in resumed if record['validation'] is not None] == [2, 4, 6]
    assert [record['train']['cells'] for record in resumed] == [8, 8, 4, 4]
    summary = json.loads((resumed_dir / 'training_summary.json').read_text())
    assert summary['stop_reason'] == 'early_stopping'
    assert summary['best_validation_mse'] == 9.995
    assert summary['checks_without_improvement'] == 2
    best = torch.load(resumed_dir / 'best_checkpoint.pt', weights_only=True, map_location='cpu')
    latest = torch.load(resumed_dir / 'checkpoint.pt', weights_only=True, map_location='cpu')
    assert best['progress']['optimizer_steps'] == 4
    assert latest['progress']['optimizer_steps'] == 6
    (resumed_dir / 'training_summary.json').unlink()
    assert run(tmp_path, resumed_dir, cfg, variant, device_name='cpu', resume=True) == resumed
    assert json.loads((resumed_dir / 'training_summary.json').read_text()) == summary

    validation_mse = iter([10.0, 9.995, 10.1])
    uninterrupted = tmp_path / 'uninterrupted'
    run(tmp_path, uninterrupted, cfg, variant, device_name='cpu')
    expected = torch.load(uninterrupted / 'checkpoint.pt', weights_only=True, map_location='cpu')
    torch.testing.assert_close(latest['model'], expected['model'], rtol=0, atol=0)

    validation_mse = iter([10.0, 9.0])
    cfg['training']['max_optimizer_steps'] = 3
    capped = run(tmp_path, tmp_path / 'capped', cfg, variant, device_name='cpu')
    assert [record['optimizer_step'] for record in capped if record['validation'] is not None] == [2, 3]


def test_metadata_selection_retains_nonmalignant_and_excludes_confirmed_gondal(tmp_path):
    from types import SimpleNamespace
    import json

    import pyarrow as pa

    from prepare import select

    class Table:
        def __init__(self, frame):
            self.frame = frame
            self.schema = SimpleNamespace(names=list(frame.columns))

        def read(self, column_names=None, value_filter=None):
            frame = self.frame if value_filter is None else self.frame.query(value_filter)
            table = pa.Table.from_pandas(frame if column_names is None else frame[column_names])
            return SimpleNamespace(concat=lambda: table) if column_names is None else iter([table])

    cfg = yaml.safe_load(Path(__file__).with_name('config.yaml').read_text())
    obs = pd.DataFrame({
        'soma_joinid': range(7), 'dataset_id': ['a', 'a', 'a', 'b', 'g', 'x', 'b'],
        'assay': ["10x 3' v3"] * 6 + ['10x multiome'],
        'disease': ['melanoma', 'normal', 'normal', 'cancer', 'cancer', 'normal', 'normal'],
        'is_primary_data': [True, True, False, True, True, True, True],
        'cell_type': ['tumor', 'immune', 'immune', 'tumor', 'tumor', 'immune', 'immune'],
    })
    datasets = pd.DataFrame({
        'dataset_id': list('abgx'), 'collection_id': list('ABGX'),
        'collection_doi': ['', '', '10.1038/s41597-025-04381-6', ''],
    })
    census = {'census_data': {'homo_sapiens': SimpleNamespace(obs=Table(obs))},
              'census_info': {'datasets': Table(datasets)}}
    report = select(census, cfg, 'synthetic', tmp_path)
    assert report['candidate_dataset_ids'] == ['a', 'b', 'g']
    assert report['final_dataset_ids'] == ['a', 'b']
    assert report['retained_assays']["10x 3' v3"] == {'cells': 3, 'datasets': 2}
    assert set(report['gondal']['confirmed_in_candidates']) == {'g'}
    assert set(pd.read_csv(tmp_path / 'selected_cells.csv').soma_joinid) == {0, 1, 3}
    assert json.loads((tmp_path / 'selection_report.json').read_text())['census_release'] == 'synthetic'
