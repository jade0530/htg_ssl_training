import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch
from torch_geometric.loader import DataLoader
import yaml

import train
from cluster_eval import extract, load_checkpoint
from hierarchical import CellSAGE, FrozenHierarchy, ReferenceBank, cosine_knn, encode_hgt, reference_groups
from model import Cells, HGT, reconstruction_loss
from train import frozen_checkpoint, run


def config():
    root = Path(__file__).parent
    cfg = yaml.safe_load((root / 'config.yaml').read_text())
    cfg.update(yaml.safe_load((root / 'configs/h1-k5.yaml').read_text()))
    cfg['model'].update(hidden_dim=16, dropout=0.0)
    cfg['nodes']['hidden_dim'] = 16
    cfg['hierarchical_encoder']['gnn']['hidden_dim'] = 12
    cfg['graph'].update(fi_mode='none', fi_relation_mode='shared')
    cfg['augmentation']['tissue_dropout']['enabled'] = False
    cfg['augmentation']['cancer_dropout']['enabled'] = False
    return cfg


@pytest.mark.parametrize('k', [5, 10])
def test_chunked_cosine_is_exact_and_split_local(k):
    cells = pd.DataFrame({'split': ['train'] * 16 + ['validation'] * 9 + ['test'],
                          'dataset_id': ['A'] * 13 + ['B'] * 3 + ['A'] * 10})
    groups = reference_groups(cells, 'within_study')
    embeddings = torch.randn(26, 14, generator=torch.Generator().manual_seed(42),
                             requires_grad=True)
    found = cosine_knn(embeddings, groups, k, query_block=2, reference_block=3)
    normalized = torch.nn.functional.normalize(embeddings.detach(), dim=1)
    similarity = normalized @ normalized.T
    for i, row in enumerate(found):
        peers = np.flatnonzero((groups == groups[i]) & (np.arange(len(groups)) != i))
        count = min(k, len(peers))
        ranked = torch.tensor(peers)[similarity[i, peers].topk(count).indices]
        assert torch.equal(row[:count], ranked)
        assert (row[count:] == -1).all()
    assert not found.requires_grad


@pytest.mark.parametrize('depth', [1, 2, 3])
def test_multihop_matches_full_graph(depth):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    vectors = torch.randn(15, 9)
    neighbours = cosine_knn(vectors, np.zeros(len(vectors)), 5, 4, 5)
    incoming = neighbours >= 0
    edges = torch.stack((neighbours[incoming], torch.arange(len(vectors)).repeat_interleave(incoming.sum(1))))
    sage = CellSAGE(9, {'n_gnn': depth, 'hidden_dim': 16, 'residual_scale': 0.1})
    _, full = sage(vectors, edges)
    seeds = torch.tensor([10, 0, 7])
    inputs, subgraph, local = ReferenceBank(vectors, neighbours).neighbourhood(seeds, depth)
    original, predicted = sage(inputs, subgraph)
    torch.testing.assert_close(original[local], vectors[seeds])
    torch.testing.assert_close(predicted[local], full[seeds])


def test_target_counts_are_absent_from_retrieval_and_message_passing():
    torch.manual_seed(16)
    cfg = config()
    cfg['hierarchical_encoder']['gnn']['n_gnn'] = 2
    counts = sparse.csr_matrix(np.arange(1, 25).reshape(6, 4))
    contexts = np.zeros((6, 2), dtype=int)
    cells = Cells(counts, contexts, np.arange(6), {}, cfg, normalize_visible=True)
    masked = cells[0]['gene'].is_target.numpy()
    altered = counts.copy()
    altered.data[:4][masked] *= 2
    after = Cells(altered, contexts, np.arange(6), {}, cfg, normalize_visible=True)
    assert not torch.equal(cells[0]['gene'].target, after[0]['gene'].target)
    torch.testing.assert_close(cells[0]['gene'].expression, after[0]['gene'].expression)
    model = FrozenHierarchy(HGT(4, [2, 2], cfg), cfg)
    model.train()
    assert not model.hgt.training and model.hgt.decoder.training
    first = DataLoader(cells, batch_size=2)
    second = DataLoader(after, batch_size=2)
    bank1 = model.build_bank(encode_hgt(model.hgt, first, 'cpu'), np.zeros(6))
    bank2 = model.build_bank(encode_hgt(model.hgt, second, 'cpu'), np.zeros(6))
    assert torch.equal(bank1.neighbours, bank2.neighbours)
    batch = next(iter(first))
    prediction1, owner, _ = model(batch, bank1)
    prediction2, _, _ = model(batch, bank2)
    torch.testing.assert_close(prediction1, prediction2)
    loss = reconstruction_loss(prediction1, batch['gene'].target, owner, batch.num_graphs, cfg['loss'])
    loss.backward()
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.sage.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.hgt.decoder.parameters())
    assert all(p.grad is None for name, p in model.hgt.named_parameters()
               if not name.startswith('decoder.'))


@pytest.mark.parametrize('refresh', [False, True])
def test_c0_initialization_h1_resume_and_clustering(tmp_path, monkeypatch, refresh):
    data = tmp_path / 'fixture'
    data.mkdir()
    cells = pd.DataFrame({'soma_joinid': range(16), 'dataset_id': ['A'] * 9 + ['B'] * 7,
                          'split': ['train'] * 9 + ['validation'] * 7,
                          'tissue': ['lung'] * 16})
    cells.to_csv(data / 'cells.csv', index=False)
    features = list('ABCD')
    pd.DataFrame({'feature_id': features, 'feature_name': features}).to_csv(data / 'genes.csv', index=False)
    counts = sparse.csr_matrix(np.random.default_rng(7).integers(1, 10, (16, 4)))
    sparse.save_npz(data / 'counts.npz', counts)
    (data / 'provenance.json').write_text('{}')
    cfg = config()
    cfg['training'].update(batch_size=3, max_epochs=1)
    c0 = tmp_path / 'c0'
    hierarchy = cfg.pop('hierarchical_encoder')
    run(data, c0, cfg, 'C0', device_name='cpu')
    cfg['hierarchical_encoder'] = hierarchy
    hierarchy['graph']['refresh_knn'] = refresh
    build_bank = train.build_ssl_bank
    schedules = []

    def track_bank(model, loader, groups, device):
        schedules.append((loader.dataset.training, loader.dataset.epoch))
        return build_bank(model, loader, groups, device)

    monkeypatch.setattr(train, 'build_ssl_bank', track_bank)
    c0_path = c0 / 'checkpoint.pt'
    c0_state = torch.load(c0_path, weights_only=True)
    with pytest.raises(ValueError, match='overlap'):
        frozen_checkpoint(c0_path, cfg, c0_state['input_hashes'], ['A'], ['A'])

    h1 = tmp_path / 'h1'
    history = run(data, h1, cfg, 'C0', device_name='cpu', c0_checkpoint=c0_path)
    assert history[0]['reference_banks']['train']['reference_edges'] == 45
    assert history[0]['reference_banks']['validation']['reference_edges'] == 35
    assert np.isfinite(history[0]['validation']['loss'])
    state = torch.load(h1 / 'checkpoint.pt', weights_only=True)
    assert state['c0_origin']['sha256'] == hashlib.sha256(c0_path.read_bytes()).hexdigest()
    for name, weight in c0_state['model'].items():
        if not name.startswith('decoder.'):
            assert torch.equal(weight, state['model'][f'hgt.{name}'])
    cfg['training']['max_epochs'] = 2
    run(data, h1, cfg, 'C0', device_name='cpu', resume=True)
    assert len(torch.load(h1 / 'checkpoint.pt', weights_only=True)['history']) == 2
    assert schedules == [(False, 0), (True, 0), (False, 0), (True, int(refresh))]
    pretrained = load_checkpoint('H1', {'checkpoint': h1 / 'checkpoint.pt'}, data, 'cpu')
    pretrained['mapping'] = np.arange(4)
    refined, original = extract(counts, cells, np.arange(9, 16), pretrained, 2, 'cpu',
                                return_original=True)
    assert refined.shape == original.shape == (7, cfg['model']['hidden_dim'])
    assert not np.allclose(refined, original)
