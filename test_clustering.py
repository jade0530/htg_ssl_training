"""Checks use tiny fixtures and an untrained checkpoint without an optimizer step."""
import copy
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch
import yaml

from cluster_eval import (cluster, common_rows, evaluate, extract, label_metrics,
                          load_checkpoint, read_bundle, sha256)
from model import HGT, VARIANTS


def read_config(filename):
    return yaml.safe_load(Path(__file__).with_name(filename).read_text())


def test_label_scores_and_missing_annotations():
    scores = label_metrics(['T', 'T', 'B', 'B', 'unknown'], ['1', '1', '0', '0', '9'],
                           [True, True, True, True, False])
    assert scores['ari'] == scores['nmi'] == 1
    assert scores['n_clusters'] == 3
    assert scores['n_cell_types'] == 2
    assert scores['annotation_pct'] == 80
    assert label_metrics(['unknown'], ['1'], [False])['ari'] is None
    assert label_metrics(['T'], ['1'], [True])['nmi'] is None


def test_common_intersection_for_all_variants():
    counts = sparse.csr_matrix([[1, 0, 0], [0, 2, 0], [0, 0, 3], [0, 0, 0], [1, 0, 0], [1, 0, 0]])
    genes = pd.Index(['a', 'b', 'c'])
    cells = pd.DataFrame({'_evaluation_id': list('vwxyzq'),
                          'dataset_id': ['validation', 'validation', 'validation', 'validation', 'seen', 'train'],
                          'split': ['validation'] * 5 + ['train']})
    vocabularies = [genes, pd.Index(['a', 'c']),
                    pd.Index(['a', 'b']), genes]
    methods = {variant: {'gene_ids': vocabulary, 'training_datasets': {'seen'} if variant == 'C3' else set()}
               for variant, vocabulary in zip(VARIANTS, vocabularies)}
    cfg = read_config('clustering.yaml')
    rows, exclusions = common_rows(counts, cells, methods, genes, cfg)
    assert rows.tolist() == [0]
    assert exclusions.loc[1, 'C1_unmapped_detected_gene']
    assert exclusions.loc[2, 'C2_unmapped_detected_gene']
    assert exclusions.loc[3, 'empty_counts']
    assert exclusions.loc[4, 'C3_training_dataset']
    assert not exclusions.loc[5, 'requested_split']


def test_seeded_clustering_is_deterministic():
    cfg = read_config('clustering.yaml')
    cfg.update(n_neighbors=4, neighbor_backend='sklearn')
    rng = np.random.default_rng(42)
    points = np.vstack([rng.normal(loc=value, size=(10, 4)) for value in [0, 10]])
    first, _ = cluster(points, cfg)
    second, _ = cluster(points, cfg)
    assert first.obs.leiden.equals(second.obs.leiden)


def test_checkpoint_and_synthetic_end_to_end(tmp_path):
    torch.manual_seed(11)
    torch.set_num_threads(2)
    data = tmp_path / 'fixture'
    data.mkdir()
    cells = pd.DataFrame({
        'soma_joinid': [f'{i:03}' for i in [4, 1, 5, 8, 7, 11, 12, 13, 20, 21, 23, 22]],
        'split': ['train'] * 2 + ['validation'] * 10,
        'dataset_id': ['training'] * 2 + ['held_out'] * 8 + ['small'] * 2,
        'tissue': ['lung'] * 12, 'disease': ['cancer'] * 12,
        'cell_type': ['T', 'B', 'T', 'B', 'T', 'B', 'T', 'B', 'unknown', '', 'T', 'T'],
    })
    cells.to_csv(data / 'cells.csv', index=False)
    pd.DataFrame({'feature_id': list('ABCD'), 'feature_name': list('ABCD')}).to_csv(data / 'genes.csv', index=False)
    counts = np.array([[12, 1, 3, 0], [1, 12, 0, 3]] * 6)
    sparse.save_npz(data / 'counts.npz', sparse.csr_matrix(counts))
    (data / 'provenance.json').write_text('{}')
    cfg = read_config('config.yaml')
    cfg['graph'].update(fi_mode='none', fi_relation_mode='shared')
    cfg['model'].update(hidden_dim=16)
    for aug in cfg['augmentation'].values():
        aug['probability'] = 1
    hashes = {name: sha256(data / name) for name in ('genes.csv', 'cells.csv', 'provenance.json')}
    checkpoint = tmp_path / 'checkpoint.pt'
    model = HGT(4, [3, 3], cfg)
    torch.save({'config': cfg, 'input_hashes': hashes, 'fi': None, 'model': model.state_dict()}, checkpoint)
    spec = {'checkpoint': str(checkpoint)}
    cfg = read_config('clustering.yaml')
    cfg.update(data=str(data), models={'C0': spec}, device='cpu', min_study_cells=4,
               n_neighbors=3, neighbor_backend='sklearn')
    method = load_checkpoint('C0', spec, data, 'cpu')
    assert not method['model'].training
    assert not method['config']['mask']['enabled']
    assert all(not aug['enabled'] for aug in method['config']['augmentation'].values())
    assert not any(key.startswith('leiden') for key in method['config'])
    with pytest.raises(ValueError, match='graph settings'):
        load_checkpoint('C3', spec, data, 'cpu')
    matrix, meta, genes = read_bundle(data)
    rows, _ = common_rows(matrix, meta, {'C0': method}, pd.Index(genes.feature_id), cfg)
    first = extract(matrix, meta, rows, method, 2, 'cpu')
    changed = meta.assign(cell_type='different label')
    second = extract(matrix, changed, rows, method, 2, 'cpu')
    np.testing.assert_array_equal(first, second)
    assert first.shape == (10, 16)
    original, _ = cluster(first, cfg)
    shuffled, _ = cluster(second, cfg)
    assert original.obs.leiden.equals(shuffled.obs.leiden)
    destination = tmp_path / 'evaluation'
    metrics = evaluate(copy.deepcopy(cfg), destination)
    assert metrics.model.tolist() == ['C0', 'PCA']
    assert metrics.n_annotated_cells.tolist() == [8, 8]
    assert metrics.held_out_verified.all()
    output = ad.read_h5ad(destination / 'embeddings.h5ad')
    assert output.obs_names.tolist() == cells.soma_joinid.iloc[2:].tolist()
    np.testing.assert_allclose(output.obsm['X_C0'], first, rtol=1e-5, atol=1e-6)
    studies = pd.read_csv(destination / 'study_eligibility.csv').set_index('dataset_id')
    assert studies.loc['small', 'status'] == 'insufficient_cells'
    assert studies.loc['held_out', 'status'] == 'eligible'
    assert set(pd.read_csv(destination / 'metrics_by_study.csv').dataset_id) == {'held_out'}
    assert (destination / 'figures/ari_nmi_comparison.png').stat().st_size > 0
