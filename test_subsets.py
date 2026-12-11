import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
import torch
import yaml

from model import Cells
from subsets import FRACTIONS, fetch, manifest_path, nested_manifests
from train import run


def test_nested_sampling_and_one_percent_training(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    metadata = pd.DataFrame({
        'soma_joinid': np.arange(1, 307),
        'dataset_id': ['large'] * 240 + ['medium'] * 50 + ['small'] * 10 + ['heldout'] * 6,
        'tissue': 'breast', 'disease': 'cancer', 'assay': "10x 3' v3",
    })
    metadata['study_id'] = metadata.dataset_id
    train, validation = metadata.iloc[:300], metadata.iloc[300:]
    manifests = tmp_path / 'manifests'
    repeated = tmp_path / 'repeated'
    nested_manifests(train, validation, 'dataset_id', 'test', 42, manifests)
    nested_manifests(train.sample(frac=1, random_state=7), validation.iloc[::-1],
                     'dataset_id', 'test', 42, repeated)
    previous = []
    for fraction in FRACTIONS:
        path = manifest_path(manifests, fraction)
        assert path.read_bytes() == (repeated / path.name).read_bytes()
        selected = pd.read_csv(path)
        assert len(selected) == round(300 * fraction)
        assert selected.soma_joinid.tolist()[:len(previous)] == previous
        previous = selected.soma_joinid.tolist()
    expected = pd.read_csv(manifest_path(manifests, .01))
    assert set(expected.dataset_id) == {'large', 'medium', 'small'}
    assert (manifests / 'validation.csv').read_bytes() == (repeated / 'validation.csv').read_bytes()

    cached = tmp_path / 'cache'
    cached.mkdir()
    metadata['split'] = np.where(metadata.dataset_id == 'heldout', 'validation', 'train')
    metadata.to_csv(cached / 'cells.csv', index=False)
    pd.DataFrame({'feature_id': list('ABCD'), 'feature_name': list('ABCD')}).to_csv(
        cached / 'genes.csv', index=False)
    counts = sparse.csr_matrix(rng.integers(1, 10, size=(len(metadata), 4)))
    sparse.save_npz(cached / 'counts.npz', counts)
    (cached / 'provenance.json').write_text(json.dumps({'census_release': 'test'}))
    pilot = tmp_path / 'pilot'
    # No Census object is needed when all requested cells are cached.
    fetch(None, manifests, .01, [cached], 32, pilot, expression_layer='raw')
    assert json.loads((pilot / 'provenance.json').read_text())['downloaded_cells'] == 0
    prepared = pd.read_csv(pilot / 'cells.csv')
    np.testing.assert_array_equal(sparse.load_npz(pilot / 'counts.npz').toarray(),
                                  counts[prepared.soma_joinid.to_numpy() - 1].toarray())

    calls = []

    def get_anndata(census, **kwargs):
        ids = kwargs['obs_coords'][::-1]
        calls.extend(ids.tolist())
        return SimpleNamespace(
            X=counts[ids - 1],
            obs=metadata.set_index('soma_joinid', drop=False).loc[ids],
            var=pd.read_csv(cached / 'genes.csv'),
        )

    import cellxgene_census

    monkeypatch.setattr(cellxgene_census, 'get_anndata', get_anndata)
    obs = SimpleNamespace(schema=SimpleNamespace(names=list(metadata)))
    census = {'census_data': {'homo_sapiens': SimpleNamespace(obs=obs)}}
    next_pilot = tmp_path / 'larger'
    fetch(census, manifests, .10, [pilot], 8, next_pilot, expression_layer='raw')
    wanted = pd.read_csv(manifest_path(manifests, .10)).soma_joinid
    assert len(calls) == 27
    assert set(calls) == set(wanted) - set(prepared.soma_joinid)
    assert json.loads((next_pilot / 'provenance.json').read_text())['cached_cells'] == 9

    config = yaml.safe_load(Path(__file__).with_name('config.yaml').read_text())
    config['data'].update(train_fraction=.01, subsets_dir=str(manifests))
    config['model']['hidden_dim'] = 16
    config['training'].update(max_epochs=1, batch_size=4)
    # Train from a larger cache bundle to verify the loader follows the manifest.
    summary = run(cached, tmp_path / 'run', config, variant='C0', device_name='cpu')[0]
    assert summary['train']['cells'] == 3 and summary['validation']['cells'] == 6
    assert np.isfinite(summary['train']['loss'])

    left = Cells(counts, np.zeros((len(metadata), 2), dtype=int), [300], {}, config,
                 cell_keys=metadata.soma_joinid.to_numpy())
    right = Cells(counts[300:301], np.zeros((1, 2), dtype=int), [0], {}, config,
                  cell_keys=[metadata.soma_joinid.iloc[300]])
    assert torch.equal(left[0]['gene'].is_target, right[0]['gene'].is_target)
    assert torch.equal(left[0]['gene'].target, right[0]['gene'].target)


def test_census_normalized_fetch_and_graph_preserve_the_census_scale(tmp_path, monkeypatch):
    import cellxgene_census
    from expression import compare_expression_layers

    directory = tmp_path / 'manifests'
    directory.mkdir()
    pd.DataFrame({'soma_joinid': [1], 'dataset_id': ['train']}).to_csv(
        directory / 'train_50pct.csv', index=False)
    pd.DataFrame({'soma_joinid': [2], 'dataset_id': ['validation']}).to_csv(
        directory / 'validation.csv', index=False)
    (directory / 'manifest_info.json').write_text(json.dumps({'census_release': 'fixture'}))
    metadata = pd.DataFrame({'soma_joinid': [1, 2], 'dataset_id': ['train', 'validation'],
                             'raw_sum': [100, 240], 'nnz': [630, 630]}).set_index('soma_joinid', drop=False)
    genes = pd.DataFrame({'feature_id': [f'gene-{i}' for i in range(630)], 'feature_name': ''})
    # The first row intentionally does not sum to one so any accidental
    # row renormalization would change graph inputs and targets.
    source = sparse.csr_matrix(np.full((2, 630), 0.001, dtype=np.float32))
    calls = []

    def read(census, **kwargs):
        assert kwargs['X_name'] == 'normalized'
        ids = kwargs['obs_coords'][::-1]
        calls.extend(ids.tolist())
        return SimpleNamespace(X=source[ids - 1], obs=metadata.loc[ids], var=genes)

    monkeypatch.setattr(cellxgene_census, 'get_anndata', read)
    obs = SimpleNamespace(schema=SimpleNamespace(names=list(metadata)))
    census = {'census_data': {'homo_sapiens': SimpleNamespace(obs=obs)}}
    bundle = tmp_path / 'bundle'
    fetch(census, directory, .50, [], 50, bundle)
    assert set(calls) == {1, 2}
    assert json.loads((bundle / 'provenance.json').read_text())['expression_layer'] == 'normalized'
    prepared = pd.read_csv(bundle / 'cells.csv')
    assert prepared.raw_library_size.tolist() == [240, 100]
    assert prepared.detected_gene_count.tolist() == [630, 630]
    values = sparse.load_npz(bundle / 'counts.npz')
    np.testing.assert_array_equal(values.data, source.data)
    copied = tmp_path / 'copied_bundle'
    fetch(None, directory, .50, [bundle], 50, copied)
    assert json.loads((copied / 'provenance.json').read_text())['cached_cells'] == 2

    cfg = yaml.safe_load(Path(__file__).with_name('config.yaml').read_text())
    cfg['graph'].update(fi_mode='none', fi_relation_mode='shared', visible_gene_budget=512)
    data = Cells(values, np.zeros((2, 2), dtype=int), [0, 1], {}, cfg, expression_layer='normalized')
    graph = data[0]
    assert graph['gene'].num_nodes == 512
    assert not torch.isin(graph['gene'].gene_id, graph['cell'].target_gene_id).any()
    torch.testing.assert_close(graph['gene'].expression, torch.full((512, 1), np.log1p(10)))
    torch.testing.assert_close(graph['cell'].target_expression,
                               torch.full_like(graph['cell'].target_expression, np.log1p(10)))

    raw = sparse.csr_matrix([[0, 3, 1], [8, 0, 2]])
    normalized = sparse.csr_matrix([[0, .75, .25], [.8, 0, .2]])
    report = compare_expression_layers(raw, normalized)
    assert report['maximum_absolute_difference'] == report['mean_absolute_difference'] == 0
