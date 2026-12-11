"""Build nested Census manifests and materialize one sparse expression subset."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from expression import (EXPRESSION_LAYERS, add_expression_qc, bundle_expression_layer,
                        compare_expression_layers)
from prepare import OBS, batches, groups, write_json

FRACTIONS = (0.01, 0.10, 0.25, 0.50, 0.75, 1.0)
KEYS = ['soma_joinid', 'dataset_id']


def manifest_path(directory, fraction):
    if fraction not in FRACTIONS:
        raise ValueError(f'train_fraction must be one of {FRACTIONS}.')
    return directory / f'train_{round(100 * fraction)}pct.csv'


def stable_order(ids, seed):
    # SplitMix64 gives a seeded order independent of SOMA batch boundaries.
    value = np.asarray(ids, dtype=np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    value = (value ^ (value >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> 27)) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> 31)


def nested_manifests(train, validation, study_by, release, seed, output):
    if train.empty or validation.empty or train.soma_joinid.duplicated().any() or validation.soma_joinid.duplicated().any():
        raise ValueError('Require nonempty splits with unique Census IDs.')
    if set(train.study_id) & set(validation.study_id) or train.soma_joinid.isin(validation.soma_joinid).any():
        raise ValueError('Training and validation overlap.')
    train = train.assign(_priority=stable_order(train.soma_joinid, seed)).sort_values('_priority')
    group = train.groupby('study_id', observed=True, sort=False)
    within = group.cumcount()
    # Give each study one early slot. Rank the remainder by the fraction of
    # that study already taken, so large studies then contribute proportionally.
    rank = (within + 0.5) / group.soma_joinid.transform('size')
    train = train.assign(_rank=rank.where(within > 0, -1)).sort_values(['_rank', '_priority'])
    output.mkdir(parents=True, exist_ok=False)
    validation.sort_values('soma_joinid')[KEYS].to_csv(output / 'validation.csv', index=False)
    report = []
    for fraction in FRACTIONS:
        requested = (len(train) * round(100 * fraction) + 99) // 100
        subset = train.iloc[:requested]
        subset[KEYS].to_csv(manifest_path(output, fraction), index=False)
        study_counts = subset.study_id.value_counts().to_dict()
        distributions = {f'{column}_counts': json.dumps(subset[column].value_counts(dropna=False).to_dict(), sort_keys=True)
                         for column in ('disease', 'tissue', 'assay')}
        report.append(dict(fraction=fraction, requested_cells=requested, actual_cells=len(subset),
                           eligible_training_cells=len(train), validation_cells=len(validation),
                           studies_represented=len(study_counts), pct_studies_represented=100 * len(study_counts) / train.study_id.nunique(),
                           cells_by_study=json.dumps(study_counts, sort_keys=True), seed=seed,
                           census_release=release, study_key=study_by, nested_prefix_verified=True,
                           no_train_validation_study_overlap=True, **distributions))
    pd.DataFrame(report).to_csv(output / 'sampling_report.csv', index=False)
    write_json(output / 'manifest_info.json', {
        'census_release': release, 'split_by': study_by, 'sampling_seed': seed,
        'context_vocabularies': {
            column: {value: i for i, value in enumerate(sorted(set(train[column]) - {''}), 2)}
            for column in ('tissue', 'disease')
        },
    })


def generate(census, selection, cfg, report, output, seed):
    data = cfg['data']
    manifest = pd.read_csv(selection / 'candidate_datasets.csv', keep_default_na=False)
    pilot = pd.read_csv(selection / 'selected_cells.csv', keep_default_na=False)
    validation = pilot.loc[pilot.split == 'validation', KEYS].copy()
    ids = report['final_dataset_ids']
    key = report['split_by']
    grouping = manifest.set_index('dataset_id', drop=False).loc[ids, key]
    if 'validation_dataset_ids' in report:
        validation_ids = set(report['validation_dataset_ids'])
    else:
        # Reconstruct the existing pilot split with its original seed and rule.
        studies = sorted(grouping.unique())
        share = data.get('validation_fraction', 0.2)
        n_val = min(len(studies) - 1, max(1, round(len(studies) * share)))
        val_groups = set(np.random.default_rng(report['pilot_seed']).permutation(studies)[:n_val])
        validation_ids = set(grouping[grouping.isin(val_groups)].index)
    if not set(validation.dataset_id) <= validation_ids or set(pilot.loc[pilot.split == 'train', 'dataset_id']) & validation_ids:
        raise ValueError('Selection inputs do not reproduce the existing training/validation split.')
    assays = list(report['retained_assays'])
    primary = report.get('primary_data_only', data['primary_data_only'])
    table = census['census_data']['homo_sapiens'].obs
    columns = [*KEYS, 'disease', 'tissue', 'assay', 'raw_sum']
    results = []
    eligible_total = 0
    zero_train = 0
    for group_ids in groups(ids, size=300):
        query = 'dataset_id in ' + json.dumps(group_ids) + ' and assay in ' + json.dumps(assays)
        if primary:
            query += ' and is_primary_data == True'
        for frame in batches(table, columns, query):
            eligible_total += len(frame)
            frame = frame.loc[~frame.dataset_id.isin(validation_ids)].copy()
            zero_train += int((frame.raw_sum <= 0).sum())
            frame = frame.loc[frame.raw_sum > 0].drop(columns='raw_sum')
            frame['study_id'] = frame.dataset_id.map(grouping)
            for column in ('disease', 'tissue', 'assay'):
                frame[column] = frame[column].astype('string').fillna('')
            results.append(frame)
    if eligible_total != report['stage_counts']['after_exact_assay_filter']['cells']:
        raise ValueError('Pinned metadata count differs from the original selection. Check the selection config.')
    validation['study_id'] = validation.dataset_id.map(grouping)
    nested_manifests(pd.concat(results, ignore_index=True), validation, key,
                     report['census_release'], seed, output)
    path = output / 'sampling_report.csv'
    sampling = pd.read_csv(path)
    sampling['zero_library_training_cells_excluded'] = zero_train
    sampling.to_csv(path, index=False)


def read_manifests(directory, fraction):
    train = pd.read_csv(manifest_path(directory, fraction), usecols=KEYS)
    validation = pd.read_csv(directory / 'validation.csv', usecols=KEYS)
    return pd.concat([validation.assign(split='validation'), train.assign(split='train')], ignore_index=True)


def get_manifest_rows(cells, directory, fraction):
    manifest = read_manifests(directory, fraction)
    if manifest.soma_joinid.duplicated().any() or cells.soma_joinid.duplicated().any():
        raise ValueError('Census IDs must be unique across the training and validation rows.')
    rows = pd.Index(cells.soma_joinid).get_indexer(manifest.soma_joinid)
    if (rows < 0).any():
        raise ValueError('Prepared counts are missing manifest cells. Run subsets.py fetch for this fraction.')
    if not np.array_equal(cells.dataset_id.iloc[rows], manifest.dataset_id) or not np.array_equal(cells.split.iloc[rows], manifest.split):
        raise ValueError('Manifest dataset or split does not match the prepared counts.')
    val = manifest.split.eq('validation').to_numpy()
    return rows[~val], rows[val]


def fetch(census, directory, fraction, caches, chunk_size, output, expression_layer='normalized'):
    from cellxgene_census import get_anndata

    expression_layer = bundle_expression_layer({'expression_layer': expression_layer})
    requested = read_manifests(directory, fraction)
    info = json.loads((directory / 'manifest_info.json').read_text())
    if requested.soma_joinid.duplicated().any() or chunk_size < 1:
        raise ValueError('Require unique manifest coordinates and positive chunk size.')
    matrices, metadata = [], []
    remaining = requested.set_index('soma_joinid').sort_index()
    genes = None
    for cache in caches:
        provenance = json.loads((cache / 'provenance.json').read_text())
        if provenance['census_release'] != info['census_release']:
            raise ValueError(f'Cache release does not match manifest: {cache}')
        if bundle_expression_layer(provenance) != expression_layer:
            continue
        cache_cells = pd.read_csv(cache / 'cells.csv', keep_default_na=False)
        matching = cache_cells.soma_joinid.isin(remaining.index)
        if not matching.any():
            continue
        vocab = pd.read_csv(cache / 'genes.csv', keep_default_na=False)
        cache_counts = sparse.load_npz(cache / 'counts.npz').tocsr()
        if cache_counts.shape != (len(cache_cells), len(vocab)) or cache_cells.soma_joinid.duplicated().any():
            raise ValueError(f'Invalid sparse expression cache: {cache}')
        if genes is not None and not genes.equals(vocab):
            raise ValueError(f'Cache gene vocabulary mismatch: {cache}')
        genes = vocab
        cells = cache_cells.loc[matching].copy()
        if not np.array_equal(cells.dataset_id, remaining.loc[cells.soma_joinid, 'dataset_id']):
            raise ValueError(f'Cache dataset metadata mismatch: {cache}')
        matrices.append(cache_counts[matching.to_numpy()])
        metadata.append(cells)
        remaining = remaining.drop(cells.soma_joinid)
    cached_count = len(requested) - len(remaining)
    if len(remaining):
        table = census['census_data']['homo_sapiens'].obs
        columns = [column for column in OBS if column in table.schema.names]
        for offset in range(0, len(remaining), chunk_size):
            ids = remaining.index[offset:offset + chunk_size].to_numpy()
            sample = get_anndata(census, organism='homo_sapiens', X_name=expression_layer, obs_coords=ids,
                                 obs_column_names=columns, var_column_names=['feature_id', 'feature_name'])
            vocab = sample.var[['feature_id', 'feature_name']].reset_index(drop=True)
            if genes is not None and not np.array_equal(genes, vocab):
                raise ValueError('Census and cache gene vocabularies differ.')
            genes = vocab
            metadata.append(sample.obs.reset_index(drop=True))
            matrices.append(sparse.csr_matrix(sample.X))
    cells = pd.concat(metadata, ignore_index=True)
    order = pd.Index(cells.soma_joinid).get_indexer(requested.soma_joinid)
    if (order < 0).any() or len(order) != len(cells):
        raise ValueError('Fetched expression does not match requested coordinates.')
    counts = sparse.vstack(matrices, format='csr')[order]
    counts.sum_duplicates()
    counts.eliminate_zeros()
    counts.sort_indices()
    if not np.isfinite(counts.data).all() or (counts.data < 0).any() or (counts.getnnz(axis=1) == 0).any():
        raise ValueError('Invalid or empty Census expression in manifest. Inspect source cell IDs.')
    cells = cells.iloc[order].reset_index(drop=True)
    if not np.array_equal(cells.dataset_id, requested.dataset_id):
        raise ValueError('Fetched dataset IDs do not match the manifests.')
    cells['split'] = requested.split
    add_expression_qc(cells, counts, expression_layer)
    output.mkdir(parents=True, exist_ok=False)
    sparse.save_npz(output / 'counts.npz', counts)
    cells.to_csv(output / 'cells.csv', index=False)
    genes.to_csv(output / 'genes.csv', index=False)
    write_json(output / 'provenance.json', {**info, 'train_fraction': fraction, 'expression_layer': expression_layer,
               'cached_cells': cached_count, 'downloaded_cells': len(remaining)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('generate')
    create.add_argument('selection', type=Path)
    create.add_argument('output', type=Path)
    create.add_argument('--config', type=Path, default=Path(__file__).with_name('config.yaml'))
    create.add_argument('--seed', type=int, default=42)
    materialize = commands.add_parser('fetch')
    materialize.add_argument('manifests', type=Path)
    materialize.add_argument('output', type=Path)
    materialize.add_argument('--fraction', type=float, choices=FRACTIONS, default=0.01)
    materialize.add_argument('--cache', type=Path, action='append', default=[])
    materialize.add_argument('--chunk-size', type=int, default=2048)
    materialize.add_argument('--expression-layer', choices=EXPRESSION_LAYERS, default='normalized')
    compare = commands.add_parser('check-normalized', help='Compare the two expression layers on a few manifest cells.')
    compare.add_argument('manifests', type=Path)
    compare.add_argument('--fraction', type=float, choices=FRACTIONS, default=0.50)
    compare.add_argument('--cells', type=int, default=10)
    args = parser.parse_args()

    import cellxgene_census

    if args.command == 'generate':
        report = json.loads((args.selection / 'selection_report.json').read_text())
        cfg = yaml.safe_load(args.config.read_text())
        with cellxgene_census.open_soma(census_version=report['census_release']) as census:
            generate(census, args.selection, cfg, report, args.output, args.seed)
    else:
        info = json.loads((args.manifests / 'manifest_info.json').read_text())
        with cellxgene_census.open_soma(census_version=info['census_release']) as census:
            if args.command == 'fetch':
                fetch(census, args.manifests, args.fraction, args.cache, args.chunk_size, args.output,
                      args.expression_layer)
            else:
                if args.cells < 1:
                    parser.error('--cells must be positive.')
                rows = read_manifests(args.manifests, args.fraction)
                ids = rows.soma_joinid.sample(n=min(args.cells, len(rows)), random_state=42).to_numpy()
                sample = cellxgene_census.get_anndata(
                    census, organism='homo_sapiens', obs_coords=ids, X_name='normalized', X_layers=['raw'],
                    obs_column_names=['soma_joinid', 'assay'], var_column_names=['feature_id'])
                if not np.array_equal(np.sort(sample.obs.soma_joinid), np.sort(ids)):
                    raise ValueError('The expression query returned different cells from the comparison manifest.')
                report = compare_expression_layers(sample.layers['raw'], sample.X)
                print(json.dumps({**report, 'census_release': info['census_release'],
                                  'assays': sorted(sample.obs.assay.unique())}, indent=2))


if __name__ == '__main__':
    import sys

    if sys.argv[1:2] == ['cancer-v2']:
        from cancer_v2.cli import main as cancer_v2_main

        cancer_v2_main(sys.argv[2:])
    else:
        main()
