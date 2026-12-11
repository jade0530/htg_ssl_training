"""Collection-blocked splitting and sampling exclusively from frozen eligibility."""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from subsets import FRACTIONS, KEYS, manifest_path, nested_manifests, read_manifests, stable_order
from .assays import ASSAY_COLUMNS, add_assay_flags
from .cohort import CENSUS_VERSION
from .malignant_screen import FILTER_MODE
from .ontology import sha256, write_json

IDENTITY_FIELDS = ['entity_type', 'dataset_id', 'local_id', 'canonical_id', 'evidence']
SPLIT_COLUMNS = [*KEYS, 'collection_id', 'split']
COHORT_COLUMNS = [*KEYS, 'collection_id', 'donor_id', 'sample_id', 'tissue', 'disease', 'assay', 'cell_type']
SHARED_VERSION = 1


def read_identities(path):
    if path is None:
        return pd.DataFrame(columns=IDENTITY_FIELDS)
    frame = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    if not set(IDENTITY_FIELDS) <= set(frame):
        raise ValueError(f'Identity crosswalk requires {IDENTITY_FIELDS}.')
    if frame[IDENTITY_FIELDS].eq('').any().any() or not set(frame.entity_type) <= {'patient', 'sample'}:
        raise ValueError('Every crosswalk row requires a sourced patient or sample link.')
    if frame.duplicated(['entity_type', 'dataset_id', 'local_id']).any():
        raise ValueError('Crosswalk contains duplicate or conflicting identities.')
    return frame


def identity_collections(cells, crosswalk):
    confirmed = {}
    coverage = {}
    for kind, field in [('patient', 'donor_id'), ('sample', 'sample_id')]:
        keys = ['dataset_id', field]
        populated = cells[field].fillna('').str.casefold().ne('')
        records = cells.loc[populated, [*keys, 'collection_id']].drop_duplicates()
        aliases = crosswalk[crosswalk.entity_type.eq(kind)].rename(columns={'local_id': field})
        linked = records.merge(aliases[[*keys, 'canonical_id']], on=keys, how='inner', validate='many_to_one')
        confirmed[kind] = linked.groupby('canonical_id').collection_id.agg(set).to_dict()
        coverage[kind] = {'distinct_dataset_local_ids': len(records), 'crosswalk_mapped_local_ids': len(linked),
                          'confirmed_ids': len(confirmed[kind])}
    return confirmed, coverage


def collection_splits(cells, settings, crosswalk, validation_collections=None):
    if cells.soma_joinid.duplicated().any():
        raise ValueError('Frozen manifest contains duplicate Census cell IDs.')
    collections = sorted(cells.collection_id.unique())
    if '' in collections or len(collections) < 3:
        raise ValueError('At least three populated collections are required for train, validation and test.')
    test = set(settings['test_collection_ids'])
    if not test or not test <= set(collections) or not settings['test_evidence'].strip():
        raise ValueError('Provide an eligible independent test collection and source evidence.')

    identities, coverage = identity_collections(cells, crosswalk)
    components = {group: {group} for group in collections}
    reserved_hits = {}
    for kind, links in identities.items():
        reserved = set(settings.get(f'reserved_ici_{kind}_ids', []))
        for identifier, linked in links.items():
            if identifier in reserved:
                reserved_hits[f'{kind}:{identifier}'] = sorted(linked)
            connected = set().union(*(components[group] for group in linked))
            for group in connected:
                components[group] = connected
    if reserved_hits or set(cells.dataset_id) & set(settings['reserved_ici_dataset_ids']) or (
            set(collections) & set(settings['reserved_ici_collection_ids'])):
        raise ValueError('Known reserved ICI cohort overlaps the eligible pool. Update cohort exclusions and rebuild.')
    if set().union(*(components[group] for group in test)) != test:
        raise ValueError('A confirmed patient or sample links a test collection to another eligible collection.')
    pools = sorted({tuple(sorted(components[group])) for group in collections if group not in test})
    if validation_collections is not None:
        pools = [pool for pool in pools if validation_collections.intersection(pool)]
    if len(pools) < 2:
        raise ValueError('Unable to separate the remaining collection groups into train and validation.')
    rng = np.random.default_rng(settings['seed'])
    count = min(len(pools) - 1, max(1, round(len(pools) * settings['validation_collection_fraction'])))
    validation = {group for i in rng.permutation(len(pools))[:count] for group in pools[i]}
    assignment = {group: ('test' if group in test else 'validation' if group in validation else 'train')
                  for group in collections}
    for links in identities.values():
        if any(len({assignment[group] for group in linked}) > 1 for linked in links.values()):
            raise AssertionError('Confirmed patient or sample crossed splits.')
    report = {
        'collections_by_split': {split: sorted(key for key, value in assignment.items() if value == split)
                                 for split in ('train', 'validation', 'test')},
        'collection_overlap': False, 'confirmed_patient_overlap': False, 'confirmed_sample_overlap': False,
        'known_reserved_ici_overlap': False, 'identity_coverage': coverage,
        'reserved_ici_reference_supplied': bool(settings['reserved_ici_dataset_ids']
                                               or settings['reserved_ici_collection_ids']
                                               or settings.get('reserved_ici_patient_ids')
                                               or settings.get('reserved_ici_sample_ids')),
        'reserved_ici_inventory_complete': settings.get('reserved_ici_inventory_complete', False),
        'limits': [
            'Local donor and sample IDs are not global identifiers. Only sourced crosswalk entries can verify identities across collections.',
            'Census may lack sample IDs. Absence of a crosswalk match does not prove absence of biological duplication.',
        ],
    }
    return assignment, report


def balanced_validation(validation, size, seed):
    order = validation.assign(_random=stable_order(validation.soma_joinid, seed)).sort_values('_random')
    order['_round'] = order.groupby('collection_id', observed=True).cumcount()
    return order.sort_values(['_round', '_random']).iloc[:size].drop(columns=['_round', '_random'])


def distributions(cells, dimension):
    counts = cells.groupby(['split', 'collection_id', dimension], observed=True).size().rename('cells').reset_index()
    counts['study_share'] = counts.cells / counts.groupby(['split', 'collection_id']).cells.transform('sum')
    totals = counts.groupby('split').collection_id.nunique()
    result = counts.groupby(['split', dimension], observed=True).agg(
        cells=('cells', 'sum'), sum_study_share=('study_share', 'sum')).reset_index()
    result['cell_weighted_proportion'] = result.cells / result.groupby('split').cells.transform('sum')
    result['study_macro_proportion'] = result.sum_study_share / result['split'].map(totals)
    return result.drop(columns='sum_study_share')


def frozen_manifest(cohort):
    provenance = json.loads((cohort / 'provenance.json').read_text())
    manifest = cohort / 'eligible_cells.parquet'
    if provenance['census_version'] != CENSUS_VERSION or sha256(manifest) != provenance['manifest_sha256']:
        raise ValueError('The eligible-cell manifest differs from the frozen source.')
    return manifest, provenance


def validate_split_settings(settings):
    if not 0 < settings['validation_collection_fraction'] < 1 or settings['validation_cells'] < 1:
        raise ValueError('Choose a validation fraction between 0 and 1 and a positive validation cell target.')


def generate_subsets(cohort, output, settings, identity_crosswalk=None):
    manifest, provenance = frozen_manifest(cohort)
    if provenance.get('filter_mode') == FILTER_MODE:
        raise ValueError('Pass the parent with pilot_10x and all_assays to generate the shared split.')
    validate_split_settings(settings)
    cells = add_assay_flags(pd.read_parquet(manifest, columns=COHORT_COLUMNS))
    assignment, overlap = collection_splits(cells, settings, read_identities(identity_crosswalk))
    cells['split'] = cells.collection_id.map(assignment)
    validation = balanced_validation(cells[cells.split.eq('validation')], settings['validation_cells'], settings['seed'])
    write_subsets(cells, validation, output, settings, provenance, overlap, identity_crosswalk)


def write_subsets(cells, validation, output, settings, provenance, overlap, identity_crosswalk,
                  reserved_exclusions=None):
    cells['study_id'] = cells.collection_id
    train = cells[cells.split.eq('train')]
    test = cells[cells.split.eq('test')]
    nested_manifests(train, validation.assign(study_id=validation.collection_id),
                     'collection_id', CENSUS_VERSION, settings['seed'], output)
    if reserved_exclusions is not None:
        reserved_exclusions.to_csv(output / 'reserved_ici_exclusions.csv', index=False)
    test.sort_values('soma_joinid')[KEYS].to_csv(output / 'test.csv', index=False)
    cells[[*KEYS, 'collection_id', 'split', *ASSAY_COLUMNS]].to_parquet(output / 'split_manifest.parquet', index=False)
    if settings.get('size_matched_training_cells'):
        size = min(len(train), settings['size_matched_training_cells'])
        pd.read_csv(output / 'train_100pct.csv', nrows=size).to_csv(output / 'train_size_matched.csv', index=False)
    info = json.loads((output / 'manifest_info.json').read_text())
    unseen = []
    for split, frame in [('validation', validation), ('test', test)]:
        for field, vocab in info['context_vocabularies'].items():
            unknown = frame.loc[~frame[field].isin(vocab), field].value_counts(dropna=False)
            unseen.extend({'split': split, 'context': field, 'value': value, 'cells': count,
                           'encoded_index': 0} for value, count in unknown.items())
    pd.DataFrame(unseen, columns=['split', 'context', 'value', 'cells', 'encoded_index']).to_csv(
        output / 'unseen_contexts.csv', index=False)
    analysis = pd.concat([train, validation, test])
    for dimension in ('collection_id', 'cell_type', 'tissue', 'disease', 'assay'):
        if dimension == 'collection_id':
            analysis.assign(study=analysis.collection_id).pipe(distributions, 'study').to_csv(
                output / 'distribution_by_collection.csv', index=False)
        else:
            distributions(analysis, dimension).to_csv(output / f'distribution_by_{dimension}.csv', index=False)
    write_json(output / 'patient_overlap_checks.json', overlap)
    info.update(eligible_manifest_sha256=provenance['manifest_sha256'],
                filter_mode=provenance.get('filter_mode', 'reviewed'),
                assay_scope=provenance.get('assay_scope', 'pilot_10x'),
                split_settings=settings, unknown_context_index=0, masked_context_index=1,
                identity_crosswalk_sha256=sha256(identity_crosswalk) if identity_crosswalk else None)
    if identity_crosswalk:
        copyfile(identity_crosswalk, output / 'identity_crosswalk.tsv')
    write_json(output / 'manifest_info.json', info)
    write_json(output / 'provenance.json', {**provenance, 'split_configuration': settings,
               'split_cell_counts_before_sampling': cells.split.value_counts().to_dict(),
               'validation_sample_cells': len(validation), 'overlap': overlap,
               'sampling_configuration': 'Nested seeded training prefixes; round-robin validation by collection.',
               'random_seeds': {'split_and_sampling': settings['seed']}})


def generate_shared_subsets(source, output, settings, identity_crosswalk, code_version):
    """Assign collections once using both sources and draw validation from the pilot."""
    if output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    validate_split_settings(settings)
    all_path, all_info = frozen_manifest(source / 'all_assays')
    pilot_path, pilot_info = frozen_manifest(source / 'pilot_10x')
    if (all_info.get('filter_mode') != FILTER_MODE or pilot_info.get('filter_mode') != FILTER_MODE
            or all_info.get('assay_scope') != 'all_assays' or pilot_info.get('assay_scope') != 'pilot_10x'
            or any(all_info.get(key) != pilot_info.get(key)
                   for key in ('whitelist_sha256', 'source_assay_counts_sha256', 'sample_metadata_sha256'))):
        raise ValueError('Use both assay scopes from the same malignant screen build.')

    all_cells = add_assay_flags(pd.read_parquet(all_path, columns=COHORT_COLUMNS))
    pilot_keys = pd.read_parquet(pilot_path, columns=[*KEYS, 'collection_id'])
    key_fields = [*KEYS, 'collection_id']
    if (len(all_cells) != all_info['cells'] or len(pilot_keys) != pilot_info['cells']
            or not all_cells.loc[all_cells.is_pilot_10x_assay, key_fields].reset_index(drop=True).equals(pilot_keys)):
        raise ValueError('The pilot source is not the exact five-assay projection of the all-assay source.')
    del pilot_keys
    reserved_ids = (set(settings['reserved_ici_dataset_ids'])
                    | set(all_info['known_reserved_ici_dataset_ids'])
                    | set(pilot_info['known_reserved_ici_dataset_ids']))
    is_reserved = all_cells.dataset_id.isin(reserved_ids) | all_cells.collection_id.isin(
        settings['reserved_ici_collection_ids'])
    removed = all_cells.loc[is_reserved, ['dataset_id', 'collection_id', 'is_pilot_10x_assay']].copy()
    all_cells = all_cells.loc[~is_reserved].copy()

    pilot_groups = set(all_cells.loc[all_cells.is_pilot_10x_assay, 'collection_id'])
    if not set(settings['test_collection_ids']) <= pilot_groups:
        raise ValueError('Every reserved test collection must be present in the pilot.')
    crosswalk = read_identities(identity_crosswalk)
    assignment, overlap = collection_splits(all_cells, settings, crosswalk, pilot_groups)
    all_cells['split'] = all_cells.collection_id.map(assignment)
    pilot = all_cells.loc[all_cells.is_pilot_10x_assay].copy()
    validation = balanced_validation(pilot[pilot.split.eq('validation')],
                                     settings['validation_cells'], settings['seed'])
    if len(validation) != settings['validation_cells']:
        raise ValueError('The pilot validation collections cannot supply the requested common cells.')

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.shared_split_', dir=output.parent) as temporary:
        staged = Path(temporary) / 'subsets'
        staged.mkdir()
        assignment_path = staged / 'collection_assignment.csv'
        pd.Series(assignment, name='split').rename_axis('collection_id').to_csv(assignment_path)
        validation_path = staged / 'validation.csv'
        validation.sort_values('soma_joinid')[KEYS].to_csv(validation_path, index=False)
        shared = {
            'version': SHARED_VERSION, 'validation_assay_scope': 'pilot_10x',
            'collection_assignment_sha256': sha256(assignment_path),
            'validation_manifest_sha256': sha256(validation_path),
        }
        summary = {}
        for frame, provenance, excluded in (
                (pilot, pilot_info, removed[removed.is_pilot_10x_assay]),
                (all_cells, all_info, removed)):
            scope = provenance['assay_scope']
            directory = staged / scope
            ledger = excluded.groupby(['dataset_id', 'collection_id']).size().rename('cells').reset_index()
            _, coverage = identity_collections(frame, crosswalk)
            scope_overlap = {
                **overlap, 'identity_coverage': coverage,
                'collections_by_split': {split: sorted(set(frame.loc[frame.split.eq(split), 'collection_id']))
                                         for split in ('train', 'validation', 'test')},
                'known_reserved_ici_cells_excluded_before_split': len(excluded),
            }
            write_subsets(frame, validation, directory, settings, provenance, scope_overlap,
                          identity_crosswalk, ledger)
            copyfile(assignment_path, directory / assignment_path.name)
            if sha256(directory / 'validation.csv') != shared['validation_manifest_sha256']:
                raise AssertionError('The two assay scopes must use the same validation cells.')
            info_path = directory / 'manifest_info.json'
            info = json.loads(info_path.read_text())
            files = [directory / 'split_manifest.parquet', directory / 'test.csv',
                     directory / 'reserved_ici_exclusions.csv',
                     *(manifest_path(directory, fraction) for fraction in FRACTIONS)]
            hashes = {path.name: sha256(path) for path in files}
            write_json(info_path, {**info, 'shared_split': shared, 'split_file_sha256': hashes})
            provenance_path = directory / 'provenance.json'
            split_provenance = json.loads(provenance_path.read_text())
            write_json(provenance_path, {**split_provenance, 'shared_split': shared,
                                         'split_code_version': code_version, 'split_file_sha256': hashes})
            summary[scope] = {
                'source_cells': provenance['cells'], 'known_ici_cells_withheld': len(excluded),
                'eligible_manifest_sha256': provenance['manifest_sha256'],
                'split_counts': split_provenance['split_cell_counts_before_sampling'],
                'train_1pct_cells': (int(frame.split.eq('train').sum()) + 99) // 100,
            }
        report = {'census_release': CENSUS_VERSION, 'default_assay_scope': 'pilot_10x',
                  'validation_cells': len(validation), 'shared_split': shared,
                  'split_settings': settings, 'scopes': summary, 'overlap': overlap,
                  'split_code_version': code_version}
        write_json(staged / 'provenance.json', report)
        staged.rename(output)
    return report


def verify_training_inputs(directory, bundle, fraction):
    """Reject stale, overlapping or mismatched manifests before starting training."""
    fraction_file = manifest_path(directory, fraction)
    info = json.loads((directory / 'manifest_info.json').read_text())
    shared = info.get('shared_split', {})
    if (info.get('filter_mode') != FILTER_MODE or info.get('census_release') != CENSUS_VERSION
            or info.get('assay_scope') not in {'pilot_10x', 'all_assays'}
            or shared.get('version') != SHARED_VERSION or shared.get('validation_assay_scope') != 'pilot_10x'):
        raise ValueError('Cancer v2 training requires the regenerated shared split.')

    expected_hashes = {
        'collection_assignment.csv': shared['collection_assignment_sha256'],
        'validation.csv': shared['validation_manifest_sha256'],
        **{name: info['split_file_sha256'][name] for name in (
            'split_manifest.parquet', 'test.csv', 'reserved_ici_exclusions.csv', fraction_file.name)},
    }
    for name, expected in expected_hashes.items():
        if sha256(directory / name) != expected:
            raise ValueError(f'Shared split checksum mismatch: {name}')

    assignment = pd.read_csv(directory / 'collection_assignment.csv', keep_default_na=False)
    if assignment.collection_id.duplicated().any():
        raise ValueError('The shared assignment repeats a collection.')
    cells = pd.read_parquet(directory / 'split_manifest.parquet', columns=[*SPLIT_COLUMNS, 'is_pilot_10x_assay'])
    if info['assay_scope'] == 'pilot_10x' and not cells.is_pilot_10x_assay.all():
        raise ValueError('A cell in the 10x pilot uses an assay outside the original five.')
    expected_split = cells.collection_id.map(assignment.set_index('collection_id').split)
    if (cells.soma_joinid.duplicated().any() or set(cells.split) != {'train', 'validation', 'test'}
            or not cells.split.eq(expected_split).all()
            or cells[['dataset_id', 'split']].drop_duplicates().dataset_id.duplicated().any()):
        raise ValueError('The frozen split has overlapping cells, datasets or collections.')

    reserved_ids = pd.read_csv(directory / 'reserved_ici_exclusions.csv', usecols=['dataset_id']).dataset_id
    if cells.dataset_id.isin(reserved_ids).any():
        raise ValueError('A known reserved ICI dataset appears in the frozen split.')

    selected = read_manifests(directory, fraction)
    test = pd.read_csv(directory / 'test.csv', usecols=KEYS).assign(split='test')
    requested = pd.concat([selected, test], ignore_index=True)
    if requested.soma_joinid.duplicated().any() or set(requested.split) != {'train', 'validation', 'test'}:
        raise ValueError('Expected nonempty disjoint train, validation and test cell manifests.')
    lookup = cells.set_index('soma_joinid')[['dataset_id', 'split', 'is_pilot_10x_assay']].reindex(
        requested.soma_joinid).reset_index(drop=True)
    if (not requested[['dataset_id', 'split']].eq(lookup[['dataset_id', 'split']]).all().all()
            or not lookup.loc[requested.split.eq('validation'), 'is_pilot_10x_assay'].all()):
        raise ValueError('Requested cells differ from their frozen dataset, split or validation assay scope.')

    if bundle is not None:
        provenance = json.loads((bundle / 'provenance.json').read_text())
        if (any(provenance.get(key) != info[key] for key in (
                'census_release', 'filter_mode', 'assay_scope', 'eligible_manifest_sha256', 'shared_split'))
                or provenance.get('train_fraction') != fraction):
            raise ValueError('Prepared expression comes from a different cohort, split or fraction.')
        prepared = pd.read_csv(bundle / 'cells.csv', usecols=[*KEYS, 'split'])
        order = ['soma_joinid', 'dataset_id', 'split']
        if not prepared[order].sort_values('soma_joinid').reset_index(drop=True).equals(
                selected[order].sort_values('soma_joinid').reset_index(drop=True)):
            raise ValueError('Prepared expression rows differ from the shared train and validation manifests.')

    return {'assay_scope': info['assay_scope'], 'train_fraction': fraction,
            'train_cells': int(selected.split.eq('train').sum()),
            'validation_cells': int(selected.split.eq('validation').sum()), 'test_cells': len(test),
            'cell_overlap': 0, 'dataset_overlap': 0, 'collection_overlap': 0,
            'known_reserved_ici_overlap': 0}


def aggregate_metrics(predictions, split_manifest, output, metrics):
    """Summarize externally computed per-cell metrics with equal-study weights as well."""
    cells = pd.read_parquet(split_manifest, columns=['soma_joinid', 'split', 'collection_id'])
    scores = pd.read_csv(predictions)
    if not set(metrics) <= set(scores) or scores.soma_joinid.duplicated().any():
        raise ValueError('Expected one metric row per cell and all requested score columns.')
    scores = scores[['soma_joinid', *metrics]].merge(cells, on='soma_joinid', how='left', validate='one_to_one')
    if scores['split'].isna().any() or not np.isfinite(scores[metrics].to_numpy()).all():
        raise ValueError('Scores contain cells outside the split manifest or nonfinite values.')
    pooled = scores.groupby('split')[metrics].mean().assign(weighting='cell_weighted')
    macro = scores.groupby(['split', 'collection_id'])[metrics].mean().groupby('split').mean().assign(
        weighting='study_macro')
    pd.concat([pooled, macro]).reset_index().to_csv(output, index=False)
