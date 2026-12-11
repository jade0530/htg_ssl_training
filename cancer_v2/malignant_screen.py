"""Write the exact malignant MONDO cohort and its five-assay subset."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .assays import ASSAYS, ASSAY_POLICY, BASIC_FILTER, add_assay_flags
from .cohort import CENSUS_VERSION, census_tables, confirmed_exclusions, enrich_samples, read_samples
from .ontology import load_matcher, sha256, write_json

FILTER_MODE = 'malignant_mondo_screen'
SCOPES = ('all_assays', 'pilot_10x')
AUDIT_KEYS = ['dataset_id', 'disease_ontology_term_id', 'assay']
SAMPLE_KEYS = ['dataset_id', 'collection_id', 'donor_id', 'sample_id', 'tissue']


def grouped_counts(batch, columns):
    if not len(batch):
        return Counter()
    grouped = batch.group_by(columns).aggregate([([], 'count_all')])
    return Counter({tuple(row[column] for column in columns): row['count_all']
                    for row in grouped.to_pylist()})


def expected_counts(source, whitelist):
    meta = json.loads((source / 'provenance.json').read_text())
    if meta['census_version'] != CENSUS_VERSION or meta['whitelist_sha256'] != sha256(whitelist):
        raise ValueError('Use an all-assay audit for the same pinned Census and whitelist.')
    path = source / 'census_disease_assay_counts.tsv'
    data = pd.read_csv(path, sep='\t', keep_default_na=False)
    _, match = load_matcher(whitelist)
    annotations = {value: '||'.join(match(value)[1]) for value in data.disease_ontology_term_id.unique()}
    expected = data.disease_ontology_term_id.map(annotations)
    if not expected.eq(data.malignant_ontology_ids).all():
        raise ValueError('The audit exact-match assignments differ from the pinned whitelist.')
    matched = data.loc[expected.ne('')].copy()
    if matched.empty:
        raise ValueError('The audit has no exact malignant matches.')
    return matched


def coordinate_ranges(obs, expected):
    """Find compact slices for malignant-screen rows, with no expression reads."""
    annotations = sorted(expected.disease_ontology_term_id.unique())
    query = f'{BASIC_FILTER} and disease_ontology_term_id in {json.dumps(annotations)}'
    bounds, counts = {}, Counter()
    for batch in obs.read(column_names=['dataset_id', 'soma_joinid'], value_filter=query):
        grouped = batch.group_by('dataset_id').aggregate([
            ('soma_joinid', 'min'), ('soma_joinid', 'max'), ([], 'count_all')])
        for row in grouped.to_pylist():
            dataset, low, high = row['dataset_id'], row['soma_joinid_min'], row['soma_joinid_max']
            first, last = bounds.get(dataset, (low, high))
            bounds[dataset] = min(first, low), max(last, high)
            counts[dataset] += row['count_all']
    if counts != Counter(expected.groupby('dataset_id').cells.sum().to_dict()):
        raise ValueError('Screened dataset counts differ from the frozen assay audit.')
    return bounds


def lookup(values, keys, payload):
    offsets = pc.index_in(values, value_set=pa.array(keys, type=pa.string()))
    if offsets.null_count:
        raise ValueError('Census returned an identifier absent from the frozen metadata map.')
    return pc.take(pa.array(payload), offsets)


def decorate(batch, collection_id, annotations, assay_flags, known_reserved, samples):
    if samples is not None:
        batch = pa.Table.from_pandas(enrich_samples(batch.to_pandas(), samples), preserve_index=False)
    for name in batch.column_names:
        if name != 'soma_joinid':
            column = batch[name].cast(pa.string())
            batch = batch.set_column(batch.schema.get_field_index(name), name, pc.fill_null(column, ''))
    for name in ('sample_id', 'donor_id'):
        if name not in batch.column_names:
            batch = batch.append_column(name, pa.repeat(pa.scalar(''), len(batch)))
    assay, ontology = batch['assay'], batch['disease_ontology_term_id']
    return (batch
            .append_column('collection_id', pa.repeat(pa.scalar(collection_id), len(batch)))
            .append_column('matched_cancer_ontology_ids', lookup(ontology, list(annotations),
                           list(annotations.values())))
            .append_column('is_10x', lookup(assay, list(assay_flags),
                           [flags[0] for flags in assay_flags.values()]))
            .append_column('is_pilot_10x_assay', lookup(assay, list(assay_flags),
                           [flags[1] for flags in assay_flags.values()]))
            .append_column('known_reserved_ici', pa.repeat(pa.scalar(known_reserved), len(batch))))


def inventories(directory, catalog, cells, samples, reserved):
    ids = set(cells)
    catalog_cols = ['dataset_id', 'dataset_title', 'collection_id', 'collection_name',
                    'collection_doi', 'citation', 'dataset_version_id']
    sources = catalog[catalog.dataset_id.isin(ids)][catalog_cols].copy()
    sources['included_cells'] = sources.dataset_id.map(cells)
    sources['known_reserved_ici'] = sources.dataset_id.isin(reserved)
    evidence = pd.DataFrame([(*parts, count) for parts, count in sorted(samples.items())],
                            columns=[*SAMPLE_KEYS, 'included_cells'])
    evidence['identifier_granularity'] = 'dataset_and_tissue'
    evidence.loc[evidence.donor_id.ne(''), 'identifier_granularity'] = 'dataset_donor_tissue'
    evidence.loc[evidence.sample_id.ne(''), 'identifier_granularity'] = 'sample_id'
    for key in ('donor_id', 'sample_id'):
        counts = evidence[evidence[key].ne('')].groupby('dataset_id')[key].nunique()
        sources[f'distinct_reported_{key}s'] = sources.dataset_id.map(counts).fillna(0).astype(int)
    sources.sort_values('dataset_id').to_csv(directory / 'included_datasets.csv', index=False)
    evidence.to_csv(directory / 'included_samples.tsv', sep='\t', index=False)
    if int(evidence.included_cells.sum()) != sum(cells.values()):
        raise AssertionError('Sample inventory counts differ from the included cell count.')
    return {
        'cells_with_sample_id': int(evidence.loc[evidence.sample_id.ne(''), 'included_cells'].sum()),
        'cells_with_donor_id': int(evidence.loc[evidence.donor_id.ne(''), 'included_cells'].sum()),
        'sample_inventory_rows': len(evidence),
        'collections': int(sources.collection_id.nunique()),
    }


def build_malignant_screen(census, whitelist, audit, output, settings, code_version, sample_metadata=None):
    """Build both exact-match manifests from one metadata projection."""
    if output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    expected = expected_counts(audit, whitelist)
    obs, catalog = census_tables(census)
    catalog = catalog.set_index('dataset_id', drop=False)
    if not set(expected.dataset_id) <= set(catalog.index):
        raise ValueError('An audited dataset is absent from the pinned Census catalog.')
    samples = read_samples(sample_metadata)
    flags = add_assay_flags(expected[['assay']].drop_duplicates().copy()).set_index('assay')
    assay_flags = {key: (bool(row.is_10x), bool(row.is_pilot_10x_assay))
                  for key, row in flags.iterrows()}
    reserved = (set(settings['reserved_ici_dataset_ids']) | set(confirmed_exclusions(catalog))
                | set(catalog.loc[catalog.collection_id.isin(settings['reserved_ici_collection_ids']), 'dataset_id']))
    bounds = coordinate_ranges(obs, expected)
    fields = ['soma_joinid', *AUDIT_KEYS, 'disease', 'donor_id', 'sample_id', 'tissue', 'cell_type',
              'assay_ontology_term_id']
    fields = [field for field in fields if field in obs.schema.names]
    output.parent.mkdir(parents=True, exist_ok=True)
    cell_counts = {scope: Counter() for scope in SCOPES}
    sample_counts = {scope: Counter() for scope in SCOPES}
    actual = Counter()
    reports = {}
    with TemporaryDirectory(prefix='.malignant_screen_', dir=output.parent) as temporary:
        staged = Path(temporary) / 'cohorts'
        for scope in SCOPES:
            (staged / scope).mkdir(parents=True)
        with ExitStack() as stack:
            writers = {}
            for dataset, rows in expected.groupby('dataset_id', sort=True):
                annotations = rows.drop_duplicates('disease_ontology_term_id').set_index(
                    'disease_ontology_term_id').malignant_ontology_ids.to_dict()
                query = (f'{BASIC_FILTER} and dataset_id == {json.dumps(dataset)}'
                         f' and disease_ontology_term_id in {json.dumps(list(annotations))}')
                low, high = bounds[dataset]
                for start in range(low, high + 1, 500_000):
                    coords = (slice(start, min(high, start + 499_999)),)
                    for raw in obs.read(coords=coords, column_names=fields, value_filter=query):
                        if not len(raw):
                            continue
                        batch = decorate(raw, catalog.loc[dataset, 'collection_id'], annotations, assay_flags,
                                         dataset in reserved, samples)
                        actual.update(grouped_counts(batch, AUDIT_KEYS))
                        for scope, view in zip(SCOPES, (batch, batch.filter(batch['is_pilot_10x_assay']))):
                            if scope not in writers:
                                path = staged / scope / 'eligible_cells.parquet'
                                writers[scope] = stack.enter_context(pq.ParquetWriter(path, view.schema,
                                                                                     compression='zstd'))
                            writers[scope].write_table(view)
                            if len(view):
                                cell_counts[scope][dataset] += len(view)
                                sample_counts[scope].update(grouped_counts(view, SAMPLE_KEYS))
                print(f'{dataset}: {cell_counts["all_assays"][dataset]:,} all assays; '
                      f'{cell_counts["pilot_10x"][dataset]:,} pilot.', flush=True)

        expected_keys = Counter(expected.groupby(AUDIT_KEYS).cells.sum().to_dict())
        if actual != expected_keys:
            raise ValueError('Live Census counts differ from the audit by dataset, disease annotation or assay.')
        expected_pilot = int(expected.loc[expected.assay.isin(ASSAYS), 'cells'].sum())
        if sum(cell_counts['pilot_10x'].values()) != expected_pilot:
            raise AssertionError('The pilot is not the exact five-assay projection of the all-assay cohort.')

        info = json.loads((whitelist.parent / 'ontology_provenance.json').read_text())
        for scope in SCOPES:
            directory = staged / scope
            inventory = inventories(directory, catalog.reset_index(drop=True), cell_counts[scope],
                                    sample_counts[scope], reserved)
            path = directory / 'eligible_cells.parquet'
            report = {
                **info, **inventory, 'census_version': CENSUS_VERSION, 'filter_mode': FILTER_MODE,
                'assay_scope': scope, 'assays': ASSAYS if scope == 'pilot_10x' else None,
                'assay_policy': ASSAY_POLICY,
                'eligibility_criteria': 'Primary human RNA observations with positive raw library size and at least one exact malignant MONDO whitelist ID in the original disease annotation.',
                'normal_only_policy': 'Normal-only PATO:0000461 annotations have no malignant match.',
                'cells': sum(cell_counts[scope].values()), 'datasets': len(cell_counts[scope]),
                'manifest_sha256': sha256(path), 'code_version': code_version,
                'source_assay_counts_sha256': sha256(audit / 'census_disease_assay_counts.tsv'),
                'sample_metadata_sha256': sha256(sample_metadata) if sample_metadata else None,
                'sample_id_in_census': 'sample_id' in obs.schema.names,
                'sample_inventory_definition': 'Rows group by dataset, collection, reported donor, specimen ID when supplied, and tissue. Donor/tissue strata are not unique biological specimens.',
                'known_reserved_ici_dataset_ids': sorted(reserved & set(cell_counts[scope])),
                'known_reserved_ici_cells': sum(cell_counts[scope][key] for key in reserved),
                'training_split_policy': 'Use the collection-level subset generator to keep known reserved ICI cohorts out of training, validation and test.',
            }
            reports[scope] = report
            write_json(directory / 'provenance.json', report)
        staged.rename(output)
    return {scope: {key: report[key] for key in ('cells', 'datasets', 'collections', 'known_reserved_ici_cells')}
            for scope, report in reports.items()}
