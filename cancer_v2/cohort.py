"""Metadata-only discovery and source-evidenced cell eligibility."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import chain
import csv
import json
import re
from shutil import copyfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from prepare import OBS, GONDAL_DOIS, GONDAL_TITLE, batches, groups
from .assays import ASSAYS, ASSAY_POLICY, ASSAY_SCOPES, BASIC_FILTER, add_assay_flags
from .ontology import load_matcher, original_pairs, sha256, write_json

CENSUS_VERSION = '2025-11-08'
FILTER = f'{BASIC_FILTER} and assay in {json.dumps(ASSAYS)}'
ANNOTATION = ['disease', 'disease_ontology_term_id']
REVIEW_SELECTORS = ['dataset_id', 'sample_id', 'donor_id', 'tissue', 'disease_ontology_term_id']
RULE_FIELDS = [*REVIEW_SELECTORS, 'decision', 'reason', 'evidence']


def clean(series):
    return series.astype('string').fillna('')


def census_tables(census):
    obs = census['census_data']['homo_sapiens'].obs
    manifest = census['census_info']['datasets'].read().concat().to_pandas()
    return obs, manifest


def confirmed_exclusions(manifest):
    fields = ['collection_name', 'dataset_title', 'collection_doi', 'citation']
    text = manifest[fields].fillna('').agg(' '.join, axis=1).str.casefold()
    evidence = text.str.contains(GONDAL_TITLE, regex=False)
    for doi in GONDAL_DOIS:
        evidence |= text.str.contains(doi, regex=False)
    return {row.dataset_id: f'Gondal et al. | {row.collection_doi}'
            for row in manifest.loc[evidence].itertuples(index=False)}


def annotation_fields(disease, original, match):
    parsed, matched, unmatched, issues, category = match(original)
    return dict(disease=disease, disease_ontology_term_id=original,
                parsed_ontology_ids='||'.join(parsed), matched_cancer_ontology_ids='||'.join(matched),
                unmatched_ontology_ids='||'.join(unmatched), annotation_issues='||'.join(issues),
                original_label_id_pairs=original_pairs(disease, original), annotation_category=category)


def assay_filter(scope):
    if scope not in ASSAY_SCOPES:
        raise ValueError(f'Unknown assay scope: {scope}')
    return FILTER if scope == 'pilot_10x' else BASIC_FILTER


def discover(census, whitelist, directory, audit_config, v0_report=None, assay_scope='pilot_10x'):
    """Aggregate every screened human annotation once, without reading expression."""
    obs, manifest = census_tables(census)
    terms, match = load_matcher(whitelist)
    counts, coordinate_bounds = Counter(), {}
    columns = ['dataset_id', *ANNOTATION]
    fields = ['soma_joinid', *columns]
    if assay_scope == 'all_10x':
        fields.append('assay')
    for batch in batches(obs, fields, assay_filter(assay_scope)):
        if assay_scope == 'all_10x':
            batch = add_assay_flags(batch).loc[lambda frame: frame.is_10x].copy()
        for key in columns:
            batch[key] = clean(batch[key])
        counts.update(batch.groupby(columns, observed=True).size().to_dict())
        for dataset, (start, end) in batch.groupby('dataset_id', observed=True).soma_joinid.agg(['min', 'max']).iterrows():
            low, high = coordinate_bounds.get(dataset, (start, end))
            coordinate_bounds[dataset] = min(low, start), max(high, end)
    directory.mkdir(parents=True, exist_ok=False)
    catalog = manifest.set_index('dataset_id')
    cache = {}
    rows = []
    v0_ids = set(json.loads(v0_report.read_text())['final_dataset_ids']) if v0_report else set()
    if v0_report:
        copyfile(v0_report, directory / 'v0_selection_report.json')
    for (dataset_id, disease, annotation), count in sorted(counts.items()):
        key = disease, annotation
        if key not in cache:
            cache[key] = annotation_fields(disease, annotation, match)
        meta = catalog.loc[dataset_id]
        rows.append({'dataset_id': dataset_id, 'collection_id': meta.collection_id,
                     'dataset_title': meta.dataset_title, 'collection_name': meta.collection_name,
                     'collection_doi': meta.collection_doi, 'cells_screened': count,
                     'in_v0': dataset_id in v0_ids, **cache[key]})
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / 'dataset_ontology_mapping.tsv', sep='\t', index=False)
    pd.DataFrame([(key, *bounds) for key, bounds in sorted(coordinate_bounds.items())],
                 columns=['dataset_id', 'min', 'max']).to_csv(directory / 'coordinate_ranges.tsv', sep='\t', index=False)
    pd.DataFrame(list(cache.values())).to_csv(directory / 'annotation_ontology_cache.tsv', sep='\t', index=False)
    candidates = frame.matched_cancer_ontology_ids.ne('')
    neoplastic_codes = {key for key, row in terms.items() if row['cancer_category'] in
                        {'precursor_or_in_situ', 'ambiguous_neoplasm', 'uncertain_behavior', 'benign',
                         'conflicting_behavior', 'malignant'}}
    neoplastic = frame.parsed_ontology_ids.map(lambda value: bool(set(value.split('||')) & neoplastic_codes))
    novel = frame[neoplastic & ~frame.in_v0]
    novel.to_csv(directory / 'new_neoplastic_candidates.tsv', sep='\t', index=False)
    audit_ids = set(audit_config['audit_focus_dataset_ids']) | set(audit_config.get('audit_new_neoplastic_dataset_ids', []))
    identified = frame.dataset_id.isin(audit_ids)
    focus = frame[identified | frame.collection_name.str.contains(
        r'COVID.*(?:brain|choroid)|Gut Diseases|Human Lung Cell Atlas|leptomeningeal|Intestinal Metaplasia',
        case=False, na=False)]
    focus.to_csv(directory / 'audit_focus_annotations.tsv', sep='\t', index=False)
    excluded = confirmed_exclusions(manifest)
    write_json(directory / 'discovery_provenance.json', {
        'census_version': CENSUS_VERSION, 'whitelist_sha256': sha256(whitelist),
        'v0_report_sha256': sha256(v0_report) if v0_report else None,
        'assay_scope': assay_scope, 'assays': ASSAYS if assay_scope == 'pilot_10x' else None,
        'filter': assay_filter(assay_scope), 'screened_cells': int(frame.cells_screened.sum()),
        'screened_datasets': frame.dataset_id.nunique(), 'exact_match_datasets': frame.loc[candidates, 'dataset_id'].nunique(),
        'exact_match_cells': int(frame.loc[candidates, 'cells_screened'].sum()),
        'gondal_confirmed_exclusions': excluded,
        'new_neoplastic_candidate_datasets': sorted(novel.dataset_id.unique()),
        'source_fields': obs.schema.names,
        'matched_ontology_terms': len(set(chain.from_iterable(frame.loc[candidates, 'matched_cancer_ontology_ids'].str.split(r'\|\|')))),
    })
    return frame


def read_rules(path):
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if reader.fieldnames != RULE_FIELDS:
            raise ValueError(f'Expected override columns {RULE_FIELDS}.')
        rules = defaultdict(list)
        for number, values in enumerate(reader, start=2):
            rule = {key: (value or '').strip() for key, value in values.items()}
            if not all(rule[key] for key in ('dataset_id', 'decision', 'reason', 'evidence')):
                raise ValueError(f'Override row {number} requires a dataset ID, decision, reason and evidence.')
            if rule['decision'] not in {'exclude', 'include_cancer', 'include_matched_normal', 'include_relevant_control'}:
                raise ValueError(f'Unknown override decision at row {number}.')
            rules[rule['dataset_id']].append(rule)
    return dict(rules)


def sample_scoped(rule):
    return bool(rule['sample_id'] or (rule['donor_id'] and rule['tissue'] and rule['disease_ontology_term_id']))


def decide(row, category, rules, hard_excluded, strict_datasets):
    dataset = row['dataset_id']
    if dataset in hard_excluded:
        return False, 'excluded_cohort', hard_excluded[dataset], ''
    applicable = [rule for rule in rules if all(not rule[key] or rule[key] == row.get(key, '')
                                               for key in REVIEW_SELECTORS)]
    for rule in applicable:
        if rule['decision'] == 'exclude':
            return False, 'reviewed_exclusion', rule['reason'], rule['evidence']
    for rule in applicable:
        scoped = sample_scoped(rule)
        if rule['decision'] == 'include_matched_normal' and scoped and category == 'normal_or_healthy':
            return True, 'verified_matched_normal', rule['reason'], rule['evidence']
        if rule['decision'] == 'include_relevant_control' and scoped and category == 'no_cancer_match':
            return True, 'verified_relevant_control', rule['reason'], rule['evidence']
        if rule['decision'] == 'include_cancer' and (
                (category == 'cancer_only_match' and (scoped or dataset not in strict_datasets))
                or (category == 'composite_match' and scoped)):
            return True, 'verified_cancer_sample', rule['reason'], rule['evidence']
    if category in {'cancer_only_match', 'composite_match', 'missing_obsolete_or_unresolved'}:
        return False, 'review_required', 'sample provenance or disease annotation unresolved', ''
    return False, 'ineligible', 'no eligible cancer match or verified matched control', ''


def reviewed_batch(frame, fields, catalog, rules, hard_excluded, strict_datasets, match):
    for column in fields:
        if column not in {'soma_joinid', 'raw_sum', 'nnz', 'is_primary_data'}:
            frame[column] = clean(frame[column])
    for field in ('donor_id', 'sample_id'):
        if field not in frame:
            frame[field] = ''
    if 'assay' in frame:
        add_assay_flags(frame)
    frame['collection_id'] = frame.dataset_id.map(catalog.collection_id)
    original = frame[ANNOTATION].drop_duplicates()
    detail = pd.DataFrame([annotation_fields(*pair, match) for pair in original.itertuples(index=False, name=None)])
    frame = frame.merge(detail, on=ANNOTATION, validate='many_to_one', sort=False)
    decisions = ['dataset_id', 'sample_id', 'donor_id', 'tissue', 'disease_ontology_term_id', 'annotation_category']
    unique = frame[decisions].drop_duplicates()
    selected = []
    for row in unique.to_dict('records'):
        selected.append(decide(row, row['annotation_category'], rules.get(row['dataset_id'], []),
                               hard_excluded, strict_datasets))
    columns = ['included', 'eligibility_category', 'inclusion_reason', 'evidence']
    unique[columns] = pd.DataFrame(selected, index=unique.index)
    return frame.merge(unique, on=decisions, validate='many_to_one', sort=False)


def read_samples(path):
    if path is None:
        return None
    fields = ['soma_joinid', 'dataset_id', 'sample_id', 'evidence']
    frame = pd.read_csv(path, usecols=fields, keep_default_na=False, dtype={'soma_joinid': 'int64', **dict.fromkeys(fields[1:], str)})
    if frame.soma_joinid.duplicated().any() or frame[fields[1:]].eq('').any().any():
        raise ValueError('Sample metadata requires a unique Census coordinate, dataset, sample ID and evidence.')
    return frame.set_index('soma_joinid')


def enrich_samples(frame, samples):
    aligned = samples.reindex(frame.soma_joinid)
    matched = aligned.sample_id.notna().to_numpy()
    if not (frame.loc[matched, 'dataset_id'].to_numpy() == aligned.dataset_id.to_numpy()[matched]).all():
        raise ValueError('Sample metadata dataset does not match the Census coordinate.')
    original = clean(frame['sample_id']).reset_index(drop=True) if 'sample_id' in frame else pd.Series('', index=range(len(frame)))
    supplied = aligned.sample_id.fillna('').reset_index(drop=True)
    if (original.ne('') & supplied.ne('') & original.ne(supplied)).any():
        raise ValueError('Supplied sample metadata disagrees with Census sample IDs.')
    frame['sample_id'] = supplied.where(supplied.ne(''), original).to_numpy()
    frame['sample_id_evidence'] = aligned.evidence.fillna('').to_numpy()
    return frame


def cohort_batches(obs, fields, ids, ranges_path, base_filter):
    if ranges_path is None:
        for dataset_batch in groups(ids, size=25):
            query = f'{base_filter} and dataset_id in {json.dumps(dataset_batch)}'
            print(f'Reading metadata for {len(dataset_batch)} reviewed datasets.', flush=True)
            yield from batches(obs, fields, query)
        return
    ranges = pd.read_csv(ranges_path, sep='\t', usecols=['dataset_id', 'min', 'max']).set_index('dataset_id')
    for dataset in ids:
        if dataset not in ranges.index:
            # Inactive datasets are handled by the final completeness check.
            continue
        low, high = ranges.loc[dataset, ['min', 'max']]
        query = f'{base_filter} and dataset_id == {json.dumps(dataset)}'
        print(f'Reading Census metadata for {dataset}.', flush=True)
        for start in range(int(low), int(high) + 1, 500000):
            stop = min(start + 499999, int(high))
            for chunk in obs.read(coords=(slice(start, stop),), column_names=fields, value_filter=query):
                yield chunk.to_pandas()


def build_manifests(census, whitelist, discovery, overrides, directory, settings, code_version,
                    sample_metadata=None, coordinate_ranges=None):
    """Materialize screened metadata for candidate, v0, and audit-review datasets."""
    obs, manifest = census_tables(census)
    catalog = manifest.set_index('dataset_id')
    terms, match = load_matcher(whitelist)
    prior = json.loads((discovery / 'discovery_provenance.json').read_text())
    if prior['census_version'] != CENSUS_VERSION or prior['whitelist_sha256'] != sha256(whitelist):
        raise ValueError('The discovery report and whitelist must use the same pinned inputs.')
    assay_scope = prior.get('assay_scope', 'pilot_10x')
    base_filter = assay_filter(assay_scope)
    if prior['filter'] != base_filter:
        raise ValueError('The assay scope differs from the frozen discovery filter.')
    rules = read_rules(overrides)
    samples = read_samples(sample_metadata)
    reserved = set(settings.get('reserved_ici_dataset_ids', []))
    reserved.update(manifest.loc[manifest.collection_id.isin(settings.get('reserved_ici_collection_ids', [])),
                                 'dataset_id'])
    hard_excluded = {**dict.fromkeys(reserved, 'reserved downstream ICI dataset or collection'),
                     **confirmed_exclusions(manifest), **settings['exclusions']}
    strict_datasets = set(settings['sample_review_required_dataset_ids'])
    audit_new = set(settings.get('audit_new_neoplastic_dataset_ids', []))
    screen = pd.read_csv(discovery / 'dataset_ontology_mapping.tsv', sep='\t', keep_default_na=False)
    ids = sorted(set(screen.loc[screen.matched_cancer_ontology_ids.ne('') | screen.in_v0, 'dataset_id'])
                 | set(prior['new_neoplastic_candidate_datasets'])
                 | set(settings['audit_focus_dataset_ids']) | audit_new | set(rules) | set(hard_excluded))
    if not set(ids) <= set(catalog.index):
        raise ValueError(f'One or more audit dataset IDs were not found: {set(ids) - set(catalog.index)}')
    fields = [column for column in [*OBS, 'sample_id', 'tissue_type', 'observation_joinid']
              if column in obs.schema.names]
    directory.mkdir(parents=True, exist_ok=False)
    copyfile(overrides, directory / 'manual_eligibility_overrides.tsv')
    if sample_metadata is not None:
        copyfile(sample_metadata, directory / 'sample_metadata.csv')
    if coordinate_ranges is not None:
        copyfile(coordinate_ranges, directory / 'coordinate_ranges.tsv')
    decision_counts, matched, unmatched = Counter(), {}, {}
    writers = {}
    summary_group = ['dataset_id', 'collection_id', *ANNOTATION, 'annotation_category',
                     'eligibility_category', 'inclusion_reason', 'included']
    with ExitStack() as stack:
        for raw in cohort_batches(obs, fields, ids, coordinate_ranges, base_filter):
            if assay_scope == 'all_10x':
                raw = add_assay_flags(raw).loc[lambda frame: frame.is_10x].copy()
            if raw.empty:
                continue
            if samples is not None:
                raw = enrich_samples(raw, samples)
            result = reviewed_batch(raw, fields, catalog, rules, hard_excluded, strict_datasets, match)
            decision_counts.update(result.groupby(summary_group, observed=True).size().to_dict())
            group_keys = [*ANNOTATION, 'dataset_id', 'collection_id', 'included']
            for key, rows in result.groupby(group_keys, observed=True, sort=False):
                disease, annotation, dataset, collection, included = key
                _, eligible_codes, other_codes, _, _ = match(annotation)
                donors = {(dataset, donor) for donor in rows.donor_id.unique()
                          if donor and donor.casefold() not in {'unknown', 'na', 'n/a'}}
                for roles, codes in ((matched, eligible_codes), (unmatched, other_codes)):
                    for code in codes:
                        stats = roles.setdefault((code, disease, annotation), [0, 0, set(), set(), set()])
                        stats[0] += len(rows)
                        stats[1] += len(rows) if included else 0
                        stats[2].add(dataset)
                        stats[3].add(collection)
                        stats[4].update(donors)
            arrow = pa.Table.from_pandas(result, preserve_index=False)
            for include, name in ((True, 'eligible_cells.parquet'), (False, 'excluded_cells_manifest.parquet')):
                if name not in writers:
                    writers[name] = stack.enter_context(pq.ParquetWriter(directory / name, arrow.schema,
                                                                       compression='zstd'))
                writers[name].write_table(arrow.filter(pa.array(result.included.eq(include).to_numpy())))
    decisions = pd.DataFrame([(*key, count) for key, count in decision_counts.items()],
                             columns=[*summary_group, 'cells'])
    expected = (screen.loc[screen.dataset_id.isin(ids)].groupby('dataset_id').cells_screened.sum().sort_index())
    actual = decisions.groupby('dataset_id').cells.sum().sort_index()
    if expected.to_dict() != actual.to_dict():
        raise ValueError('Cohort metadata counts disagree with the frozen discovery screen.')
    mapping = decisions.merge(
        screen.drop(columns=['annotation_category']), on=['dataset_id', 'collection_id', *ANNOTATION],
        how='left', validate='many_to_one'
    )
    mapping.to_csv(directory / 'dataset_ontology_mapping.tsv', sep='\t', index=False)
    mapping[mapping.disease_ontology_term_id.str.contains('||', regex=False)].to_csv(
        directory / 'composite_disease_annotations.tsv', sep='\t', index=False)
    review_ids = {key for key, term in terms.items() if term['inclusion_status'] == 'review'}
    ambiguous_terms = mapping.parsed_ontology_ids.map(lambda value: bool(set(value.split('||')) & review_ids))
    mapping[~mapping.included & (mapping.eligibility_category.eq('review_required') | ambiguous_terms)].to_csv(
        directory / 'ambiguous_annotations.tsv', sep='\t', index=False)
    mapping[mapping.dataset_id.isin(audit_new)].to_csv(directory / 'audit_eight_dispositions.tsv',
                                                       sep='\t', index=False)
    for stats, name in ((matched, 'matched_ontologies.tsv'), (unmatched, 'unmatched_ontologies.tsv')):
        headers = ['ontology_id', 'ontology_label', *ANNOTATION, 'cells_before_provenance',
                   'cells_retained', 'datasets', 'collections', 'identifiable_dataset_scoped_donors']
        with (directory / name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(headers)
            for (code, disease, annotation), (total, kept, datasets, collections, donors) in sorted(stats.items()):
                writer.writerow([code, terms.get(code, {}).get('ontology_label', ''), disease, annotation,
                                 total, kept, len(datasets), len(collections), len(donors)])
    study = mapping.groupby(['collection_id', 'dataset_id', 'collection_name', 'dataset_title', 'included'],
                            observed=True, dropna=False).cells.sum().unstack(fill_value=0)
    study = study.rename(columns={False: 'excluded_cells', True: 'eligible_cells'})
    for col in ['eligible_cells', 'excluded_cells']:
        if col not in study:
            study[col] = 0
    study.reset_index().to_csv(directory / 'dataset_eligibility.csv', index=False)
    study[study.eligible_cells > 0].reset_index().to_csv(directory / 'selected_studies.csv', index=False)
    v0 = mapping.loc[mapping.in_v0.eq(True)]
    comparison = {
        'reviewed_cells_in_v0_datasets_after_basic_filters': int(v0.cells.sum()),
        'v2_cells_in_v0_datasets': int(v0.loc[v0.included, 'cells'].sum()),
        'v2_cells_in_new_datasets': int(mapping.loc[~mapping.in_v0.eq(True) & mapping.included, 'cells'].sum()),
    }
    pd.DataFrame([comparison]).to_csv(directory / 'v0_v2_comparison.csv', index=False)
    info = json.loads((whitelist.parent / 'ontology_provenance.json').read_text())
    provenance = {
        **info, 'census_version': CENSUS_VERSION, 'code_version': code_version,
        'assay_scope': assay_scope, 'assays': ASSAYS if assay_scope == 'pilot_10x' else None,
        'filter': base_filter, 'assay_policy': ASSAY_POLICY,
        'manual_eligibility_overrides_sha256': sha256(overrides),
        'dataset_exclusions': hard_excluded, 'provenance_rules': settings,
        'sample_metadata_sha256': sha256(sample_metadata) if sample_metadata else None,
        'coordinate_ranges_sha256': sha256(coordinate_ranges) if coordinate_ranges else None,
        'matched_ontology_terms': prior['matched_ontology_terms'],
        'composite_handling': 'Split literal ||, compare exact IDs, require sample-scoped evidence for composites.',
        'eligibility_criteria': 'Require source-evidenced cancer or matched normal provenance. Preserve cell type for evaluation.',
        'eligible_cells': int(study.eligible_cells.sum()), 'excluded_cells': int(study.excluded_cells.sum()),
        'eligible_datasets': int(study.eligible_cells.gt(0).sum()), 'screened_datasets': len(study),
        'global_screened_cells': prior['screened_cells'],
        'outside_review_universe_cells': int(prior['screened_cells'] - mapping.cells.sum()),
        'excluded_parquet_scope': 'Rows passing the basic filters in exact-match, newly neoplastic, v0, override or audit-focus datasets.',
        'manifest_sha256': sha256(directory / 'eligible_cells.parquet'),
        'comparison': comparison,
    }
    write_json(directory / 'provenance.json', provenance)
    return provenance
