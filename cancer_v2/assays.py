"""Assay flags shared by the Cancer v2 manifests and the technology audit."""
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .ontology import CLASS_ROOTS, descendants, load_matcher, read_obo, sha256, write_json

ASSAYS = ["10x 3' v3", "10x 3' v2", "10x 5' v2", "10x 5' v1", "10x 3' v1"]
ASSAY_COLUMNS = ['assay', 'is_10x', 'is_pilot_10x_assay']
ASSAY_SCOPES = ('pilot_10x', 'all_10x', 'all')
BASIC_FILTER = 'is_primary_data == True and raw_sum > 0'
ASSAY_POLICY = {
    'is_10x': 'Census assay label starts with the 10x token, case-insensitive.',
    'is_pilot_10x_assay': 'Exact match to one of the five configured pilot assay labels.',
    'scope': 'Human RNA observations in census_data. Separate spatial collections are outside this screen.',
}


def add_assay_flags(frame):
    assay = frame['assay'].astype('string').fillna('').str.strip()
    frame['is_10x'] = assay.str.match(r'^10x(?:\s|$)', case=False).astype(bool)
    frame['is_pilot_10x_assay'] = frame['assay'].isin(ASSAYS)
    return frame


def technology_group(frame):
    flags = add_assay_flags(frame)
    return flags.is_10x.map({True: 'other_10x', False: 'non_10x'}).mask(
        flags.is_pilot_10x_assay, 'pilot_10x')


def write_cell_assay_flags(eligible, output):
    columns = ['soma_joinid', 'dataset_id', 'assay']
    source = pq.ParquetFile(eligible)
    with ExitStack() as stack:
        writer = None
        for chunk in source.iter_batches(columns=columns):
            table = pa.Table.from_pandas(add_assay_flags(chunk.to_pandas()), preserve_index=False)
            if writer is None:
                writer = stack.enter_context(pq.ParquetWriter(output, table.schema, compression='zstd'))
            writer.write_table(table)
        if writer is None:
            schema = source.schema_arrow
            selected = [schema.field(column) for column in columns]
            pq.write_table(pa.Table.from_batches([], schema=pa.schema([
                *selected, pa.field('is_10x', pa.bool_()), pa.field('is_pilot_10x_assay', pa.bool_()),
            ])), output, compression='zstd')


def assay_audit(census, release, whitelist, mondo, output, eligible=None):
    """Count all technologies before sample-provenance filtering, using Census metadata only."""
    terms, match = load_matcher(whitelist)
    version, obo = read_obo(mondo)
    parents = {key: [parent.split()[0] for parent in item.get('is_a', [])] for key, item in obo.items()}
    broad = descendants(parents, CLASS_ROOTS['official_broad'])
    neoplasm = broad | descendants(parents, CLASS_ROOTS['neoplasm'])

    @lru_cache(maxsize=None)
    def annotation(ontology_ids):
        parsed, malignant_ids, _, _, category = match(ontology_ids)
        current = {term for term in parsed if term in terms and terms[term]['cancer_category'] != 'obsolete'}
        return ('||'.join(malignant_ids), category, bool(current & broad), bool(current & neoplasm))

    obs = census['census_data']['homo_sapiens'].obs
    columns = ['dataset_id', 'disease', 'disease_ontology_term_id', 'assay', 'assay_ontology_term_id']
    counts = Counter()
    processed = 0
    for batch in obs.read(column_names=columns, value_filter=BASIC_FILTER):
        aggregated = batch.group_by(columns).aggregate([([], 'count_all')])
        for row in aggregated.to_pylist():
            counts[tuple(row[name] or '' for name in columns)] += row['count_all']
        if processed // 10_000_000 != (processed + len(batch)) // 10_000_000:
            print(f'Screened {processed + len(batch):,} primary, positive-library RNA observations.', flush=True)
        processed += len(batch)

    details = pd.DataFrame([(*key, count) for key, count in sorted(counts.items())], columns=[*columns, 'cells'])
    details['technology_group'] = technology_group(details)
    fields = ['malignant_ontology_ids', 'annotation_category', 'mondo_broad_match', 'neoplasm_match']
    details[fields] = pd.DataFrame(
        [annotation(value) for value in details.disease_ontology_term_id], columns=fields)
    output.mkdir(parents=True, exist_ok=False)
    details.to_csv(output / 'census_disease_assay_counts.tsv', sep='\t', index=False)

    summaries = []
    for scope, frame in (
            ('all_primary_positive', details),
            ('malignant_whitelist_match', details[details.malignant_ontology_ids.ne('')]),
            ('mondo_official_broad_match', details[details.mondo_broad_match]),
            ('mondo_broad_or_neoplasm_match', details[details.neoplasm_match])):
        totals = frame.groupby(['technology_group', 'is_10x', 'is_pilot_10x_assay']).cells.sum().reset_index()
        summaries.append(totals.assign(scope=scope))
    summary = pd.concat(summaries, ignore_index=True)
    summary[['scope', 'technology_group', 'is_10x', 'is_pilot_10x_assay', 'cells']].to_csv(
        output / 'assay_summary.csv', index=False)

    counts_by_assay = details.groupby([*ASSAY_COLUMNS, 'assay_ontology_term_id', 'technology_group'],
                                     observed=True).cells.sum().reset_index()
    counts_by_assay.to_csv(output / 'assay_dictionary.tsv', sep='\t', index=False)
    information = {'census_version': release, 'filter': BASIC_FILTER, 'assay_policy': ASSAY_POLICY,
                   'pilot_assays': ASSAYS, 'mondo_version': version, 'mondo_sha256': sha256(mondo),
                   'whitelist_sha256': sha256(whitelist), 'screen_stage': 'before sample provenance eligibility'}
    if eligible is not None:
        write_cell_assay_flags(eligible, output / 'eligible_cell_assay_flags.parquet')
        information['eligible_manifest_sha256'] = sha256(eligible)
    write_json(output / 'provenance.json', information)
