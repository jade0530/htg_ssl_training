import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from cancer_v2.cohort import ASSAYS, CENSUS_VERSION, RULE_FIELDS, build_manifests, discover, enrich_samples, read_rules, reviewed_batch
from cancer_v2.ontology import CLASS_ROOTS, NCIT_ROOTS, classify, load_matcher, original_pairs
from cancer_v2.sampling import balanced_validation, collection_splits, generate_subsets, read_identities

ROOT = Path(__file__).parent
CANCER = 'MONDO:0001056'
OTHER = 'MONDO:0005011'
ADVANCED = 'MONDO:0018177'
OLD = 'MONDO:0003228'
NORMAL = 'PATO:0000461'


@pytest.fixture
def ontology(tmp_path):
    fields = ['ontology_id', 'ontology_label', 'cancer_category', 'inclusion_status']
    path = tmp_path / 'cancer_ontology_whitelist.tsv'
    with path.open('w') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(fields)
        writer.writerows([
            (CANCER, 'gastric cancer', 'malignant', 'included'),
            (ADVANCED, 'glioblastoma', 'malignant', 'included'),
            (OTHER, 'Crohn disease', 'other', 'excluded'),
            (OLD, 'obsolete disease', 'obsolete', 'excluded'),
        ])
    (tmp_path / 'ontology_provenance.json').write_text('{}')
    return path


def rule(dataset, *, donor='', tissue='', disease='', decision='include_cancer'):
    return dict(zip(RULE_FIELDS, [dataset, '', donor, tissue, disease, decision, 'Reviewed evidence', 'DOI']))


def test_exact_ontology_resolution(ontology):
    _, match = load_matcher(ontology)
    assert match(CANCER + '0')[1] == ()
    assert match(f' {CANCER} || {OTHER} || {CANCER} ') == (
        (CANCER, OTHER), (CANCER,), (OTHER,), (), 'composite_match')
    assert match(f'{CANCER} || {ADVANCED}')[-1] == 'cancer_only_match'
    assert match(f'{CANCER}||')[-1] == 'composite_match'
    assert match(NORMAL)[-1] == 'normal_or_healthy'
    assert match(OTHER)[-1] == 'no_cancer_match'
    assert match(OLD)[-1] == 'missing_obsolete_or_unresolved'
    assert match('')[-1] == 'missing_obsolete_or_unresolved'
    assert match('N/A')[3] == ('N/A',)
    assert json.loads(original_pairs('tumor || Crohn', f'{CANCER} || {OTHER}')) == [
        ['tumor', CANCER], ['Crohn', OTHER]]
    assert original_pairs('cannot align labels', f'{CANCER} || {OTHER}') == '[]'


def test_sample_provenance_prevents_incidental_and_dataset_pull_in(ontology):
    _, match = load_matcher(ontology)
    settings = yaml.safe_load((ROOT / 'cancer_v2/config.yaml').read_text())
    hard = settings['cohort']['exclusions']
    mssm = '37a17b78-4864-4a42-b67b-31c00962795a'
    hbcc = '5c97eeeb-7e52-44b3-b010-b832b1f5424c'
    mixed = f'{CANCER} || {OTHER}'
    rows = [
        (mssm, 'abc', ADVANCED, 'brain', 'neuron'),
        (hbcc, 'Donor_837', mixed, 'brain', 'neuron'),
        ('gut', 'positive', CANCER, 'stomach', 'immune'),
        ('gut', 'positive', CANCER, 'stomach', 'stromal'),
        ('gut', 'positive', NORMAL, 'stomach', 'immune'),
        ('gut', 'unpaired', NORMAL, 'stomach', 'immune'),
        ('gut', 'unrelated', OTHER, 'stomach', 'immune'),
        ('gut', 'unrelated', CANCER, 'stomach', 'stromal'),
        ('gut', 'positive', mixed, 'colon', 'epithelial'),
        ('gut', 'positive', mixed, 'stomach', 'epithelial'),
    ]
    frame = pd.DataFrame(rows, columns=['dataset_id', 'donor_id', 'disease_ontology_term_id',
                                        'tissue', 'cell_type'])
    frame['disease'] = frame.disease_ontology_term_id
    rules = {
        hbcc: [rule(hbcc, donor='Donor_837', tissue='brain', disease=mixed)],
        'gut': [rule('gut'), rule('gut', donor='positive', tissue='stomach', disease=CANCER),
                rule('gut', donor='positive', tissue='stomach', disease=NORMAL, decision='include_matched_normal'),
                rule('gut', donor='positive', tissue='stomach', disease=mixed)],
    }
    catalog = pd.DataFrame({'dataset_id': [mssm, hbcc, 'gut'], 'collection_id': ['a', 'a', 'b']}).set_index('dataset_id')
    result = reviewed_batch(frame, frame.columns, catalog, rules, hard, {'gut'}, match)
    assert result.index[result.included].tolist() == [2, 3, 4, 9]
    assert result.iloc[4].eligibility_category == 'verified_matched_normal'
    assert result.iloc[5].eligibility_category != 'verified_matched_normal'
    assert result.iloc[0].eligibility_category == result.iloc[1].eligibility_category == 'excluded_cohort'


def split_settings():
    return dict(seed=42, validation_collection_fraction=.3, validation_cells=12, size_matched_training_cells=100,
                test_collection_ids=['D'], test_evidence='Test study source', reserved_ici_dataset_ids=['reserved'],
                reserved_ici_collection_ids=[], reserved_ici_patient_ids=[], reserved_ici_sample_ids=[])


def test_collection_and_identity_split():
    cells = pd.DataFrame(dict(soma_joinid=range(5), collection_id=list('ABCDE'), dataset_id=list('abcde'),
                              donor_id=['same_id'] * 5, sample_id=['q', 'q', 's', 't', 'u']))
    columns = ['entity_type', 'dataset_id', 'local_id', 'canonical_id', 'evidence']
    crosswalk = pd.DataFrame([('patient', 'a', 'same_id', 'known', 'study'), ('patient', 'b', 'same_id', 'known', 'study')],
                             columns=columns)
    assignment, report = collection_splits(cells, split_settings(), crosswalk)
    assert assignment['A'] == assignment['B']
    assert assignment['D'] == 'test'
    assert report['identity_coverage']['patient']['confirmed_ids'] == 1
    assert report['confirmed_patient_overlap'] is False
    crosswalk.loc[1, 'dataset_id'] = 'd'
    with pytest.raises(ValueError, match='links a test'):
        collection_splits(cells, split_settings(), crosswalk)
    reserved = split_settings() | {'reserved_ici_patient_ids': ['known']}
    with pytest.raises(ValueError, match='reserved ICI'):
        collection_splits(cells, reserved, crosswalk)


def test_balanced_validation_without_duplication():
    val = pd.DataFrame(dict(soma_joinid=range(17), collection_id=['A'] * 2 + ['B'] * 15))
    first = balanced_validation(val, 8, 42)
    second = balanced_validation(val.iloc[::-1], 8, 42)
    assert first.soma_joinid.tolist() == second.soma_joinid.tolist()
    assert first.soma_joinid.is_unique
    assert first.collection_id.value_counts().to_dict() == {'B': 6, 'A': 2}


def test_frozen_build_and_subsets_exclude_unapproved_cells(tmp_path, ontology):
    cohorts = 'ABCDE'
    frame = pd.DataFrame([{
        'soma_joinid': i, 'dataset_id': group.lower(), 'disease': 'gastric cancer' if i % 2 else 'Crohn disease',
        'disease_ontology_term_id': CANCER if i % 2 else OTHER, 'assay': ASSAYS[0], 'is_primary_data': True,
        'raw_sum': 1, 'tissue': 'stomach' if group != 'D' else 'test_tissue',
        'donor_id': f'donor_{i}', 'cell_type': 'immune' if i % 2 else 'stromal',
    } for group_idx, group in enumerate(cohorts) for i in range(group_idx * 20, (group_idx + 1) * 20)])
    manifest = pd.DataFrame({'dataset_id': list(cohorts.lower()), 'collection_id': list(cohorts),
                             'collection_name': list(cohorts), 'dataset_title': list(cohorts),
                             'collection_doi': [''] * 5, 'citation': [''] * 5})

    class Obs:
        schema = SimpleNamespace(names=list(frame))

        def read(self, column_names, value_filter):
            assert 'raw_sum > 0' in value_filter and 'is_primary_data == True' in value_filter
            import pyarrow as pa

            yield pa.Table.from_pandas(frame[column_names], preserve_index=False)

    census = {'census_data': {'homo_sapiens': SimpleNamespace(obs=Obs())},
              'census_info': {'datasets': SimpleNamespace(read=lambda: SimpleNamespace(
                  concat=lambda: SimpleNamespace(to_pandas=lambda: manifest)))}}
    discovery = tmp_path / 'discovery'
    discover(census, ontology, discovery, {'audit_focus_dataset_ids': []})
    overrides = tmp_path / 'rules.tsv'
    pd.DataFrame([rule(group.lower()) for group in cohorts], columns=RULE_FIELDS).to_csv(overrides, sep='\t', index=False)
    assert read_rules(overrides)['a'][0]['decision'] == 'include_cancer'
    frozen = tmp_path / 'cohort'
    cfg = dict(audit_focus_dataset_ids=[], exclusions={}, sample_review_required_dataset_ids=[])
    report = build_manifests(census, ontology, discovery, overrides, frozen, cfg, {'git_head': 'fixture'})
    eligible = pd.read_parquet(frozen / 'eligible_cells.parquet')
    assert report['census_version'] == CENSUS_VERSION and len(eligible) == 50
    assert set(eligible.soma_joinid) == set(range(1, 100, 2))
    assert pd.read_parquet(frozen / 'excluded_cells_manifest.parquet').shape[0] == 50
    assert report['manifest_sha256'] == hashlib.sha256((frozen / 'eligible_cells.parquet').read_bytes()).hexdigest()

    output = tmp_path / 'subsets'
    generate_subsets(frozen, output, split_settings())
    train = pd.read_csv(output / 'train_100pct.csv')
    pilot = pd.read_csv(output / 'train_1pct.csv')
    assert pilot.soma_joinid.tolist() == train.soma_joinid.iloc[:len(pilot)].tolist()
    splits = pd.read_parquet(output / 'split_manifest.parquet')
    assert set(splits.soma_joinid) == set(eligible.soma_joinid)
    assert splits.groupby('collection_id').split.nunique().max() == 1
    assert set(pd.read_csv(output / 'test.csv').dataset_id) == {'d'}
    assert 'test_tissue' not in json.loads((output / 'manifest_info.json').read_text())['context_vocabularies']['tissue']
    assert list(read_identities(None).columns) == ['entity_type', 'dataset_id', 'local_id', 'canonical_id', 'evidence']


def test_ncit_equivalence_and_nonmalignant_ancestry():
    branches = {category: set() for category in CLASS_ROOTS}
    ncit = {category: set() for category in NCIT_ROOTS}
    ncit['malignant'].add('C3270')
    term = {'xref': ['NCIT:C3270 {source="MONDO:equivalentTo"}']}
    assert classify(CANCER, term, branches, ncit)[:2] == ('malignant', 'included')
    branches['precursor_or_in_situ'].add(CANCER)
    assert classify(CANCER, term, branches, ncit)[:2] == ('precursor_or_in_situ', 'excluded')
    branches['nonhuman'].add(CANCER)
    assert classify(CANCER, term, branches, ncit)[:2] == ('nonhuman', 'excluded')
    branches['official_broad'].add(OTHER)
    assert classify(OTHER, {}, branches, ncit)[:2] == ('ambiguous_neoplasm', 'review')
    assert classify(ADVANCED, {'xref': ['NCIT:C3270']}, branches, ncit)[1] == 'excluded'


def test_supplied_samples_require_exact_census_and_dataset_keys():
    cells = pd.DataFrame({'soma_joinid': [4, 2, 9], 'dataset_id': ['b', 'a', 'c'],
                          'sample_id': ['', '', 'census-existing']})
    samples = pd.DataFrame({'soma_joinid': [2, 4], 'dataset_id': ['a', 'b'],
                            'sample_id': ['sample-a', 'sample-b'], 'evidence': ['study-a', 'study-b']})
    got = enrich_samples(cells.copy(), samples.set_index('soma_joinid'))
    assert got.sample_id.tolist() == ['sample-b', 'sample-a', 'census-existing']
    samples.loc[0, 'dataset_id'] = 'b'
    with pytest.raises(ValueError, match='dataset does not match'):
        enrich_samples(cells.copy(), samples.set_index('soma_joinid'))


def test_assay_flags_distinguish_family_and_pilot(tmp_path):
    from cancer_v2.assays import add_assay_flags, technology_group, write_cell_assay_flags

    rows = pd.DataFrame({'soma_joinid': [7, 3, 8, 11],
                         'dataset_id': ['a', 'b', 'c', 'd'],
                         'assay': ["10x 3' v3", "10x 3' v4", 'Smart-seq2', None]})
    categories = technology_group(rows.copy())
    assert categories.tolist() == ['pilot_10x', 'other_10x', 'non_10x', 'non_10x']
    expected = add_assay_flags(rows.copy())
    assert expected.is_10x.tolist() == [True, True, False, False]
    assert expected.is_pilot_10x_assay.tolist() == [True, False, False, False]
    eligible = tmp_path / 'eligible.parquet'
    output = tmp_path / 'flags.parquet'
    rows.to_parquet(eligible, index=False)
    write_cell_assay_flags(eligible, output)
    pd.testing.assert_frame_equal(pd.read_parquet(output), expected)


def test_assay_audit_counts_other_10x_and_non_10x(ontology, tmp_path):
    import pyarrow as pa
    from cancer_v2.assays import BASIC_FILTER, assay_audit

    mondo = tmp_path / 'mondo.obo'
    mondo.write_text(f'data-version: test\n[Term]\nid: {CANCER}\nname: gastric cancer\n'
                     'is_a: MONDO:0045024\n', encoding='utf-8')
    rows = pa.table({'dataset_id': ['a', 'b', 'c', 'd'],
                     'disease': ['gastric cancer', 'gastric cancer', 'gastric cancer', 'other'],
                     'disease_ontology_term_id': [CANCER, CANCER, CANCER, OTHER],
                     'assay': ["10x 3' v3", "10x 3' v4", 'Smart-seq2', 'Smart-seq2'],
                     'assay_ontology_term_id': ['EFO:1', 'EFO:2', 'EFO:3', 'EFO:3']})

    class Obs:
        def read(self, column_names, value_filter):
            assert value_filter == BASIC_FILTER
            yield rows.select(column_names)

    census = {'census_data': {'homo_sapiens': SimpleNamespace(obs=Obs())}}
    output = tmp_path / 'audit'
    assay_audit(census, CENSUS_VERSION, ontology, mondo, output)
    summary = pd.read_csv(output / 'assay_summary.csv')
    matched = summary[summary.scope == 'malignant_whitelist_match'].set_index('technology_group')
    assert matched.cells.to_dict() == {'non_10x': 1, 'other_10x': 1, 'pilot_10x': 1}
    total = summary[summary.scope == 'all_primary_positive'].set_index('technology_group')
    assert total.loc['non_10x', 'cells'] == 2


def test_default_malignant_screen_shared_splits_and_preflight(ontology, tmp_path, monkeypatch):
    import re

    import pyarrow as pa

    from cancer_v2.cli import main
    from cancer_v2.ontology import sha256
    from cancer_v2.sampling import verify_training_inputs
    from subsets import read_manifests

    columns = ['soma_joinid', 'dataset_id', 'disease_ontology_term_id', 'assay',
               'donor_id', 'is_primary_data', 'raw_sum']
    frame = pd.DataFrame([
        (1, 'a', CANCER, ASSAYS[0], 'donor_1', True, 2),
        (2, 'a', NORMAL, ASSAYS[0], 'donor_1', True, 3),
        (3, 'a', CANCER + ' || ' + OTHER, ASSAYS[1], 'donor_1', True, 4),
        (4, 'a', CANCER, ASSAYS[0], 'donor_1', False, 5),
        (5, 'a', CANCER, ASSAYS[0], 'donor_1', True, 0),
        (6, 'b', ADVANCED, ASSAYS[0], 'donor_1', True, 2),
        (7, 'b', CANCER, 'Smart-seq2', 'donor_2', True, 2),
        (8, 'd', ADVANCED, ASSAYS[0], 'donor_1', True, 2),
        (9, 'reserved', ADVANCED, ASSAYS[0], 'donor_1', True, 2),
        (10, 'd', OTHER, ASSAYS[0], 'donor_2', True, 2),
        (11, 'extra', CANCER, 'Smart-seq2', 'donor_extra', True, 2),
    ], columns=columns)
    frame = frame.assign(disease=frame.disease_ontology_term_id, tissue='stomach', cell_type='immune')
    dataset_ids = ['a', 'b', 'd', 'extra', 'reserved']
    catalog = pd.DataFrame({'dataset_id': dataset_ids, 'collection_id': ['A', 'B', 'D', 'X', 'R'],
                            'dataset_title': dataset_ids, 'collection_name': dataset_ids,
                            'citation': '', 'collection_doi': '', 'dataset_version_id': ''})

    class Obs:
        schema = SimpleNamespace(names=list(frame))

        def read(self, column_names, value_filter, coords=None):
            assert 'raw_sum > 0' in value_filter and 'is_primary_data == True' in value_filter
            values = re.search(r'disease_ontology_term_id in (\[.*?\])', value_filter)[1]
            selected = frame.loc[frame.is_primary_data & frame.raw_sum.gt(0)
                                 & frame.disease_ontology_term_id.isin(json.loads(values))]
            if coords is not None:
                dataset = json.loads(re.search(r'dataset_id == ("[^"]*")', value_filter)[1])
                selected = selected.loc[selected.dataset_id.eq(dataset)
                                        & selected.soma_joinid.between(coords[0].start, coords[0].stop)]
            yield pa.Table.from_pandas(selected[column_names], preserve_index=False)

    catalog_read = SimpleNamespace(concat=lambda: SimpleNamespace(to_pandas=lambda: catalog))
    census = {'census_data': {'homo_sapiens': SimpleNamespace(obs=Obs())},
              'census_info': {'datasets': SimpleNamespace(read=lambda: catalog_read)}}
    from contextlib import nullcontext
    import cellxgene_census

    monkeypatch.setattr(cellxgene_census, 'open_soma', lambda **kwargs: nullcontext(census))
    audit = tmp_path / 'audit'
    audit.mkdir()
    (audit / 'provenance.json').write_text(json.dumps({'census_version': CENSUS_VERSION,
                                                     'whitelist_sha256': sha256(ontology)}))
    counts = frame[frame.is_primary_data & frame.raw_sum.gt(0)].groupby(
        ['dataset_id', 'disease_ontology_term_id', 'assay']).size().rename('cells').reset_index()
    _, match = load_matcher(ontology)
    counts['malignant_ontology_ids'] = counts.disease_ontology_term_id.map(lambda term: '||'.join(match(term)[1]))
    counts.to_csv(audit / 'census_disease_assay_counts.tsv', index=False, sep='\t')

    settings = tmp_path / 'settings.yaml'
    settings.write_text(yaml.safe_dump({'split': split_settings() | {'validation_cells': 1}}))
    output = tmp_path / 'screen'
    main(['build', str(ontology), str(audit), str(output), '--config', str(settings)])
    full = pd.read_parquet(output / 'all_assays/eligible_cells.parquet')
    pilot_path = output / 'pilot_10x'
    pilot = pd.read_parquet(pilot_path / 'eligible_cells.parquet')
    assert set(full.soma_joinid) == {1, 3, 6, 7, 8, 9, 11}
    assert pilot.soma_joinid.tolist() == [1, 3, 6, 8, 9]
    assert pilot[pilot.soma_joinid.eq(3)].matched_cancer_ontology_ids.item() == CANCER
    assert full[full.known_reserved_ici].soma_joinid.tolist() == [9]
    datasets = pd.read_csv(pilot_path / 'included_datasets.csv').set_index('dataset_id')
    assert datasets.included_cells.to_dict() == {'a': 2, 'b': 1, 'd': 1, 'reserved': 1}
    samples = pd.read_csv(pilot_path / 'included_samples.tsv', sep='\t', keep_default_na=False)
    assert samples.sample_id.eq('').all()
    assert samples.identifier_granularity.eq('dataset_donor_tissue').all()
    assert samples.included_cells.sum() == len(pilot)

    shared = tmp_path / 'subsets'
    with pytest.raises(ValueError, match='Pass the parent'):
        main(['split', str(pilot_path), str(shared), '--config', str(settings)])
    main(['split', str(output), str(shared), '--config', str(settings)])
    assignment = (shared / 'collection_assignment.csv').read_bytes()
    validation = (shared / 'validation.csv').read_bytes()
    pilot_subsets = shared / 'pilot_10x'
    for scope, expected in [('pilot_10x', {1, 3, 6, 8}), ('all_assays', {1, 3, 6, 7, 8, 11})]:
        subsets = shared / scope
        assert (subsets / 'validation.csv').read_bytes() == validation
        assert (subsets / 'collection_assignment.csv').read_bytes() == assignment
        assert set(pd.read_parquet(subsets / 'split_manifest.parquet').soma_joinid) == expected
        assert pd.read_csv(subsets / 'reserved_ici_exclusions.csv').cells.tolist() == [1]
        assert pd.read_csv(subsets / 'test.csv').soma_joinid.tolist() == [8]
        assert verify_training_inputs(subsets, None, .01)['cell_overlap'] == 0

    old = tmp_path / 'previous_subsets'
    old.mkdir()
    (old / 'manifest_info.json').write_text(json.dumps({'census_release': CENSUS_VERSION}))
    with pytest.raises(ValueError, match='regenerated shared split'):
        verify_training_inputs(old, None, .01)

    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    bundle_info = json.loads((pilot_subsets / 'manifest_info.json').read_text())
    (bundle / 'provenance.json').write_text(json.dumps(bundle_info | {'train_fraction': .01}))
    cells = read_manifests(pilot_subsets, .01)
    cells.to_csv(bundle / 'cells.csv', index=False)
    assert verify_training_inputs(pilot_subsets, bundle, .01)['collection_overlap'] == 0
    cells.loc[0, 'soma_joinid'] = 8
    cells.to_csv(bundle / 'cells.csv', index=False)
    with pytest.raises(ValueError, match='expression rows differ'):
        verify_training_inputs(pilot_subsets, bundle, .01)

    train_path = pilot_subsets / 'train_1pct.csv'
    train = pd.read_csv(train_path)
    train.loc[0, 'soma_joinid'] = pd.read_csv(pilot_subsets / 'validation.csv').soma_joinid.iloc[0]
    train.to_csv(train_path, index=False)
    with pytest.raises(ValueError, match='checksum mismatch'):
        verify_training_inputs(pilot_subsets, None, .01)
