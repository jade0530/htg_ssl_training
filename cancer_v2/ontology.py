"""Compile a pinned MONDO screen and an evidence-based malignant whitelist."""
from collections import Counter, defaultdict, deque
from functools import lru_cache
import csv
import hashlib
import json
from pathlib import Path
import re
from shutil import copyfile
from zipfile import ZipFile
from io import TextIOWrapper

MONDO_VERSION = '2026-10-06'
MONDO_URL = f'https://github.com/monarch-initiative/mondo/releases/download/v{MONDO_VERSION}/mondo.obo'
MONDO_SHA256 = '2631e8e165d41def1a46749adb1ce0a336c8aba7f6bc0978729592cee8fed60b'
OFFICIAL_QUERY = (
    f'https://raw.githubusercontent.com/monarch-initiative/mondo/v{MONDO_VERSION}/'
    'src/sparql/reports/COUNT-human-cancer-diseases.sparql'
)
NCIT_VERSION = '26.10d'
NCIT_SHA256 = 'bbb28631799046e1227ac221636c2de6bb1d2b79bf6c8e0a1143a797176d6736'
NCIT_URL = f'https://evs.nci.nih.gov/ftp1/NCI_Thesaurus/Thesaurus_{NCIT_VERSION}.FLAT.zip'
NORMAL = 'PATO:0000461'
ID_PATTERN = re.compile(r'[A-Za-z][A-Za-z0-9_]*:[A-Za-z0-9_.-]+')
CLASS_ROOTS = {
    'official_broad': 'MONDO:0045024', 'neoplasm': 'MONDO:0005070',
    'malignant': 'MONDO:0004992', 'benign': 'MONDO:0005165',
    'precursor_or_in_situ': 'MONDO:0021074', 'susceptibility': 'MONDO:0042489',
    'nonhuman': 'MONDO:0005583',
}
NCIT_ROOTS = {
    'malignant': 'C9305', 'benign': 'C3677',
    'precursor_or_in_situ': 'C3341', 'uncertain_behavior': 'C3646',
}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, sort_keys=True, indent=2) + '\n')


def read_obo(path):
    terms = {}
    stanza = None
    version = ''
    with Path(path).open(encoding='utf-8') as stream:
        for raw in stream:
            line = raw.rstrip()
            if line.startswith('data-version: '):
                version = line.split(': ', 1)[1]
            if line.startswith('['):
                stanza = defaultdict(list) if line == '[Term]' else None
                continue
            if stanza is not None and ': ' in line:
                key, value = line.split(': ', 1)
                stanza[key].append(value)
                if key == 'id' and value.startswith('MONDO:'):
                    terms[value] = stanza
    return version, terms


def descendants(parents, root):
    children = defaultdict(list)
    for child, ancestors in parents.items():
        for ancestor in ancestors:
            children[ancestor].append(child)
    found = {root}
    queue = deque([root])
    while queue:
        for child in children[queue.popleft()]:
            if child not in found:
                found.add(child)
                queue.append(child)
    return found


def ncit_categories(path):
    parents = {}
    with ZipFile(path) as archive, TextIOWrapper(archive.open('Thesaurus.txt'), encoding='utf-8') as stream:
        for code, _, parent_ids, *_ in csv.reader(stream, delimiter='\t', quoting=csv.QUOTE_NONE):
            parents[code] = parent_ids.split('|') if parent_ids else []
    return {category: descendants(parents, root) for category, root in NCIT_ROOTS.items()}


def classify(term_id, term, branches, ncit):
    if 'true' in term.get('is_obsolete', []):
        return 'obsolete', 'excluded', 'obsolete MONDO identifier; no automatic substitution'
    if term_id in branches['nonhuman']:
        return 'nonhuman', 'excluded', CLASS_ROOTS['nonhuman']
    if term_id in branches['susceptibility']:
        return 'susceptibility', 'excluded', CLASS_ROOTS['susceptibility']

    equivalent = {value.split()[0][5:] for value in term.get('xref', [])
                  if value.startswith('NCIT:') and '"MONDO:equivalentTo"' in value}
    evidence = {category: sorted(equivalent & members) for category, members in ncit.items()}
    malignant = term_id in branches['malignant'] or bool(evidence['malignant'])
    benign = term_id in branches['benign'] or bool(evidence['benign'])
    precursor = term_id in branches['precursor_or_in_situ'] or bool(evidence['precursor_or_in_situ'])
    uncertain = bool(evidence['uncertain_behavior'])
    reason = '; '.join(
        [CLASS_ROOTS[category] for category in ('malignant', 'benign', 'precursor_or_in_situ')
         if term_id in branches[category]]
        + [f'NCIt {category}: {", ".join(codes)}' for category, codes in evidence.items() if codes]
    )
    if uncertain:
        return 'uncertain_behavior', 'review', reason
    if precursor:
        return 'precursor_or_in_situ', 'excluded', reason
    if benign and malignant:
        return 'conflicting_behavior', 'review', reason
    if benign:
        return 'benign', 'excluded', reason
    if malignant:
        return 'malignant', 'included', reason
    if term_id in branches['official_broad'] or term_id in branches['neoplasm']:
        return 'ambiguous_neoplasm', 'review', 'neoplastic ancestry without specific malignant evidence'
    return 'other', 'excluded', 'outside the supported cancer classifications'


def compile_whitelist(mondo_path, ncit_path, directory):
    expected = f'releases/{MONDO_VERSION}'
    version, terms = read_obo(mondo_path)
    if version != expected or sha256(mondo_path) != MONDO_SHA256:
        raise ValueError(f'Expected the original MONDO {expected} release asset and SHA-256.')
    if sha256(ncit_path) != NCIT_SHA256:
        raise ValueError('NCIt input does not match the pinned NCI release asset.')
    parents = {key: [value.split()[0] for value in term.get('is_a', [])] for key, term in terms.items()}
    branches = {category: descendants(parents, root) for category, root in CLASS_ROOTS.items()}
    ncit = ncit_categories(ncit_path)
    directory.mkdir(parents=True, exist_ok=False)
    copyfile(mondo_path, directory / 'mondo.obo')
    copyfile(ncit_path, directory / 'ncit.flat.zip')
    whitelist = directory / 'cancer_ontology_whitelist.tsv'
    counts = Counter()
    with whitelist.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['ontology_id', 'ontology_label', 'parent_ontology_ids', 'cancer_category',
                         'inclusion_status', 'inclusion_reason', 'mondo_version', 'replacement_ids'])
        for key, term in sorted(terms.items()):
            category, status, reason = classify(key, term, branches, ncit)
            counts[category] += 1
            if status == 'included' and key not in branches['malignant']:
                counts['included_outside_MONDO_cancer_branch'] += 1
            writer.writerow([key, term['name'][0], '||'.join(sorted(parents[key])), category,
                             status, reason, MONDO_VERSION, '||'.join(term.get('replaced_by', []))])
    metadata = {
        'mondo_version': MONDO_VERSION, 'mondo_release_date': MONDO_VERSION,
        'mondo_source_url': MONDO_URL, 'mondo_sha256': MONDO_SHA256,
        'ncit_version': NCIT_VERSION, 'ncit_source_url': NCIT_URL, 'ncit_sha256': sha256(ncit_path),
        'official_count_query': OFFICIAL_QUERY, 'official_website_count': 4737,
        'official_query_reproduced_on_obo': sum('true' not in terms[key].get('is_obsolete', [])
                                               for key in branches['official_broad'] if key in terms),
        'count_interpretation': 'The website statistic refers to a broad cancer-or-benign-tumor branch. Release drift and OWL versus OBO representation may affect the count. Inclusion uses malignant evidence.',
        'mondo_roots': CLASS_ROOTS, 'ncit_roots': NCIT_ROOTS,
        'extraction_rules': 'Transitive MONDO is_a and exact MONDO equivalentTo NCIt mappings with NCIt asserted parent closure. Obsolete and nonhuman are excluded, precursor and susceptibility are excluded, conflicting or uncertain behavior is reviewed.',
        'ontology_class_counts': dict(counts), 'malignant_whitelist_term_count': counts['malignant'],
        'whitelist_sha256': sha256(whitelist),
    }
    write_json(directory / 'ontology_provenance.json', metadata)
    return metadata


def load_matcher(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        terms = {row['ontology_id']: row for row in csv.DictReader(stream, delimiter='\t')}
    included = {key for key, row in terms.items() if row['inclusion_status'] == 'included'}

    @lru_cache(maxsize=None)
    def match(annotation):
        pieces = [value.strip() for value in annotation.split('||')]
        parsed = tuple(dict.fromkeys(value for value in pieces if value))
        matched = tuple(code for code in parsed if code in included)
        unmatched = tuple(code for code in parsed if code not in included)
        issues = [code for code in parsed if not ID_PATTERN.fullmatch(code)
                  or (code != NORMAL and code not in terms)
                  or (code in terms and terms[code]['cancer_category'] == 'obsolete')]
        if len(pieces) > 1 and any(not piece for piece in pieces):
            issues.append('<empty component>')
        if matched and (unmatched or issues):
            category = 'composite_match'
        elif matched:
            category = 'cancer_only_match'
        elif not parsed or issues:
            category = 'missing_obsolete_or_unresolved'
        elif parsed == (NORMAL,):
            category = 'normal_or_healthy'
        else:
            category = 'no_cancer_match'
        return parsed, matched, unmatched, tuple(issues), category

    return terms, match


def original_pairs(disease, annotation):
    labels = [piece.strip() for piece in disease.split('||')]
    ids = [piece.strip() for piece in annotation.split('||')]
    return json.dumps(list(zip(labels, ids))) if len(labels) == len(ids) and all(labels + ids) else '[]'
