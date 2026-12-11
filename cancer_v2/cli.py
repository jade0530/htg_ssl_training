"""Versioned CELLxGENE cancer cohort preparation and sampling commands."""
import argparse
import json
from pathlib import Path
import subprocess

import yaml

from subsets import FRACTIONS
from .assays import ASSAY_SCOPES, assay_audit
from .cohort import CENSUS_VERSION, build_manifests, discover
from .malignant_screen import build_malignant_screen
from .ontology import compile_whitelist, sha256
from .sampling import (aggregate_metrics, generate_shared_subsets, generate_subsets,
                       verify_training_inputs)

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ROOT / 'cancer_v2' / 'config.yaml'


def code_version():
    head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                          check=False, text=True, capture_output=True)
    files = ['prepare.py', 'subsets.py', *(
        str(path.relative_to(ROOT)) for path in sorted((ROOT / 'cancer_v2').glob('*.py'))
    )]
    return {'git_head': head.stdout.strip() or None,
            'source_sha256': {name: sha256(ROOT / name) for name in files}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    ontology = sub.add_parser('ontology')
    ontology.add_argument('mondo', type=Path)
    ontology.add_argument('ncit', type=Path)
    ontology.add_argument('output', type=Path)
    screen = sub.add_parser('discover')
    screen.add_argument('whitelist', type=Path)
    screen.add_argument('output', type=Path)
    screen.add_argument('--v0-report', required=True, type=Path)
    screen.add_argument('--assay-scope', choices=ASSAY_SCOPES, default='pilot_10x')
    audit = sub.add_parser('assay-audit', help='Count and flag all human RNA assays without changing cohort eligibility.')
    audit.add_argument('whitelist', type=Path)
    audit.add_argument('mondo', type=Path)
    audit.add_argument('output', type=Path)
    audit.add_argument('--eligible', type=Path, help='Optional frozen manifest for a row-aligned per-cell flags file.')
    build = sub.add_parser('build')
    build.add_argument('whitelist', type=Path)
    build.add_argument('discovery', type=Path, help='All-assay audit folder, or the discovery folder for a reviewed build.')
    build.add_argument('overrides', type=Path, nargs='?', help='Legacy reviewed-build rule ledger.')
    build.add_argument('output', type=Path)
    build.add_argument('--eligibility', choices=['malignant_screen', 'reviewed'])
    build.add_argument('--sample-metadata', type=Path)
    build.add_argument('--coordinate-ranges', type=Path)
    split = sub.add_parser('split')
    split.add_argument('cohort', type=Path, help='Malignant screen parent with both assay scopes, or reviewed cohort.')
    split.add_argument('output', type=Path)
    split.add_argument('--identity-crosswalk', type=Path)
    preflight = sub.add_parser('preflight', help='Verify shared Cancer v2 manifests and optionally an expression bundle.')
    preflight.add_argument('subsets', type=Path)
    preflight.add_argument('--bundle', type=Path)
    preflight.add_argument('--fraction', type=float, choices=FRACTIONS, default=0.01)
    metrics = sub.add_parser('metrics')
    metrics.add_argument('scores', type=Path)
    metrics.add_argument('split_manifest', type=Path)
    metrics.add_argument('output', type=Path)
    metrics.add_argument('--metrics', nargs='+', default=['mse'])
    for command in (screen, build, split):
        command.add_argument('--config', type=Path, default=SETTINGS)
    args = parser.parse_args(argv)
    if args.command == 'build':
        eligibility = args.eligibility or ('reviewed' if args.overrides else 'malignant_screen')
        if (eligibility == 'reviewed') != (args.overrides is not None):
            build.error('Pass the positional override ledger only for a reviewed build.')
        if eligibility == 'malignant_screen' and args.coordinate_ranges is not None:
            build.error('The exact-match build derives coordinate ranges from the pinned Census.')

    if args.command == 'ontology':
        print(json.dumps(compile_whitelist(args.mondo, args.ncit, args.output), indent=2), flush=True)
    elif args.command == 'split':
        settings = yaml.safe_load(args.config.read_text())
        if (args.cohort / 'provenance.json').is_file():
            generate_subsets(args.cohort, args.output, settings['split'], args.identity_crosswalk)
        else:
            crosswalk = args.identity_crosswalk or ROOT / 'cancer_v2' / 'identity_crosswalk.tsv'
            report = generate_shared_subsets(args.cohort, args.output, settings['split'],
                                             crosswalk, code_version())
            print(json.dumps(report, indent=2), flush=True)
    elif args.command == 'preflight':
        report = verify_training_inputs(args.subsets, args.bundle, args.fraction)
        print(json.dumps(report, indent=2), flush=True)
    elif args.command == 'metrics':
        aggregate_metrics(args.scores, args.split_manifest, args.output, args.metrics)
    else:
        import cellxgene_census

        settings = yaml.safe_load(args.config.read_text()) if hasattr(args, 'config') else None
        buffers = {'py.init_buffer_bytes': 32 * 1024**2, 'soma.init_buffer_bytes': 32 * 1024**2}
        with cellxgene_census.open_soma(census_version=CENSUS_VERSION, tiledb_config=buffers) as census:
            if args.command == 'discover':
                discover(census, args.whitelist, args.output, settings['cohort'], args.v0_report, args.assay_scope)
            elif args.command == 'assay-audit':
                assay_audit(census, CENSUS_VERSION, args.whitelist, args.mondo, args.output, args.eligible)
            elif eligibility == 'malignant_screen':
                report = build_malignant_screen(census, args.whitelist, args.discovery, args.output,
                                                settings['split'], code_version(), args.sample_metadata)
                print(json.dumps(report, indent=2), flush=True)
            else:
                cohort = dict(settings['cohort'])
                cohort['reserved_ici_dataset_ids'] = settings['split']['reserved_ici_dataset_ids']
                cohort['reserved_ici_collection_ids'] = settings['split']['reserved_ici_collection_ids']
                ranges = args.coordinate_ranges or args.discovery / 'coordinate_ranges.tsv'
                if args.coordinate_ranges is None and not ranges.is_file():
                    ranges = None
                report = build_manifests(census, args.whitelist, args.discovery, args.overrides,
                                         args.output, cohort, code_version(), args.sample_metadata, ranges)
                print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
