"""Export the predeclared seed-42 adapter with checked provenance, never to Git."""

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256, fingerprint
from codealign.sft_artifacts import RELEASE_FILES, verify_adapter, verify_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/sft_release_v2'))
    parser.add_argument('--archive', type=Path, default=Path('outputs/sft_release_v2.zip'))
    args = parser.parse_args()
    adapter = Path('adapters/edit_sft_coverage_C_42')
    source = json.loads(Path('configs/model_smoke.json').read_text())
    saved, report = verify_adapter(adapter, source)
    if report['protocol']['config']['seed'] != 42 or not report['complete']:
        raise RuntimeError('Release must use the predeclared seed 42 representative')
    summary = json.loads(Path('reports/sft_improvement_summary.json').read_text())
    audit = json.loads(Path('reports/depth_sft/validation_self_audit.json').read_text())
    if not summary['acceptance_complete'] or not audit['all_required_checks_passed']:
        raise RuntimeError('SFT closure checks must be complete before packaging')
    mapping = {'adapters.safetensors': adapter / 'adapters.safetensors',
               'adapter_config.json': adapter / 'adapter_config.json',
               'training_protocol.json': adapter / 'protocol.json',
               'training_report.json': adapter / 'report.json',
               'MODEL_CARD.md': Path('MODEL_CARD.md'),
               'acceptance_summary.json': Path('reports/sft_improvement_summary.json'),
               'self_audit.json': Path('reports/depth_sft/validation_self_audit.json')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        current = verify_release(args.output)
        if (current['manifest']['adapter_sha256'] != report['adapter_sha256']
                or any(file_sha256(args.output / name) != file_sha256(path) for name, path in mapping.items())
                or json.loads((args.output / 'training_config.json').read_text()) != saved['protocol']['config']):
            raise RuntimeError('Existing release differs from current acceptance inputs; select a new output directory')
    else:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
            staging = Path(temporary) / 'release'
            staging.mkdir()
            for name, path in mapping.items():
                shutil.copyfile(path, staging / name)
            (staging / 'training_config.json').write_text(json.dumps(saved['protocol']['config'], indent=2) + '\n')
            manifest = {'schema_version': 1, 'representative_seed': 42,
                        'selection': 'seed 42 fixed before repeat/confirmation scores; no best-seed selection',
                        'adapter_sha256': report['adapter_sha256'], 'model_source': source,
                        'training_protocol_sha256': saved['sha256'],
                        'files_sha256': {name: file_sha256(staging / name) for name in sorted(RELEASE_FILES)},
                        'base_weights_included': False, 'raw_dataset_included': False}
            (staging / 'release_manifest.json').write_text(json.dumps(
                {'sha256': fingerprint(manifest), 'manifest': manifest}, ensure_ascii=False, indent=2) + '\n')
            verify_release(staging)
            staging.rename(args.output)
    verify_adapter(args.output, source)
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.archive.parent) as temporary:
        staging_zip = Path(temporary) / 'release.zip'
        with zipfile.ZipFile(staging_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for name in sorted(RELEASE_FILES | {'release_manifest.json'}):
                info = zipfile.ZipInfo('sft_release_v2/' + name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, (args.output / name).read_bytes())
        if args.archive.exists():
            if file_sha256(args.archive) != file_sha256(staging_zip):
                raise RuntimeError('Archive already exists with different content; choose a new archive path')
        else:
            staging_zip.rename(args.archive)
    verification = {'directory': str(args.output), 'archive': str(args.archive),
                    'archive_sha256': file_sha256(args.archive), 'archive_bytes': args.archive.stat().st_size,
                    'adapter_sha256': report['adapter_sha256'], 'all_files_verified': True,
                    'base_weights_included': False, 'raw_dataset_included': False}
    Path('reports/sft_improvement_release_verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps(verification))


if __name__ == '__main__':
    main()
