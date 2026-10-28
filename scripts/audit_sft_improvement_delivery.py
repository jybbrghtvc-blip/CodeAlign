"""Verify portable archive, real inference smoke, cache integrity and refusals."""

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codealign.evaluation import file_sha256, text_sha256
from codealign.sft_artifacts import RELEASE_FILES, verify_adapter, verify_release


def command(arguments, error=None):
    result = subprocess.run([sys.executable, *arguments], capture_output=True, text=True)
    if error:
        if result.returncode == 0 or error not in result.stderr:
            raise RuntimeError('Expected refusal did not occur')
    elif result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def main():
    release = Path('outputs/sft_release_v2')
    archive = Path('outputs/sft_release_v2.zip')
    source = json.loads(Path('configs/model_smoke.json').read_text())
    verify_adapter(release, source)
    archive_before = file_sha256(archive)
    weights_before = file_sha256(release / 'adapters.safetensors')
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        expected = {'sft_release_v2/' + name for name in RELEASE_FILES | {'release_manifest.json'}}
        with zipfile.ZipFile(archive) as zipped:
            if set(zipped.namelist()) != expected or zipped.testzip() is not None:
                raise RuntimeError('Archive contents or CRC check invalid')
            zipped.extractall(root)
        extracted = root / 'sft_release_v2'
        verify_release(extracted)
        verify_adapter(extracted, source)
        (extracted / 'adapter_config.json').write_text('{}')
        try:
            verify_release(extracted)
        except ValueError:
            pass
        else:
            raise RuntimeError('Tampered extracted file was accepted')
    command(['scripts/repair_with_sft.py', '--request', 'examples/sft_repair_request.json',
             '--adapter', 'adapters/edit_sft_coverage_C_42',
             '--output', 'outputs/sft_improvement_root_demo.json', '--verify'])
    demo_path = Path('outputs/sft_improvement_delivery_demo.json')
    arguments = ['scripts/repair_with_sft.py', '--request', 'examples/sft_repair_request.json',
                 '--adapter', str(release), '--output', str(demo_path), '--verify']
    cache = json.loads(command(arguments))
    # First invocation may generate; the second must reuse the verified artifact.
    if not json.loads(command(arguments))['cached']:
        raise RuntimeError('Repeated delivery inference did not reuse its verified cache')
    demo = json.loads(demo_path.read_text())
    if demo['status'] != 'pass' or len(demo['execution']['tests']) != 6 or any(
            r['status'] != 'pass' for r in demo['execution']['tests']):
        raise RuntimeError('Delivered adapter did not pass its six-check smoke')
    original = json.loads(Path('outputs/sft_improvement_root_demo.json').read_text())
    if demo['code'] != original['code']:
        raise RuntimeError('Packaged inference differs from frozen source adapter')
    demo_before = file_sha256(demo_path)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        bad_request = json.loads(Path('examples/sft_repair_request.json').read_text())
        bad_request['instruction'] += ' Different request.'
        request_path = root / 'request.json'
        request_path.write_text(json.dumps(bad_request))
        command(['scripts/repair_with_sft.py', '--request', str(request_path), '--adapter', str(release),
                 '--output', str(demo_path), '--verify'], 'Output belongs to a different')
        tampered = {**demo, 'status': 'fabricated'}
        tampered_path = root / 'tampered.json'
        tampered_path.write_text(json.dumps(tampered))
        command(['scripts/repair_with_sft.py', '--request', 'examples/sft_repair_request.json',
                 '--adapter', str(release), '--output', str(tampered_path), '--verify'], 'Output belongs to a different')
    if file_sha256(demo_path) != demo_before:
        raise RuntimeError('Rejected request changed the original inference output')
    command(['scripts/export_sft_improvement_release.py'])
    if file_sha256(archive) != archive_before or file_sha256(release / 'adapters.safetensors') != weights_before:
        raise RuntimeError('Repeated export changed the release bytes')
    report = {'delivery_checks_passed': True, 'loaded_from_release_adapter': True,
              'seen_training_demo_only_not_generalization': True,
              'demo_status': 'pass', 'demo_checks_passed': 6, 'demo_checks_total': 6,
              'same_code_as_identical_prompt_training_root_inference': True,
              'archive_crc_and_member_list_verified': True, 'extracted_all_file_hashes_verified': True,
              'tampered_extracted_file_rejected': True, 'changed_request_cache_rejected_without_modification': True,
              'tampered_cached_result_rejected': True, 'repeat_export_archive_bytes_identical': True,
              'adapter_sha256': weights_before, 'archive_sha256': archive_before,
              'demo_protocol_sha256': demo['protocol_sha256'], 'demo_code_sha256': text_sha256(demo['code']),
              'original_response_unchanged': True, 'post_generation_code_repairs': 0}
    Path('reports/sft_improvement_delivery_smoke.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
