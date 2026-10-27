"""Integrity checks for the portable local SFT adapter release."""

import json
from pathlib import Path

from codealign.evaluation import file_sha256, fingerprint


RELEASE_FILES = {'adapters.safetensors', 'adapter_config.json', 'training_protocol.json',
                 'training_config.json', 'training_report.json', 'MODEL_CARD.md',
                 'acceptance_summary.json', 'self_audit.json'}


def verify_release(directory):
    directory = Path(directory)
    saved = json.loads((directory / 'release_manifest.json').read_text())
    if fingerprint(saved['manifest']) != saved['sha256']:
        raise ValueError('Release manifest fingerprint mismatch')
    files = saved['manifest']['files_sha256']
    if set(files) != RELEASE_FILES:
        raise ValueError('Unexpected or unsafe release filenames')
    for name, expected in files.items():
        if file_sha256(directory / name) != expected:
            raise ValueError('Release file checksum mismatch: ' + name)
    return saved


def verify_adapter(directory, source):
    directory = Path(directory)
    if (directory / 'release_manifest.json').exists():
        verify_release(directory)
        protocol_path, report_path = directory / 'training_protocol.json', directory / 'training_report.json'
    else:
        protocol_path, report_path = directory / 'protocol.json', directory / 'report.json'
    saved = json.loads(protocol_path.read_text())
    report = json.loads(report_path.read_text())
    if (fingerprint(saved['protocol']) != saved['sha256'] or not report['complete']
            or report['protocol_sha256'] != saved['sha256']):
        raise ValueError('Adapter training protocol/report mismatch')
    if saved['protocol']['model_source'] != source:
        raise ValueError('Adapter expects a different pinned base model')
    if report['adapter_sha256'] != file_sha256(directory / 'adapters.safetensors'):
        raise ValueError('Adapter weight checksum mismatch')
    config = json.loads((directory / 'adapter_config.json').read_text())
    training = saved['protocol']['config']
    if (config['num_layers'] != training['num_layers'] or config['lora_parameters'] != training['lora_parameters']
            or config['model'] != source['local_dir']):
        raise ValueError('Adapter configuration differs from its training contract')
    model_path = Path(source['local_dir'])
    for name, expected in saved['protocol']['model_files_sha256'].items():
        if Path(name).name != name or file_sha256(model_path / name) != expected:
            raise ValueError('Base model/tokenizer checksum mismatch: ' + name)
    return saved, report
