import json
import tempfile
import unittest
from pathlib import Path

from codealign.evaluation import file_sha256, fingerprint
from codealign.sft_artifacts import RELEASE_FILES, verify_release


class ArtifactIntegrityTests(unittest.TestCase):
    def make_release(self, directory, unsafe=False):
        for name in RELEASE_FILES:
            (directory / name).write_text(name)
        files = {name: file_sha256(directory / name) for name in RELEASE_FILES}
        if unsafe:
            files['../outside'] = 'unknown'
        manifest = {'files_sha256': files}
        (directory / 'release_manifest.json').write_text(json.dumps({'sha256': fingerprint(manifest), 'manifest': manifest}))

    def test_all_files_verified_and_tampering_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_release(root)
            verify_release(root)
            (root / 'adapters.safetensors').write_text('changed')
            with self.assertRaises(ValueError):
                verify_release(root)

    def test_unsafe_filename_is_rejected_before_reading(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_release(root, unsafe=True)
            with self.assertRaisesRegex(ValueError, 'filenames'):
                verify_release(root)

    def test_manifest_body_tampering_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_release(root)
            path = root / 'release_manifest.json'
            saved = json.loads(path.read_text())
            saved['manifest']['extra'] = 'modified'
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                verify_release(root)
