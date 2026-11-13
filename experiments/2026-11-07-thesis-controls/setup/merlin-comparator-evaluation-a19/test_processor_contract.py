import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from processor_contract import REQUIRED, validate


class ProcessorContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        raw = dict(image_processor_type='RawImageProcessor', patch_size=14)
        values = {'preprocessor_config.json': raw,
                  'processor_config.json': dict(processor_class='VLMProcessor', image_processor=raw)}
        self.manifest = dict(files=[])
        for name in sorted(REQUIRED):
            data = json.dumps(values.get(name, {}), sort_keys=True).encode()
            (self.root / name).write_bytes(data)
            self.manifest['files'].append(dict(name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))

    def test_original_sidecars_accepted(self):
        self.assertTrue(validate(self.manifest, self.root)['original_parameters_equal'])

    def test_original_external_processor_without_raw_sidecar_accepted(self):
        self.manifest['files'] = [x for x in self.manifest['files'] if x['name'] != 'preprocessor_config.json']
        data = json.dumps(dict(processor_class='VLMProcessor', image_processor=dict(image_processor_type='Siglip2ImageProcessor'))).encode()
        (self.root / 'processor_config.json').write_bytes(data)
        item = next(x for x in self.manifest['files'] if x['name'] == 'processor_config.json')
        item.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        self.assertTrue(validate(self.manifest, self.root)['external_encoder'])

    def test_missing_raw_processor_sidecar_rejected(self):
        self.manifest['files'] = [x for x in self.manifest['files'] if x['name'] != 'preprocessor_config.json']
        with self.assertRaises(AssertionError):
            validate(self.manifest, self.root)

    def test_tampered_processor_bytes_rejected(self):
        (self.root / 'preprocessor_config.json').write_text('{}')
        with self.assertRaises(AssertionError):
            validate(self.manifest, self.root)

    def test_different_parameters_rejected_even_with_valid_sha(self):
        data = json.dumps(dict(image_processor_type='RawImageProcessor', patch_size=16)).encode()
        (self.root / 'preprocessor_config.json').write_bytes(data)
        item = next(x for x in self.manifest['files'] if x['name'] == 'preprocessor_config.json')
        item.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        with self.assertRaises(AssertionError):
            validate(self.manifest, self.root)


if __name__ == '__main__':
    unittest.main()
