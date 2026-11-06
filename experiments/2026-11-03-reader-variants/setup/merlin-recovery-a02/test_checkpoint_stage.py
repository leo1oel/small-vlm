import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import checkpoint_stage as c


class CheckpointCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name); self.src = self.base / 'source'; self.src.mkdir()
        self.file = self.src / 'model.safetensors'; self.file.write_bytes(b'checkpoint-byte-fixture' * 777)
        self.data = self.file.read_bytes()
        self.manifest = self.base / 'manifest.json'; self.target = self.base / 'cache'
        self.record = {'name': self.file.name, 'bytes': len(self.data), 'identity': c.stamp(self.file)[1:], 'sha256': hashlib.sha256(self.data).hexdigest()}
        self.save()
    def save(self):
        self.manifest.write_text(json.dumps({'checkpoint': str(self.src), 'files': [self.record]}))
    def test_copy_and_strict_reuse(self):
        result = c.stage(self.manifest, self.target, check_filesystem=False)
        self.assertTrue(result['full_sha256_verified'])
        self.assertEqual((self.target / self.file.name).read_bytes(), self.data)
        with patch.object(Path, 'open', wraps=Path.open) as opened:
            pass
        self.assertEqual(c.stage(self.manifest, self.target, check_filesystem=False), result)
    def test_corruption_refuses_publish(self):
        self.record['sha256'] = '0' * 64; self.save()
        with self.assertRaises(AssertionError): c.stage(self.manifest, self.target, check_filesystem=False)
        self.assertFalse((self.target / 'cache-complete.json').exists())
        self.assertFalse((self.target / self.file.name).exists())
        self.assertTrue((self.target / (self.file.name + '.partial')).exists())
    def test_incomplete_preserved(self):
        self.target.mkdir(); (self.target / 'retained.partial').write_bytes(b'partial')
        with self.assertRaises(AssertionError): c.stage(self.manifest, self.target, check_filesystem=False)
        self.assertEqual((self.target / 'retained.partial').read_bytes(), b'partial')
    def test_source_change_rejected(self):
        self.file.write_bytes(self.data + b'x')
        with self.assertRaises(AssertionError): c.stage(self.manifest, self.target, check_filesystem=False)
        self.assertFalse(self.target.exists())
    def test_same_size_local_tamper_rejected(self):
        c.stage(self.manifest, self.target, check_filesystem=False)
        p = self.target / self.file.name; p.chmod(0o600); p.write_bytes(b'x' * len(self.data))
        with self.assertRaises(AssertionError): c.stage(self.manifest, self.target, check_filesystem=False)
    def test_failure_retains_partial_without_completion(self):
        with patch.object(c, 'sha', side_effect=[c.sha(self.manifest), '0'*64]):
            with self.assertRaises(AssertionError): c.stage(self.manifest, self.target, check_filesystem=False)
        self.assertFalse((self.target/'cache-complete.json').exists())
        self.assertFalse((self.target/self.file.name).exists())


if __name__ == '__main__': unittest.main()
