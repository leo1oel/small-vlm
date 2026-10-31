import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import shared_cache as cache

MOUNT = {'target': '/', 'source': 'fixture', 'fstype': 'fixture'}


class SharedCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        source = self.base / 'source'
        source.write_bytes(bytes(range(256)) * 4096)
        self.manifest = self.base / 'manifest.json'
        self.manifest.write_text(json.dumps({'bytes':source.stat().st_size,'files':[{'relative':'data/sample.tar','source':str(source),'bytes':source.stat().st_size,'sha256':cache.sha(source)}]}))
        self.root = self.base / 'shared'
        self.mount = patch.object(cache, 'mount_identity', return_value=MOUNT)
        self.mount.start()
        self.addCleanup(self.mount.stop)

    def prepare(self):
        return cache.prepare(self.manifest, self.root, MOUNT, lambda r: None, reserve_bytes=0)

    def verify(self):
        return cache.verify(self.manifest, self.root, cache.sha(self.root / 'completion.json'), MOUNT)

    def test_full_sha_and_cross_host_reuse_without_copy(self):
        self.prepare()
        with patch.object(cache.socket, 'gethostname', return_value='another-worker'), patch.object(cache, 'copy_files', side_effect=AssertionError('GPU must not copy')):
            self.assertEqual(self.verify()['corpus_bytes_copied'], 0)
        self.assertEqual(cache.sha(self.base / 'source'), cache.sha(self.root / 'data/sample.tar'))

    def test_mutated_file_rejected(self):
        self.prepare()
        p = self.root / 'data/sample.tar'
        p.chmod(0o644)
        p.write_bytes(b'x' * p.stat().st_size)
        p.chmod(0o444)
        with self.assertRaises(AssertionError): self.verify()

    def test_partial_preserved_and_not_reused(self):
        self.root.mkdir()
        p = self.root / '.partial'; p.write_bytes(b'keep')
        with self.assertRaises(FileExistsError): self.prepare()
        self.assertEqual(p.read_bytes(), b'keep')
        self.assertFalse((self.root / 'completion.json').exists())

    def test_bad_sha_no_publish(self):
        d = json.loads(self.manifest.read_text()); d['files'][0]['sha256'] = '0' * 64
        self.manifest.write_text(json.dumps(d))
        with self.assertRaises(ValueError): self.prepare()
        self.assertFalse((self.root / 'completion.json').exists())
        self.assertFalse((self.root / 'data/sample.tar').exists())
        self.assertTrue(list(self.root.glob('data/.*partial*')))

    def test_wrong_mount_rejected(self):
        with self.assertRaises(ValueError): cache.prepare(self.manifest,self.root,dict(MOUNT,fstype='other'),lambda r:None,0)

    def test_wrong_receipt_rejected(self):
        self.prepare()
        with self.assertRaises(ValueError): cache.verify(self.manifest,self.root,'0'*64,MOUNT)

    def test_source_identity_changed_rejected(self):
        from ranged_copy import _copy_range
        def changed(task):
            result = _copy_range(task)
            task[0]['source'].touch()
            return result
        with patch('ranged_copy._copy_range', side_effect=changed), self.assertRaises(ValueError): self.prepare()
        self.assertFalse((self.root / 'completion.json').exists())

    def test_device_mapping_checked(self):
        self.prepare()
        original = cache.stamp
        def different_device(p):
            v = original(p)
            if Path(p).name == 'sample.tar': v[0] += 1
            return v
        with patch.object(cache, 'stamp', side_effect=different_device), self.assertRaises(AssertionError): self.verify()


if __name__ == '__main__': unittest.main()
