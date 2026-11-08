import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

import resume_worker as worker


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        self.source.write_bytes(bytes(range(256)) * 100)
        self.local = self.root / 'local'
        self.output = self.root / 'output'
        self.entry = dict(source=str(self.source), relative='arm/checkpoint-1000/optimizer.pt',
                          bytes=self.source.stat().st_size, source_stat=worker.identity(self.source))

    def tearDown(self):
        self.temp.cleanup()

    def package(self, update=lambda *args: None):
        return worker.compress_one(self.entry, self.local, self.output, update)

    def test_exact_roundtrip_and_persistent_sha(self):
        result = self.package()
        self.assertEqual(gzip.decompress(Path(result['archive']).read_bytes()), self.source.read_bytes())
        self.assertEqual(result['source_sha256'], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(worker.hash_file(result['archive']), (result['archive_bytes'], result['archive_sha256']))
        self.assertTrue(result['persistent_full_sha_verified'])
        self.assertEqual(json.loads(Path(result['archive'] + '.json').read_text()), result)

    def test_empty_file(self):
        self.source.write_bytes(b'')
        self.entry.update(bytes=0, source_stat=worker.identity(self.source))
        self.assertEqual(self.package()['restore']['restored_bytes'], 0)

    def test_device_only_difference(self):
        self.entry['source_stat'][0] += 100
        self.assertTrue(self.package()['persistent_full_sha_verified'])

    def test_each_other_metadata_field_rejected(self):
        for i in range(1, 6):
            with self.subTest(field=i):
                expected = self.entry['source_stat'].copy()
                expected[i] += 1
                with self.assertRaises(AssertionError):
                    worker.check_source(expected, worker.identity(self.source))

    def test_incompressible_roundtrip(self):
        self.source.write_bytes(os.urandom(100000))
        self.entry.update(bytes=100000, source_stat=worker.identity(self.source))
        self.assertEqual(self.package()['source_bytes'], 100000)

    def test_source_change_during_read_is_not_published(self):
        def mutate(*args):
            os.utime(self.source, ns=(1, 2))
        with self.assertRaises(AssertionError):
            self.package(mutate)
        self.assertFalse(list(self.output.rglob('*.gz')))
        self.assertTrue(list(self.local.rglob('*.partial')))

    def test_wrong_bytes_rejected(self):
        self.entry['bytes'] += 1
        with self.assertRaises(AssertionError):
            self.package()

    def test_corrupt_archive_rejected(self):
        result = self.package()
        p = Path(result['archive'])
        p.write_bytes(p.read_bytes()[:12])
        with self.assertRaises((EOFError, gzip.BadGzipFile, AssertionError)):
            worker.verify_gzip(p, result['source_bytes'], result['source_sha256'])

    def test_wrong_restored_hash_rejected(self):
        result = self.package()
        with self.assertRaises(AssertionError):
            worker.verify_gzip(result['archive'], result['source_bytes'], '0' * 64)

    def test_local_partial_preserved(self):
        p = self.local / (self.entry['relative'] + '.gz.partial')
        p.parent.mkdir(parents=True)
        p.write_bytes(b'original-partial')
        with self.assertRaises(AssertionError):
            self.package()
        self.assertEqual(p.read_bytes(), b'original-partial')

    def test_persistent_partial_preserved(self):
        p = self.output / (self.entry['relative'] + '.gz.partial')
        p.parent.mkdir(parents=True)
        p.write_bytes(b'original-partial')
        with self.assertRaises(AssertionError):
            self.package()
        self.assertEqual(p.read_bytes(), b'original-partial')

    def test_existing_publication_not_replayed(self):
        self.package()
        with self.assertRaises(AssertionError):
            self.package()

    def test_relative_path_guards(self):
        for value in ['/absolute', '../outside', 'arm/../outside', '.', 'x.private.log']:
            with self.subTest(value=value), self.assertRaises(AssertionError):
                worker.safe_relative(value)

    def test_source_symlink_refused(self):
        p = self.root / 'link'
        p.symlink_to(self.source)
        self.entry['source'] = str(p)
        with self.assertRaises(AssertionError):
            self.package()

    def test_read_stream_concurrency_is_bounded(self):
        lock = threading.Lock()
        count = {'active': 0, 'peak': 0}
        def fake(entry, local, output, update):
            with lock:
                count['active'] += 1
                count['peak'] = max(count['peak'], count['active'])
            time.sleep(.015)
            with lock:
                count['active'] -= 1
            return entry
        self.assertEqual(worker.run_bounded(list(range(31)), self.local, self.output, None, fake), list(range(31)))
        self.assertLessEqual(count['peak'], 4)
        self.assertEqual(worker.STREAMS, 4)
        self.assertGreater(count['peak'], 1)


if __name__ == '__main__':
    unittest.main()
