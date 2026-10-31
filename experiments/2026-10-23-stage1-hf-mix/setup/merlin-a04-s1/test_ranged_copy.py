import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import input_cache
import ranged_copy as copy


class CopyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / 'cache'
        self.root.mkdir()

    def item(self, name='model', size=1031):
        data = bytes(i % 251 for i in range(size))
        source = self.base / ('source-' + name.replace('/', '-'))
        source.write_bytes(data)
        return dict(relative=name, source=str(source), bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest())

    def test_odd_chunks_empty_file_and_local_sha(self):
        files = [self.item('nested/model'), self.item('empty', 0), self.item('config', 31)]
        saved = copy.copy_files(self.root, files, workers=3, chunk_bytes=128)
        self.assertEqual(len(saved), 3)
        for row in saved:
            p = self.root / row['relative']
            self.assertEqual(p.read_bytes(), Path(row['source']).read_bytes())
            self.assertEqual(copy.stamp(p), row['stat'])
            self.assertEqual(p.stat().st_mode & 0o777, 0o444)
        self.assertFalse(list(self.root.rglob('*.partial-*')))

    def test_global_read_concurrency_is_bounded(self):
        files = [self.item(str(i), 2048) for i in range(4)]
        original, lock = copy._copy_range, threading.Lock()
        active, peak = 0, 0

        def observed(task):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(.004)
                return original(task)
            finally:
                with lock:
                    active -= 1
        with mock.patch.object(copy, '_copy_range', observed):
            copy.copy_files(self.root, files, workers=3, chunk_bytes=128)
        self.assertGreater(peak, 1)
        self.assertLessEqual(peak, 3)

    def test_bad_hash_never_publishes_any_file(self):
        files = [self.item('good'), self.item('bad')]
        files[1]['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            copy.copy_files(self.root, files, chunk_bytes=128)
        self.assertFalse((self.root / 'good').exists())
        self.assertFalse((self.root / 'bad').exists())
        self.assertEqual(len(list(self.root.glob('*.partial-*'))), 2)

    def test_disk_corruption_is_detected_after_copy(self):
        item = self.item()
        original = copy._verify

        def corrupt(record):
            with record['temp'].open('r+b') as f:
                f.write(b'bad')
            return original(record)
        with mock.patch.object(copy, '_verify', corrupt), self.assertRaisesRegex(ValueError, 'SHA256'):
            copy.copy_files(self.root, [item])
        self.assertFalse((self.root / 'model').exists())

    def test_source_change_preserving_mtime_is_detected(self):
        item = self.item()
        original = copy._verify

        def changed(record):
            src = record['source']
            before = src.stat()
            with src.open('r+b') as f:
                f.write(b'bad')
            os.utime(src, ns=(before.st_atime_ns, before.st_mtime_ns))
            return original(record)
        with mock.patch.object(copy, '_verify', changed), self.assertRaisesRegex(ValueError, 'source changed'):
            copy.copy_files(self.root, [item])
        self.assertFalse((self.root / 'model').exists())

    def test_interrupted_copy_preserves_partial_and_no_final(self):
        item = self.item()
        with mock.patch.object(copy, '_copy_range', side_effect=OSError('injected read failure')):
            with self.assertRaisesRegex(OSError, 'injected'):
                copy.copy_files(self.root, [item])
        self.assertFalse((self.root / 'model').exists())
        self.assertEqual(len(list(self.root.glob('*.partial-*'))), 1)

    def test_existing_file_is_not_overwritten(self):
        item = self.item()
        p = self.root / 'model'
        p.write_bytes(b'valid previous data')
        with self.assertRaises(FileExistsError):
            copy.copy_files(self.root, [item])
        self.assertEqual(p.read_bytes(), b'valid previous data')

    def test_publish_race_does_not_overwrite(self):
        item = self.item()
        original = copy._verify

        def raced(record):
            record['dest'].write_bytes(b'another writer')
            return original(record)
        with mock.patch.object(copy, '_verify', raced), self.assertRaises(FileExistsError):
            copy.copy_files(self.root, [item])
        self.assertEqual((self.root / 'model').read_bytes(), b'another writer')

    def test_unsafe_and_duplicate_destinations(self):
        item = self.item()
        for bad in ('../outside', '/absolute', '.'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                copy.copy_files(self.root, [dict(item, relative=bad)])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            copy.copy_files(self.root, [item, item])
        (self.root / 'escape').symlink_to(self.base, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'escapes'):
            copy.copy_files(self.root, [dict(item, relative='escape/outside')])

    def test_local_cache_reuse_and_change_detection(self):
        self.root.rmdir()
        files = [self.item()]
        manifest = self.base / 'manifest.json'
        manifest.write_text(json.dumps({'files': files}))
        mount = {'filesystems': [{'fstype': 'ext4', 'source': '/dev/local', 'target': '/tmp'}]}
        with mock.patch.object(input_cache, 'read_json_command', return_value=mount), \
             mock.patch.object(input_cache.shutil, 'disk_usage', return_value=mock.Mock(free=1 << 40)):
            ready = input_cache.stage_models(self.root, manifest)
        self.assertEqual(ready['status'], 'passed')
        with mock.patch.object(input_cache, 'copy_files', side_effect=AssertionError('must not copy again')):
            self.assertEqual(input_cache.stage_models(self.root, manifest), ready)
        p = self.root / 'model'
        p.chmod(0o600)
        p.write_bytes(b'changed')
        with self.assertRaisesRegex(AssertionError, 'modified'):
            input_cache.verify_models(self.root, manifest)

    def test_partial_cache_stays_fail_closed(self):
        manifest = self.base / 'manifest.json'
        manifest.write_text(json.dumps({'files': [self.item()]}))
        with self.assertRaisesRegex(AssertionError, 'partial model cache retained'):
            input_cache.stage_models(self.root, manifest)


if __name__ == '__main__':
    unittest.main()
