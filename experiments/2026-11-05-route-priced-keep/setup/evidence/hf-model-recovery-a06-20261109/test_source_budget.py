"""Exercise the actual shared copy pool across multiple synthetic source files."""
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import hf_worker as worker
import ranged_copy
import model_recovery
from test_model_recovery import fixture


class SourceBudget(unittest.TestCase):
    def test_four_source_streams_total_across_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / 'cache'
            cache.mkdir()
            batch = []
            for index in range(12):
                source = root / f'source-{index}.bin'
                source.write_bytes(bytes([index]) * 8193)
                batch.append(dict(source=str(source), relative=f'f-{index}',
                                  bytes=source.stat().st_size, sha256=worker.file_sha(source),
                                  source_stat=worker.identity(source)))
            lock = threading.Lock()
            active = maximum = 0
            original = ranged_copy._copy_range
            def bounded(task):
                nonlocal active, maximum
                with lock:
                    active += 1
                    maximum = max(maximum, active)
                try:
                    time.sleep(.02)
                    return original(task)
                finally:
                    with lock:
                        active -= 1
            events = []
            with patch('hf_worker.local_disk', return_value={}), patch('ranged_copy._copy_range', bounded):
                dest = worker.stage_batch(cache, batch, lambda phase, **x: events.append(dict(phase=phase, **x)))
            self.assertEqual(maximum, 4)
            self.assertEqual(active, 0)
            self.assertTrue(all(e['read_workers'] == 4 for e in events if e['phase'] == 'copy'))
            self.assertEqual(len(json.loads((dest / 'complete.json').read_text())['files']), 12)
            for entry in batch:
                self.assertEqual(worker.file_sha(dest / entry['relative']), entry['sha256'])

    def test_wrong_budget_configuration_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _ = fixture(root)
            cfg['nas_streams'] = 8
            with self.assertRaises(AssertionError):
                model_recovery.validate(root, cfg)


if __name__ == '__main__':
    unittest.main()
