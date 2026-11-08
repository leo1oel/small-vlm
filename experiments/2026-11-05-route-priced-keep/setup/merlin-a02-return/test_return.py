import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from checkpoint_stage import stage
from contract import FILES, ID, STEPS
from ranged_copy import stamp
from upload_from_cache import verify_return


class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.c = {'run_name': 'x-route-priced-l009-s42'}
        self.cache = {}
        self.record = dict(runner='seed', experiment=ID,
                           run=self.c['run_name'], checkpoints={})
        for step in STEPS:
            files = [dict(name=n, bytes=10, sha256='a' * 64) for n in FILES]
            self.cache[str(step)] = dict(files=files)
            self.record['checkpoints']['checkpoint-' + str(step)] = dict(
                optimizer=False, files={f['name']: dict(
                    bytes=f['bytes'], sha256=f['sha256'],
                    blob='yiming/small-vlm/runs/seed/' + ID + '/' +
                    self.c['run_name'] + '/checkpoint-' + str(step) + '/' + f['name'])
                    for f in files})

    def test_all_five_without_optimizer(self):
        verify_return(self.record, self.cache, self.c)

    def test_sha_mismatch_rejected(self):
        self.record['checkpoints']['checkpoint-22667']['files']['model.safetensors']['sha256'] = 'b' * 64
        with self.assertRaises(AssertionError):
            verify_return(self.record, self.cache, self.c)

    def test_missing_step_rejected(self):
        del self.record['checkpoints']['checkpoint-2500']
        with self.assertRaises(AssertionError):
            verify_return(self.record, self.cache, self.c)

    def test_optimizer_rejected(self):
        self.record['checkpoints']['checkpoint-1000']['optimizer'] = True
        with self.assertRaises(AssertionError):
            verify_return(self.record, self.cache, self.c)

    def test_wrong_arm_destination_rejected(self):
        f = self.record['checkpoints']['checkpoint-1000']['files']['config.json']
        f['blob'] = f['blob'].replace('x-route-priced-l009-s42', 'x-route-priced-l015-s42')
        with self.assertRaises(AssertionError):
            verify_return(self.record, self.cache, self.c)

    def test_stage_sha_and_strict_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root / 'source'; src.mkdir()
            records = []
            for name in sorted(FILES):
                p = src / name; p.write_bytes(('fixture-' + name).encode())
                records.append(dict(name=name, bytes=p.stat().st_size,
                                    identity=stamp(p)[1:], sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(checkpoint=str(src), files=records)))
            local = root / 'cache'
            ready = stage(manifest, local, check_filesystem=False)
            self.assertTrue(ready['full_sha256_verified'])
            self.assertEqual(ready, stage(manifest, local, check_filesystem=False))
            p = local / 'model.safetensors'; p.chmod(0o644); p.write_bytes(b'corrupt')
            with self.assertRaises(AssertionError):
                stage(manifest, local, check_filesystem=False)

    def test_partial_cache_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root / 'model.safetensors'; src.write_bytes(b'fixture')
            manifest = root / 'manifest.json'; manifest.write_text(json.dumps(dict(
                checkpoint=str(root), files=[dict(name=src.name, bytes=7, identity=stamp(src)[1:])])) )
            local = root / 'cache'; local.mkdir()
            with self.assertRaises(AssertionError):
                stage(manifest, local, check_filesystem=False)


if __name__ == '__main__':
    unittest.main()
