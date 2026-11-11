import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import checkpoint_stage
import contract
import submit
from ranged_copy import stamp

PACKAGE = Path(__file__).resolve().parent


class PackageTests(unittest.TestCase):
    def config(self):
        return json.loads((PACKAGE/'configs/upload-completed-formals-a01.json').read_text())

    def test_closed_completed_formal_scope(self):
        config = self.config()
        contract.validate_shape(config)
        self.assertEqual(sum(json.loads((PACKAGE/r['manifest']).read_text())['files'][0]['bytes']
            for r in config['records']), 133707922)

    def test_new_arm_gpu_or_different_commit_rejected(self):
        changes = [{'gpus': 1}, {'head': 'wrong'}, {'cpus': 8}, {'timeout_seconds': 999999},
                   {'kind': 'train'}, {'runner': 'other'}, {'approval_id': 0}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(AssertionError):
                contract.validate_shape({**self.config(), **change})
        for change in [{'run_id': 'wrong'}, {'arm': 'unapproved'}, {'native_training_job': 'wrong'}]:
            config = self.config(); config['records'][0].update(change)
            with self.subTest(change=change), self.assertRaises((AssertionError, KeyError)):
                contract.validate_shape(config)

    def fixture(self, root):
        source = root/'source'; source.mkdir()
        data = source/'run-fixture.wandb'; data.write_bytes(b'opaque fixture\x00'*257)
        item = {'name': data.name, 'bytes': data.stat().st_size, 'identity': stamp(data)[1:]}
        manifest = root/'manifest.json'
        manifest.write_text(json.dumps({'checkpoint': str(source), 'files': [item]}))
        return data, manifest

    def test_opaque_record_uses_full_sha_and_strict_cache_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data, manifest = self.fixture(root); before = stamp(data)
            # The platform's actual local-disk capacity check remains enabled in workers.
            fake_disk = type('Disk', (), {'free': 64 << 30})()
            with patch.object(checkpoint_stage.shutil, 'disk_usage', return_value=fake_disk):
                ready = checkpoint_stage.stage(manifest, root/'cache', check_filesystem=False)
                self.assertEqual(ready['files'][0]['sha256'], hashlib.sha256(data.read_bytes()).hexdigest())
                self.assertEqual(checkpoint_stage.stage(manifest, root/'cache', check_filesystem=False), ready)
                local = root/'cache'/data.name; local.chmod(0o600)
                with self.assertRaises(AssertionError):
                    checkpoint_stage.stage(manifest, root/'cache', check_filesystem=False)
            self.assertEqual(stamp(data), before)

    def test_corruption_is_not_published_and_partial_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data, manifest = self.fixture(root)
            fake_disk = type('Disk', (), {'free': 64 << 30})()
            with patch.object(checkpoint_stage.shutil, 'disk_usage', return_value=fake_disk), \
                    patch.object(checkpoint_stage, 'sha', side_effect=lambda p: '0'*64):
                with self.assertRaises(AssertionError):
                    checkpoint_stage.stage(manifest, root/'cache', check_filesystem=False)
            self.assertTrue((root/'cache'/(data.name+'.partial')).exists())
            self.assertFalse((root/'cache'/'cache-complete.json').exists())
            self.assertFalse((root/'cache'/data.name).exists())

    def test_partial_cache_is_never_discarded_or_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); data, manifest = self.fixture(root)
            cache = root/'cache'; cache.mkdir(); partial = cache/'retained.partial'; partial.write_bytes(b'keep')
            with self.assertRaises(AssertionError):
                checkpoint_stage.stage(manifest, cache, check_filesystem=False)
            self.assertEqual(partial.read_bytes(), b'keep')


class SubmissionTests(unittest.TestCase):
    def fixture(self, root):
        config_path = root/'config.json'; config_path.write_text('{}')
        manifest = root/'manifest.json'; manifest.write_text('{}')
        config = {'control': str(root/'control'), 'head': contract.HEAD,
                  'arm': 'completed-formals', 'kind': 'wandb-upload'}
        return config_path, manifest, config

    def test_successful_native_submission_is_consumed_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); config_path, manifest, config = self.fixture(root)
            result = subprocess.CompletedProcess([], 0, '/development/instance/jobs/0123456789abcdef', '')
            with patch.object(submit, 'validate', return_value=(config, manifest)), \
                    patch.object(submit.subprocess, 'run', return_value=result) as cli, \
                    patch('builtins.print'):
                receipt = submit.submit(config_path)
                self.assertEqual(receipt['gpus'], 0)
                self.assertEqual(receipt['job_id'], '0123456789abcdef')
                with self.assertRaises(FileExistsError):
                    submit.submit(config_path)
                self.assertEqual(cli.call_count, 1)

    def test_ambiguous_submission_preserves_unknown_without_raw_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); config_path, manifest, config = self.fixture(root)
            result = subprocess.CompletedProcess([], 0, 'private-fixture-output', '')
            with patch.object(submit, 'validate', return_value=(config, manifest)), \
                    patch.object(submit.subprocess, 'run', return_value=result) as cli:
                with self.assertRaises(RuntimeError):
                    submit.submit(config_path)
                with self.assertRaises(FileExistsError):
                    submit.submit(config_path)
                self.assertEqual(cli.call_count, 1)
            public = (root/'control/submission-unknown.json').read_text()
            self.assertNotIn('private-fixture-output', public)
            self.assertIn('output_sha256', public)
            self.assertFalse((root/'control/submission.json').exists())

    def test_transport_timeout_never_replays_native_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); config_path, manifest, config = self.fixture(root)
            with patch.object(submit, 'validate', return_value=(config, manifest)), \
                    patch.object(submit.subprocess, 'run', side_effect=subprocess.TimeoutExpired('fixture', 180)) as cli:
                with self.assertRaises(RuntimeError):
                    submit.submit(config_path)
                with self.assertRaises(FileExistsError):
                    submit.submit(config_path)
                self.assertEqual(cli.call_count, 1)
            unknown = json.loads((root/'control/submission-unknown.json').read_text())
            self.assertEqual(unknown, {'error_class': 'TimeoutExpired'})

    def test_manifest_cannot_allocate_a_gpu(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'configs').mkdir(); (root/'manifests').mkdir()
            config_path = root/'configs'/(submit.STEM+'.json')
            config_path.write_text(json.dumps({'control': str(root/'jobs'/submit.STEM)}))
            (root/'manifests'/(submit.STEM+'.yaml')).write_text(json.dumps({
                'jobDefVersion': {'resource': {'arnoldConfig': {'roles': [
                    {'num': 1, 'gpu': 1, 'cpu': 4, 'memory': 64000}]}}}}))
            with patch.object(submit, 'SETUP', root), patch.object(submit, 'validate_identity'), \
                    patch.object(submit.subprocess, 'run') as cli:
                with self.assertRaises(AssertionError):
                    submit.validate(config_path)
                cli.assert_not_called()


if __name__ == '__main__':
    unittest.main()
