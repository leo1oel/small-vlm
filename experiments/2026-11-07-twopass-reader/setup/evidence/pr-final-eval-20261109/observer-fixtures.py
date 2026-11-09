"""CPU-only observer safety fixtures: no SSH, scheduler, credentials or real jobs."""
import base64
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import observe_closeout_current as m


class CloseoutObserverTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.group = 'posteval-a02'
        self.stem = 'eval-n-twopass-final-22667-a02'
        self.mapping = {self.group: ('package', [self.stem])}
        self.control = self.root / 'remote/jobs' / self.stem
        self.config = dict(head='a' * 40, experiment='fixture', kind='posttrain-eval',
                           arm='n-twopass', control=str(self.control))
        package = self.root / 'package'
        (package / 'configs').mkdir(parents=True)
        (package / 'manifests').mkdir()
        self.cfg = package / 'configs' / (self.stem + '.json')
        self.cfg.write_text(json.dumps(self.config))
        manifest = package / 'manifests' / (self.stem + '.yaml')
        manifest.write_text('{}\n')
        self.receipt = dict(job_id='0123456789abcdef', config_sha256=m.sha(self.cfg.read_bytes()),
                            manifest_sha256=m.sha(manifest.read_bytes()))
        self.record = dict(status='submitted', receipt=self.receipt, control=str(self.control),
                           native=dict(arnold_trial_status='queued'), completion=None)
        self.submission = self.root / 'submissions' / self.group / self.stem / 'submission.json'
        self.submission.parent.mkdir(parents=True)
        self.submission.write_text(json.dumps(self.record))
        (self.root / ('deployment-' + self.group + '.json')).write_text(
            json.dumps(dict(setup=str(self.control.parent.parent))))
        self.namespace = {'__name__': 'fixture'}
        exec(compile(m.REMOTE, '<remote observer fixture>', 'exec'), self.namespace)

    def discover(self, retired=None):
        return m.discover(self.root, 'fixture', 'a' * 40, self.mapping, retired or {})

    def test_nested_receipt_discovered_old_flat_controller_ignored(self):
        old = self.root / 'submissions/old-smoke/submission.json'
        old.parent.mkdir()
        old.write_text('not a current receipt')
        jobs = self.discover()
        self.assertEqual([job['job_id'] for job in jobs], [self.receipt['job_id']])
        self.assertEqual(jobs[0]['arm'], 'n-twopass')
        self.assertEqual(jobs[0]['group'], self.group)

    def test_unsubmitted_preparation_is_not_a_job(self):
        self.submission.unlink()
        self.assertEqual(self.discover(), [])

    def test_terminal_identity_is_retired(self):
        self.assertEqual(self.discover({self.receipt['job_id']: {'status': 'passed'}}), [])

    def test_changed_config_is_refused(self):
        self.cfg.write_text(json.dumps(dict(self.config, arm='different')))
        with self.assertRaises(AssertionError):
            self.discover()

    def test_unregistered_group_refused(self):
        with self.assertRaises(AssertionError):
            m.discover(self.root, 'fixture', 'a' * 40, {}, {})

    def test_stage_receipt_name_resolves_exact_config_stem(self):
        new_path = self.submission.parent.parent / 'n-twopass-rsep' / 'submission.json'
        new_path.parent.mkdir()
        self.submission.rename(new_path)
        registry = {self.group: ('package', {'n-twopass-rsep': self.stem})}
        jobs = m.discover(self.root, 'fixture', 'a' * 40, registry, {})
        self.assertEqual(jobs[0]['stem'], self.stem)
        self.assertEqual(jobs[0]['control'], str(self.control))

    def test_sma66_registry_has_only_prescribed_stage_arms(self):
        registry = m.current_registry('66', {})
        self.assertEqual(set(registry), {'training-a02', 'smoke-eval-a03', 'smoke-judge-a04',
                                         'formal-a05', 'comparator-a07'})
        self.assertEqual(set(registry['formal-a05'][1]),
                         {'n-twopass-rsep', 'n-reader-joint', 'n-none-twopass'})
        self.assertEqual(registry['formal-a05'][1]['n-reader-joint'], 'train-n-reader-joint-a05')
        self.assertEqual(set(registry['comparator-a07'][1]), {'n-reader-s42', 'n-none-s42', 'x-none-s42'})

    def test_sma65_registry_does_not_include_sma66_stage_arms(self):
        self.assertEqual(m.current_registry('65', self.mapping), self.mapping)

    def test_training_public_files_are_collected_without_native_after_completion(self):
        job = dict(self.discover()[0], kind='train', arm='n-reader-joint')
        work = self.control / 'worker'
        work.mkdir(parents=True)
        (work / 'completion.json').write_text('{"status":"passed","exit_code":0}')
        name = 'train-n-reader-joint-metrics.jsonl'
        (work / name).write_text('{"step":1,"loss":3.5}\n')
        def forbidden(*args, **kwargs):
            raise AssertionError('native query after completion')
        row = self.namespace['observe'](job, forbidden)
        self.assertIn(name, row['files'])
        self.assertNotIn('train-n-reader-joint.private.log', row['files'])
        self.assertIsNone(row['native'])

    def test_worker_completion_suppresses_native_query(self):
        job = self.discover()[0]
        work = self.control / 'worker'
        work.mkdir(parents=True)
        (work / 'completion.json').write_text(json.dumps(dict(status='passed', exit_code=0)))
        def forbidden(*args, **kwargs):
            raise AssertionError('native query after terminal')
        row = self.namespace['observe'](job, forbidden)
        self.assertIsNone(row['native'])
        self.assertIn('completion.json', row['files'])

    def test_posteval_worker_staging_names_are_public_and_sha_verified(self):
        job = self.discover()[0]
        work = self.control / 'worker'
        work.mkdir(parents=True)
        (work / 'completion.json').write_text('{"status":"passed","exit_code":0}')
        expected = {}
        for prefix in ('models-eval-inputs', 'scores-inputs'):
            expected[prefix + '.log'] = b'{"copied_bytes":1024,"total_bytes":2048}\n'
            expected[prefix + '-cache.json'] = b'{"status":"passed","bytes":2048}\n'
        for name, raw in expected.items():
            (work / name).write_bytes(raw)
        (work / 'tier-a-scores.private.log').write_text('must remain unread')
        def forbidden(*args, **kwargs):
            raise AssertionError('native query after terminal')
        row = self.namespace['observe'](job, forbidden)
        self.assertTrue(set(expected).issubset(row['files']))
        self.assertNotIn('tier-a-scores.private.log', row['files'])
        directory = self.root / 'received-staging'
        directory.mkdir()
        _, identities = m.decode_files(row['files'], directory)
        for name, raw in expected.items():
            self.assertEqual((directory / name).read_bytes(), raw)
            self.assertEqual(identities[name], dict(bytes=len(raw), sha256=m.sha(raw)))

    def test_wandb_public_readback_only_and_no_native_after_completion(self):
        job = dict(self.discover()[0], kind='wandb-upload', arm='completed-formals',
                   head='16c9545e2cf2d8aaddb06c108df1efe47bf97608')
        work = self.control/'worker'; work.mkdir(parents=True)
        (work/'completion.json').write_text('{"status":"passed","exit_code":0}')
        (work/'upload-validation.json').write_text('{"status":"passed"}')
        (work/'n-twopass-wandb-readback.json').write_text('{"status":"passed"}')
        (work/'wandb-upload.private.log').write_text('must remain unread')
        (work/'run-7doy3ddl.wandb').write_bytes(b'opaque binary must remain unread')
        def forbidden(*args, **kwargs):
            raise AssertionError('native query after terminal')
        row = self.namespace['observe'](job, forbidden)
        self.assertIn('upload-validation.json', row['files'])
        self.assertIn('n-twopass-wandb-readback.json', row['files'])
        self.assertNotIn('wandb-upload.private.log', row['files'])
        self.assertNotIn('run-7doy3ddl.wandb', row['files'])
        self.assertIsNone(row['native'])

    def test_wandb_scope_rejects_other_experiment_or_arm(self):
        for arm, head in [('n-reader-joint', '16c9545e2cf2d8aaddb06c108df1efe47bf97608'),
                          ('completed-formals', 'wrong')]:
            job = dict(self.discover()[0], kind='wandb-upload', arm=arm, head=head)
            with self.assertRaises(AssertionError):
                self.namespace['observe'](job, lambda *args: self.fail('native query'))

    def test_submission_terminal_suppresses_native_query(self):
        job = dict(self.discover()[0], known_terminal=True)
        def forbidden(*args, **kwargs):
            raise AssertionError('native query after known terminal')
        self.assertIsNone(self.namespace['observe'](job, forbidden)['native'])

    def test_native_meta_string_is_sanitized_and_flags_precede_id(self):
        job = self.discover()[0]
        calls = []
        def query(argv, **kwargs):
            calls.append(argv)
            meta = json.dumps(dict(arnold_trial_status='running', arnold_trial_id='123', unused='excluded'))
            return SimpleNamespace(returncode=0, stdout='  ' + json.dumps(
                dict(job_run=dict(status=8, meta=meta, ignored='excluded'))) + '\ntrailing CLI text')
        row = self.namespace['observe'](job, query)
        self.assertEqual(calls, [['/usr/local/bin/mlx', 'job', 'get', '--output', 'json', job['job_id']]])
        self.assertEqual(row['native'], dict(status=8, arnold_trial_status='running', arnold_trial_id='123'))

    def test_corrupt_public_transfer_is_rejected_before_publication(self):
        directory = self.root / 'received'
        directory.mkdir()
        raw = b'{"status":"passed"}\n'
        payload = dict(bytes=len(raw), sha256='0' * 64, base64=base64.b64encode(raw).decode())
        with self.assertRaises(AssertionError):
            m.decode_files({'completion.json': payload}, directory)
        self.assertEqual(list(directory.iterdir()), [])

    def test_partial_public_jsonl_is_explicit_and_preserved(self):
        directory = self.root / 'received'
        directory.mkdir()
        raw = b'{"event":"start"}\n{"event":'
        payload = dict(bytes=len(raw), sha256=m.sha(raw), base64=base64.b64encode(raw).decode())
        parsed, identities = m.decode_files({'phases.jsonl': payload}, directory)
        self.assertEqual(parsed['phases.jsonl'], [dict(event='start')])
        self.assertEqual(identities['phases.jsonl']['incomplete_tail_bytes'], 9)
        self.assertEqual((directory / 'phases.jsonl').read_bytes(), raw)


if __name__ == '__main__':
    unittest.main()
