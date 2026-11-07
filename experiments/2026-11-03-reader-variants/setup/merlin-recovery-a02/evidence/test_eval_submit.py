import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import eval_submit as submit

class SubmissionChecks(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.setup = self.root / 'setup/e/a01'
        (self.setup / 'configs').mkdir(parents=True)
        (self.setup / 'manifests').mkdir()
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        (self.repo / 'uv.lock').write_text('lock')
        self.shared = self.root / 'shared'
        self.shared.mkdir()
        (self.setup / 'all-inputs.json').write_text('{}')
        self.stage = self.root / 'stage.json'
        self.stage.write_text(json.dumps(dict(status='passed', exit_code=0, head='stage-head')))
        (self.shared / 'completion.json').write_text(json.dumps(dict(status='passed', full_sha256_verified=True, manifest_sha256=submit.sha(self.setup / 'all-inputs.json'), files=15765, bytes=585613985799)))
        self.cfg = dict(kind='smoke-eval-recovery', pr=89, head=submit.APPROVED[89], arm='n-selfdistill-own', smoke_arms=submit.ARMS[89], gpus=1, cpus=8, timeout_seconds=14300, repo=str(self.repo), root=str(self.root), experiment='e', sources={'all-inputs.json': submit.sha(self.setup / 'all-inputs.json')}, stage_completion=str(self.stage), stage_completion_sha256=submit.sha(self.stage), stage_head='stage-head', shared_root=str(self.shared), shared_receipt_sha256=submit.sha(self.shared / 'completion.json'), control=str(self.setup / 'jobs/smoke-a01'), campaign_root=str(self.root / 'runs/e-smoke-a01'))
        self.proof = self.root / 'smoke-proof.json'
        self.proof.write_text('{}')
        self.gate = self.root / 'smoke-gate.json'
        self.gate.write_text(json.dumps(dict(schema=3, head=submit.APPROVED[89], formal_allowed=True, eligible_arms=['n-selfdistill-own'], bindings=[dict(path=str(self.proof), sha256=submit.sha(self.proof))])))
        self.cfg.update(tqdm_disable=1, recovery_approval_id=6635535334, smoke_gate=str(self.gate), smoke_gate_sha256=submit.sha(self.gate), step1_anchor=dict(row={'loss': 1}, keys=['loss'], tolerance=0.0001))
        self.prior = self.root / 'prior.json'
        self.prior.write_text(json.dumps(dict(status='failed', exit_code=2, head=submit.CODE[89]['scientific_base'])))
        self.cfg.update(scientific_base=submit.CODE[89]['scientific_base'], metrics_approval_id=submit.CODE[89]['approval_id'], public_metrics=1, code_sources=submit.CODE[89]['runtime_sources'], previous_completion=str(self.prior), previous_completion_sha256=submit.sha(self.prior))
        self.config = self.setup / 'configs/smoke-a01.json'
        self.save()
        manifest = dict(jobDefVersion=dict(resource=dict(arnoldConfig=dict(roles=[dict(num=1, gpu=1, gpuv='H100-SXM-80GB', cpu=8, memory=128000)]))), jobRunParams=dict(entrypointFullScript='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 14400s /usr/bin/python3 ' + str(self.setup / 'eval_worker.py') + ' ' + str(self.config) + '\n'))
        (self.setup / 'manifests/smoke-a01.yaml').write_text(json.dumps(manifest))
        self.addCleanup(patch.stopall)
        patch('recovery_contract.accept', return_value={'status': 'accepted-posthoc'}).start()
        realsha = submit.sha
        patch.object(submit, 'sha', side_effect=lambda p: submit.CODE[89]['runtime_sources'][str(Path(p).relative_to(self.repo))] if Path(p).is_relative_to(self.repo) and str(Path(p).relative_to(self.repo)) in submit.CODE[89]['runtime_sources'] else '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560' if Path(p) == self.repo / 'uv.lock' else realsha(p)).start()
        patch.object(submit.subprocess, 'check_output', side_effect=lambda cmd, **kw: submit.APPROVED[89] + '\n' if 'rev-parse' in cmd else '').start()
        self.native = patch.object(submit.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='https://x/development/instance/jobs/0123456789abcdef', stderr='')).start()

    def save(self):
        self.config.write_text(json.dumps(self.cfg))

    def test_one_shot(self):
        result = submit.submit(self.config)
        self.assertEqual(result['job_id'], '0123456789abcdef')
        with self.assertRaises(AssertionError):
            submit.submit(self.config)
        self.assertEqual(self.native.call_count, 1)

    def test_unknown_is_consumed(self):
        self.native.return_value = SimpleNamespace(returncode=1, stdout='', stderr='synthetic')
        with self.assertRaises(RuntimeError):
            submit.submit(self.config)
        with self.assertRaises(AssertionError):
            submit.submit(self.config)
        self.assertTrue((Path(self.cfg['control']) / 'submission-unknown.json').exists())
        self.assertEqual(self.native.call_count, 1)

    def test_wrong_head(self):
        self.cfg['head'] = 'bad'
        self.save()
        with self.assertRaises(AssertionError):
            submit.validate(self.config)
        self.native.assert_not_called()

    def test_reject_previous_cpu_shape(self):
        self.cfg['cpus'] = 16
        self.save()
        with self.assertRaises(AssertionError): submit.validate(self.config)
        self.native.assert_not_called()

    def test_extra_arm(self):
        self.cfg['arm'] = 'extra'
        self.save()
        with self.assertRaises(AssertionError):
            submit.validate(self.config)
        self.native.assert_not_called()

    def test_resource_changed(self):
        self.cfg['gpus'] = 8
        self.save()
        with self.assertRaises(AssertionError):
            submit.validate(self.config)
        self.native.assert_not_called()

    def test_existing_formal(self):
        (Path(self.cfg['campaign_root']) / 'eval' / self.cfg['arm']).mkdir(parents=True)
        with self.assertRaises(AssertionError):
            submit.validate(self.config)
        self.native.assert_not_called()

    def test_stale_stage(self):
        self.stage.write_text('{}')
        with self.assertRaises(AssertionError):
            submit.validate(self.config)
        self.native.assert_not_called()

    def test_changed_source(self):
        (self.setup / 'all-inputs.json').write_text('changed')
        with self.assertRaises(AssertionError):
            submit.validate(self.config)
        self.native.assert_not_called()
if __name__ == '__main__':
    unittest.main()
