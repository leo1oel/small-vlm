import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import submit as submitter


class SubmitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'setup/experiment/a02'
        (self.root / 'configs').mkdir(parents=True)
        (self.root / 'manifests').mkdir()
        self.config = self.root / 'configs/stage.json'
        self.control = self.root / 'jobs/stage'
        self.cfg = dict(control=str(self.control),shared_root=str(self.root/'shared'),kind='train',gpus=4,cpus=32,timeout_seconds=57500,head='approved')
        self.config.write_text(json.dumps(self.cfg))
        self.manifest = self.root / 'manifests/stage.yaml'
        self.m = {'jobDefVersion':{'resource':{'arnoldConfig':{'roles':[dict(num=1,gpu=4,gpuv="H100-SXM-80GB",cpu=32,memory=512000)]}}},'jobRunParams':{'entrypointFullScript':'set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 57600s /usr/bin/python3 '+str(self.root/'worker.py')+' '+str(self.config)+'\n'}}
        self.manifest.write_text(json.dumps(self.m))
        self.freeze = patch.object(submitter,'gates')
        self.freeze.start(); self.addCleanup(self.freeze.stop)

    def test_success_exactly_once(self):
        with patch.object(submitter.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'/development/instance/jobs/0123456789abcdef','')) as run:
            r = submitter.submit(self.config)
            self.assertEqual(r['gpus'],4)
            with self.assertRaises(FileExistsError): submitter.submit(self.config)
            self.assertEqual(run.call_count,1)

    def test_unknown_never_replayed(self):
        with patch.object(submitter.subprocess,'run',return_value=subprocess.CompletedProcess([],1,'','opaque')) as run:
            with self.assertRaises(RuntimeError): submitter.submit(self.config)
            with self.assertRaises(FileExistsError): submitter.submit(self.config)
            self.assertEqual(run.call_count,1)
        self.assertTrue((self.control/'submission-unknown.json').exists())

    def test_timeout_never_replayed(self):
        with patch.object(submitter.subprocess,'run',side_effect=subprocess.TimeoutExpired('fixture',180)) as run:
            with self.assertRaises(RuntimeError): submitter.submit(self.config)
            with self.assertRaises(FileExistsError): submitter.submit(self.config)
            self.assertEqual(run.call_count,1)

    def test_gpu_request_rejected(self):
        self.m['jobDefVersion']['resource']['arnoldConfig']['roles'][0]['gpu']=8
        self.manifest.write_text(json.dumps(self.m))
        with patch.object(submitter.subprocess,'run') as run, self.assertRaises(AssertionError): submitter.submit(self.config)
        run.assert_not_called()

    def test_failed_preparation_gate_prevents_submission(self):
        self.freeze.stop()
        with patch.object(submitter,'gates',side_effect=AssertionError('stage not passed')), patch.object(submitter.subprocess,'run') as run, self.assertRaises(AssertionError): submitter.submit(self.config)
        run.assert_not_called()


class ActualGateTest(unittest.TestCase):
    def test_smoke_receipt_rejects_failure_false_gate_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);head='0c06930c2717cca10d9494822fbb57f97b1bcb8c'
            (p/'all-inputs.json').write_text('{}')
            stage=p/'stage.json';stage.write_text(json.dumps(dict(status='passed',exit_code=0,head=head)))
            shared=p/'shared';shared.mkdir();ready=shared/'completion.json';ready.write_text(json.dumps(dict(status='passed',full_sha256_verified=True,manifest_sha256=submitter.sha(p/'all-inputs.json'),files=15765,bytes=585613985799)))
            done=p/'done.json';done.write_text(json.dumps(dict(status='passed',exit_code=0,head=head)))
            score=p/'score.json';score.write_text('{}');gate=p/'gate.json'
            good=dict(status='passed',formal_allowed=True,head=head,train_arms=['x-route','n-selfdistill'],train_steps=4,train_gpus=4,scores=[dict(output=str(score),sha256=submitter.sha(score))]*3,self_distill_nll=dict(single=1.0,two_pass=2.0))
            gate.write_text(json.dumps(good))
            cfg=dict(pr=82,kind='train',head=head,repo=str(p/'repo'),sources={},stage_completion=str(stage),stage_completion_sha256=submitter.sha(stage),shared_root=str(shared),shared_receipt_sha256=submitter.sha(ready),arm='n-dist',smoke_completion=str(done),smoke_completion_sha256=submitter.sha(done),smoke_gate=str(gate),smoke_gate_sha256=submitter.sha(gate),campaign_root=str(p/'out'))
            with patch.object(submitter.subprocess,'check_output',side_effect=lambda a,**k: head if a[-1]=='HEAD' else ''):
                submitter.gates(cfg,p)
                for key,value in [('formal_allowed',False),('train_gpus',1),('train_steps',3)]:
                    gate.write_text(json.dumps(dict(good,**{key:value})));cfg['smoke_gate_sha256']=submitter.sha(gate)
                    with self.assertRaises(AssertionError):submitter.gates(cfg,p)
                gate.write_text(json.dumps(good));cfg['smoke_gate_sha256']=submitter.sha(gate)
                done.write_text(json.dumps(dict(status='failed',exit_code=2,head=head)));cfg['smoke_completion_sha256']=submitter.sha(done)
                with self.assertRaises(AssertionError):submitter.gates(cfg,p)
                done.write_text(json.dumps(dict(status='passed',exit_code=0,head=head)));cfg['smoke_completion_sha256']=submitter.sha(done)
                score.write_text('changed')
                with self.assertRaises(AssertionError):submitter.gates(cfg,p)


if __name__ == '__main__': unittest.main()
