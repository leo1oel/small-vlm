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
        self.cfg = dict(control=str(self.control),shared_root=str(self.root/'shared'),kind='prepare-shared',gpus=4,cpus=32,timeout_seconds=25100,head='approved')
        self.config.write_text(json.dumps(self.cfg))
        self.manifest = self.root / 'manifests/stage.yaml'
        self.m = {'jobDefVersion':{'resource':{'arnoldConfig':{'roles':[dict(num=1,gpu=4,gpuv="H100-SXM-80GB",cpu=32,memory=512000)]}}},'jobRunParams':{'entrypointFullScript':'set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 25200s /usr/bin/python3 '+str(self.root/'worker.py')+' '+str(self.config)+'\n'}}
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


if __name__ == '__main__': unittest.main()
