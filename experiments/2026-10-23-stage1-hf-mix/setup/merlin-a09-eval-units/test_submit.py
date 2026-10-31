import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import submit as s
class SubmitTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.root=Path(self.t.name)/'setup';self.root.mkdir();(self.root/'configs').mkdir();(self.root/'manifests').mkdir();self.config=self.root/'configs/cap.json'
  self.c=dict(repo='/frozen',head='a'*40,control=str(self.root/'jobs/cap'),budget_ledger=str(self.root/'budget.json'),original_job='b'*16,pr=80,arm='n-dist',step=1000,part='milestone',components=['coco','recap','geometry','centroid'])
  self.config.write_text(json.dumps(self.c));self.man=self.root/'manifests/cap.yaml'
  self.m={'jobDefVersion':{'resource':{'arnoldConfig':{'roles':[dict(num=1,gpu=1,cpu=8,memory=128000,gpuv='H100-SXM-80GB')]}}},'jobRunParams':{'entrypointFullScript':'set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 9000s /usr/bin/python3 '+str(self.root/'worker.py')+' '+str(self.config)+'\n'}};self.man.write_text(json.dumps(self.m))
  self.gates=mock.patch.object(s,'validate');self.gates.start();self.addCleanup(self.gates.stop)
  self.git=mock.patch.object(s.subprocess,'check_output',side_effect=lambda args,**kw:'a'*40+'\n' if 'rev-parse' in args else '');self.git.start();self.addCleanup(self.git.stop)
 def test_submit_exactly_once_and_duplicate_refused(self):
  with mock.patch.object(s.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='https://ml.tiktok-row.net/development/instance/jobs/1234567890abcdef',stderr='')) as run:
   r=s.submit(self.config);self.assertEqual(r['job_id'],'1234567890abcdef')
   with self.assertRaises(AssertionError):s.submit(self.config)
   self.assertEqual(run.call_count,1)
 def test_unknown_outcome_keeps_reservation_and_blocks_replay(self):
  with mock.patch.object(s.subprocess,'run',side_effect=TimeoutError) as run:
   with self.assertRaises(RuntimeError):s.submit(self.config)
   with self.assertRaises(AssertionError):s.submit(self.config)
   self.assertEqual(run.call_count,1);self.assertTrue((self.root/'jobs/cap/submission-unknown.json').exists())
 def test_eight_gpu_cap_counts_unknown_slots(self):
  (self.root/'budget.json').write_text(json.dumps({'gpu_cap':8,'reservations':{str(i):{'state':'outcome-unknown'} for i in range(8)}}))
  with mock.patch.object(s.subprocess,'run') as run:
   with self.assertRaises(AssertionError):s.submit(self.config)
   run.assert_not_called()
 def test_wrong_resource_manifest_never_submits(self):
  self.m['jobDefVersion']['resource']['arnoldConfig']['roles'][0]['gpu']=2;self.man.write_text(json.dumps(self.m))
  with mock.patch.object(s.subprocess,'run') as run:
   with self.assertRaises(AssertionError):s.submit(self.config)
   run.assert_not_called()
 def test_ambiguous_id_never_replayed(self):
  with mock.patch.object(s.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='no job id',stderr='')) as run:
   with self.assertRaises(RuntimeError):s.submit(self.config)
   with self.assertRaises(AssertionError):s.submit(self.config)
   self.assertEqual(run.call_count,1)
if __name__=='__main__':unittest.main()
