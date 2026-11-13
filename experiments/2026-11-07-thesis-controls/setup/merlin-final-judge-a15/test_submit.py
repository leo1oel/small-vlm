"""CPU-only fixtures. Never invokes an actual scheduler or credential helper."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import submit
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538'
class SubmissionTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.s=Path(self.t.name);self.c=self.s/'configs/judge-n-twopass-a01.json';self.c.parent.mkdir();(self.s/'manifests').mkdir()
  self.gpu=self.s/'gpu-completion.json';self.gpu.write_text(json.dumps(dict(status='passed',exit_code=0,head=HEAD)))
  self.val=self.s/'evaluation-validation.json';self.val.write_text(json.dumps(dict(status='passed',captions=300,self_distill_path='two_pass',files=[])))
  self.source=self.s/'worker.py';self.source.write_text('# fixture\n')
  self.cfg=dict(head=HEAD,kind='tier-a-judge',owner_comment=6759855593,arm='n-twopass-rsep-s42-twopass',gpus=0,passes=1,limit=0,repo=str(self.s/'code'),control=str(self.s/'jobs'/self.c.stem),eval_dir=str(self.s/'eval'),sources={'worker.py':submit.sha(self.source)},code_sources={},dependencies={str(self.gpu):submit.sha(self.gpu),str(self.val):submit.sha(self.val)},gpu_completion=str(self.gpu),evaluation_validation=str(self.val))
  self.m=self.s/'manifests'/(self.c.stem+'.yaml');self.manifest=dict(jobDefVersion=dict(resource=dict(arnoldConfig=dict(roles=[dict(num=1,gpu=0,cpu=4,memory=32000)]))),jobRunParams=dict(entrypointFullScript='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 43200s /usr/bin/python3 '+str(self.s/'worker.py')+' '+str(self.c)+'\n'))
 def validate(self):
  self.c.write_text(json.dumps(self.cfg));self.m.write_text(json.dumps(self.manifest))
  with patch.object(submit.subprocess,'check_output',side_effect=lambda a,**k:HEAD+'\n' if 'rev-parse' in a else ''),patch.object(submit.subprocess,'run',side_effect=AssertionError('scheduler forbidden in fixture')):
   return submit.validate(self.c)
 def test_correct_cpu_dependency(self):self.assertEqual(self.validate()[0]['gpus'],0)
 def test_rjoint_single_path_accepted(self):
  self.cfg['arm']='n-reader-joint-s42';d=json.loads(self.val.read_text());d['self_distill_path']='single';self.val.write_text(json.dumps(d));self.cfg['dependencies'][str(self.val)]=submit.sha(self.val)
  self.assertEqual(self.validate()[0]['arm'],'n-reader-joint-s42')
 def test_rjoint_wrong_path_rejected(self):
  self.cfg['arm']='n-reader-joint-s42'
  with self.assertRaises(AssertionError):self.validate()
 def test_completed_comparator_replay_rejected(self):
  self.cfg['arm']='n-selfdistill-own-s42-twopass'
  with self.assertRaises(AssertionError):self.validate()
 def test_foreign_evaluation_head_rejected(self):
  data=json.loads(self.gpu.read_text());data['head']='0'*40;self.gpu.write_text(json.dumps(data));self.cfg['dependencies'][str(self.gpu)]=submit.sha(self.gpu)
  with self.assertRaises(AssertionError):self.validate()
 def test_gpu_request_rejected(self):
  self.manifest['jobDefVersion']['resource']['arnoldConfig']['roles'][0]['gpu']=1
  with self.assertRaises(AssertionError):self.validate()
 def test_changed_dependency_rejected(self):
  self.gpu.write_text('{}')
  with self.assertRaises(AssertionError):self.validate()
 def test_changed_source_rejected(self):
  self.source.write_text('# changed\n')
  with self.assertRaises(AssertionError):self.validate()
 def test_replay_rejected(self):
  Path(self.cfg['control']).mkdir(parents=True)
  with self.assertRaises(AssertionError):self.validate()
 def test_existing_judge_rejected(self):
  (Path(self.cfg['eval_dir'])/'judge').mkdir(parents=True)
  with self.assertRaises(AssertionError):self.validate()
 def test_scope_rejected(self):
  self.cfg['passes']=2
  with self.assertRaises(AssertionError):self.validate()
if __name__=='__main__':unittest.main()
