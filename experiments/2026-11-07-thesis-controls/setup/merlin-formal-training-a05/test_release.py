import copy,json,tempfile,unittest
from pathlib import Path
from contract import ARMS,HEAD,ID,sha,validate_release

class ReleaseTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.r=Path(self.tmp.name);self.p=self.r/'full-smoke-gate.json'
  self.g=dict(status='passed',head=HEAD,formal_allowed=True,seed=42,failed_smokes=[],arms={},public_receipt_sha256={})
  for i,arm in enumerate(ARMS):
   loss=3.5+i;path='single' if arm=='n-reader-joint' else 'two_pass'
   self.g['arms'][arm]=dict(status='passed',train_steps=4,train_gpus=4,samples=20,judge_passes=1,judge_failed=0,self_distill_path=path,step1_loss=loss)
   for setup,stem,reports in [
      ('a02-training','smoke-'+arm+'-a02',{'completion.json':dict(status='passed',head=HEAD,exit_code=0),'training-gate.json':dict(status='passed',head=HEAD,arm=arm,train_steps=4,train_gpus=4,step1={'loss':loss}),arm+'-training-verification.json':dict(status='passed',metrics_rows=4)}),
      ('a03-smoke-eval','smoke-eval-'+arm+'-a03',{'completion.json':dict(status='passed',head=HEAD,exit_code=0),'evaluation-validation.json':dict(status='passed',samples=20,caption_count=20,self_distill_path=path),'processor-validation.json':dict(status='passed',original_parameters_equal=True)}),
      ('a04-smoke-judge','judge-'+arm+'-a04',{'completion.json':dict(status='passed',head=HEAD,exit_code=0),'judge-validation.json':dict(status='passed',head=HEAD,samples=20,passes=1)})]:
    for name,v in reports.items():
     p=self.r/'setup'/ID/setup/'jobs'/stem/'worker'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v));self.g['public_receipt_sha256'][str(p)]=sha(p)
  self.c=dict(root=str(self.r),arm=ARMS[0],full_smoke_gate=str(self.p),step1_anchor=dict(row={'loss':3.5},keys=['loss'],tolerance=1e-4))
 def check(self):
  self.p.write_text(json.dumps(self.g));self.c['full_smoke_gate_sha256']=sha(self.p);validate_release(self.c)
 def test_complete_three_arms_pass(self):self.check()
 def test_missing_other_arm_blocks_release(self):
  self.g['arms'].pop(ARMS[-1])
  with self.assertRaises(AssertionError):self.check()
 def test_failed_smoke_blocks_release(self):
  self.g['failed_smokes']=[ARMS[-1]]
  with self.assertRaises(AssertionError):self.check()
 def test_wrong_formal_anchor_rejected(self):
  self.c['step1_anchor']['row']['loss']=12.3577
  with self.assertRaises(AssertionError):self.check()
 def test_changed_receipt_rejected(self):
  Path(next(iter(self.g['public_receipt_sha256']))).write_text('{}')
  with self.assertRaises(AssertionError):self.check()
 def test_missing_judge_dependency_rejected(self):
  name=next(p for p in self.g['public_receipt_sha256'] if p.endswith('judge-validation.json'));self.g['public_receipt_sha256'].pop(name)
  with self.assertRaises(AssertionError):self.check()
 def test_wrong_joint_path_rejected(self):
  self.g['arms']['n-reader-joint']['self_distill_path']='two_pass'
  with self.assertRaises(AssertionError):self.check()
 def test_nonfinite_own_anchor_rejected(self):
  self.g['arms'][ARMS[0]]['step1_loss']=float('nan')
  with self.assertRaises(AssertionError):self.check()

if __name__=='__main__':unittest.main()
