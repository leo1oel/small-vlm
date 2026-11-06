import copy,json,tempfile,unittest
from pathlib import Path
from warmup_contract import validate_relaunch,sha
class Contract(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
  self.original={'pr':93,'arm':'n-reader','head':'approved','campaign_root':'/run/original','control':'/old/control','sources':{},'step1_anchor':{'row':{'loss':1}},'gpus':4,'cpus':32,'public_metrics':1,'tqdm_disable':1}
  (self.p/'old.json').write_text(json.dumps(self.original));(self.p/'completion.json').write_text(json.dumps({'head':'approved','status':'failed','exit_code':2}));(self.p/'stop.json').write_text(json.dumps({'rule':'reader-grad-spike','values':{'step':200}}));(self.p/'owner-authorization.json').write_text(json.dumps({'arms':['n-reader'],'reader_guard_warmup_steps':680,'seed':42,'from_scratch':True,'nonfinite_from_step':1}))
  self.c=dict(self.original,control=str(self.p/'jobs/train-n-reader-r03'),campaign_root='/run/original-warmup-r03',reader_guard_warmup_steps=680,original_config=str(self.p/'old.json'),original_config_sha256=sha(self.p/'old.json'),prior_formal_completion=str(self.p/'completion.json'),prior_formal_completion_sha256=sha(self.p/'completion.json'),prior_formal_stop=str(self.p/'stop.json'),prior_formal_stop_sha256=sha(self.p/'stop.json'))
 def test_bound_relaunch(self):self.assertTrue(validate_relaunch(self.c,self.p))
 def test_original_config_change_rejected(self):
  self.c['gpus']=8
  with self.assertRaises(AssertionError):validate_relaunch(self.c,self.p)
 def test_other_arm_rejected(self):
  self.c['arm']='n-reader-sep'
  with self.assertRaises(AssertionError):validate_relaunch(self.c,self.p)
 def test_active_predecessor_rejected(self):
  p=self.p/'completion.json';p.write_text(json.dumps({'head':'approved','status':'running','exit_code':None}));self.c['prior_formal_completion_sha256']=sha(p)
  with self.assertRaises(AssertionError):validate_relaunch(self.c,self.p)
 def test_consumed_output_namespace_rejected(self):
  self.c['campaign_root']='/run/original'
  with self.assertRaises(AssertionError):validate_relaunch(self.c,self.p)
 def test_changed_receipt_rejected(self):
  (self.p/'stop.json').write_text('{}')
  with self.assertRaises(AssertionError):validate_relaunch(self.c,self.p)
if __name__=='__main__':unittest.main()
