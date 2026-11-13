import json,tempfile,unittest
from pathlib import Path
from contract_eval import PATHS,ID,shape
from validate_cost import validate
class CostTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.p=Path(self.temp.name)/'cost.json';self.cps={n:str((Path(self.temp.name)/n).resolve()) for n,p in PATHS}
  self.d=dict(images=100,warmup=5,decode_tokens=32,sdpa_backend='math',dtype='bf16',gpu='CPU-fixture-only',arms={n:dict(checkpoint=self.cps[n],self_distill_path=p,images_timed=100,median_ms=dict(prefill=1.,decode_step=1.,score_forward=1.),parameters=dict(inference=1)) for n,p in PATHS})
 def run_check(self):self.p.write_text(json.dumps(self.d));return validate(self.p,self.cps)
 def test_exact_six_paths(self):self.assertEqual(len(self.run_check()['paths']),6)
 def test_incomplete_images_rejected(self):
  self.d['arms']['p+sep-two-pass']['images_timed']=99
  with self.assertRaises(AssertionError):self.run_check()
 def test_wrong_path_rejected(self):
  self.d['arms']['p+sep-two-pass']['self_distill_path']='single'
  with self.assertRaises(AssertionError):self.run_check()
 def test_nonfinite_rejected(self):
  self.d['arms']['p+sep-two-pass']['median_ms']['prefill']=float('nan')
  with self.assertRaises(AssertionError):self.run_check()
 def test_extra_arm_rejected(self):
  self.d['arms']['extra']=self.d['arms']['x-dist']
  with self.assertRaises(AssertionError):self.run_check()
 def test_scope_and_single_gpu(self):
  c=dict(arm='inference-cost',kind='inference-cost',paths=[dict(label=n,path=p) for n,p in PATHS],gpus=1,cpus=8,memory_mib=128000,timeout_seconds=21600,images=100,root='/data',eval_dir='/data/runs/'+ID+'/cost');shape(c);c['gpus']=2
  with self.assertRaises(AssertionError):shape(c)
if __name__=='__main__':unittest.main()
