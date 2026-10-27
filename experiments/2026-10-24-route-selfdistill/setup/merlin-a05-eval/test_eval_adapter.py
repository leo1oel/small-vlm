import importlib.util,json,tempfile,unittest,copy,sys
from pathlib import Path
from unittest.mock import patch
P=Path(sys.argv.pop(1));sys.path.insert(0,str(P))
import eval_ops as op
import submit as sub
class Tests(unittest.TestCase):
 def test_01_counts(self):
  for pr,arms in op.ARMS.items():
   for arm in arms:
    u=op.units({'campaign_root':'/x','arm':arm});self.assertEqual(len(u),11 if arm=='n-selfdistill' else 6);self.assertEqual({x['step'] for x in u},set(op.STEPS))
 def test_02_duplicate_key_rejected(self):
  with self.assertRaises(AssertionError):op.unique_keys([{'key':'a'},{'key':'a'}])
 def test_03_changed_checkpoint_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'n-dist/0.6b/s42/cosine/checkpoint-22667';p.mkdir(parents=True)
   for n,x in [('checkpoint_complete.json',{'global_step':22667,'world_size':4}),('config.json',{})]:(p/n).write_text(json.dumps(x))
   (p/'model.safetensors').write_bytes(b'abc')
   e={'path':str(p),'marker_sha256':op.sha(p/'checkpoint_complete.json'),'config_sha256':op.sha(p/'config.json'),'files':{n:op.stamp(p/n) for n in ['checkpoint_complete.json','config.json','model.safetensors']}}
   c={'campaign_root':t,'arm':'n-dist','checkpoints':{'22667':e}};op.validate_checkpoint(c,22667)
   (p/'model.safetensors').write_bytes(b'xyz')
   with self.assertRaises(AssertionError):op.validate_checkpoint(c,22667)
 def coco(self,t):
  root=Path(t);p=root/'c.json';m=root/'benchmarks/paper-heldout-20261002-coco-val1000/manifest.json';m.parent.mkdir(parents=True)
  rows=[dict(key=str(i),target_tokens=4,correct_nll_sum=1.,shuffled_nll_sum=2.,blank_nll_sum=3.) for i in range(1000)];m.write_text(json.dumps({'samples':rows}))
  c={'shared_root':t,'arm':'n-dist','checkpoints':{'22667':{'path':'/cp','config_sha256':'cfg','files':{'model.safetensors':{}}}},'checkpoint_weight_hashes':{'22667':{'model.safetensors':'hash'}}}
  d={'rows':rows,'checkpoint':'/cp','checkpoint_config_sha256':'cfg','sdpa_backend':'math','self_distill_path':'single','manifest_sha256':op.sha(m),'weight_files_sha256':{'model.safetensors':'hash'}}
  return p,c,d
 def test_04_valid_full_coco(self):
  with tempfile.TemporaryDirectory() as t:
   p,c,d=self.coco(t);p.write_text(json.dumps(d));op.verify_coco(p,c,22667,'single')
 def test_05_smoke_limit_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p,c,d=self.coco(t);d['rows']=d['rows'][:20];p.write_text(json.dumps(d))
   with self.assertRaises(AssertionError):op.verify_coco(p,c,22667,'single')
 def test_06_weight_mismatch_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p,c,d=self.coco(t);d['weight_files_sha256']['model.safetensors']='bad';p.write_text(json.dumps(d))
   with self.assertRaises(AssertionError):op.verify_coco(p,c,22667,'single')
 def test_07_backend_or_path_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p,c,d=self.coco(t);p.write_text(json.dumps(d))
   with self.assertRaises(AssertionError):op.verify_coco(p,c,22667,'two_pass')
   d['sdpa_backend']='flash';p.write_text(json.dumps(d))
   with self.assertRaises(AssertionError):op.verify_coco(p,c,22667,'single')
 def test_08_nonfinite_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p,c,d=self.coco(t);d['rows'][0]['correct_nll_sum']=float('nan');p.write_text(json.dumps(d))
   with self.assertRaises(AssertionError):op.verify_coco(p,c,22667,'single')
 def submission(self,t):
  t=Path(t);(t/'configs').mkdir();(t/'manifests').mkdir();f=next((P/'configs').glob('*.json'));c=json.loads(f.read_text());c['control']=str(t/'jobs/test');p=t/'configs/test.json';p.write_text(json.dumps(c));m=json.loads(next((P/'manifests').glob('*.yaml')).read_text());m['jobRunParams']['entrypointFullScript']='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 43200s /usr/bin/python3 '+str(t/'worker.py')+' '+str(p)+'\n';(t/'manifests/test.yaml').write_text(json.dumps(m));return p,c,m
 def test_09_one_shot(self):
  with tempfile.TemporaryDirectory() as t:
   p,c,m=self.submission(t)
   with patch.object(sub,'gates'),patch.object(sub.subprocess,'run',return_value=type('R',(),{'stdout':'/development/instance/jobs/0123456789abcdef','stderr':'','returncode':0})()) as run:
    self.assertEqual(sub.submit(p)['job_id'],'0123456789abcdef')
    with self.assertRaises(FileExistsError):sub.submit(p)
    self.assertEqual(run.call_count,1)
 def test_10_unknown_consumed(self):
  with tempfile.TemporaryDirectory() as t:
   p,c,m=self.submission(t)
   with patch.object(sub,'gates'),patch.object(sub.subprocess,'run',return_value=type('R',(),{'stdout':'unknown','stderr':'','returncode':1})()) as run:
    with self.assertRaises(RuntimeError):sub.submit(p)
    self.assertTrue((Path(c['control'])/'submission-unknown.json').exists())
    with self.assertRaises(FileExistsError):sub.submit(p)
    self.assertEqual(run.call_count,1)
 def test_11_gpu_shape_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p,c,m=self.submission(t);m['jobDefVersion']['resource']['arnoldConfig']['roles'][0]['gpu']=4;(Path(t)/'manifests/test.yaml').write_text(json.dumps(m))
   with patch.object(sub,'gates'),patch.object(sub.subprocess,'run') as run:
    with self.assertRaises(AssertionError):sub.submit(p)
    run.assert_not_called()
if __name__=='__main__':unittest.main()
