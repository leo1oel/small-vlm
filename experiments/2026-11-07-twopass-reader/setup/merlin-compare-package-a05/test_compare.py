import copy,importlib.util,json,sys,tempfile,types,unittest
import numpy as np
from pathlib import Path
from unittest.mock import patch
from contract import LABELS
from validate_compare import check_inputs,check_outputs
REPO=Path(__file__).parent.parent/'approved'
spec=importlib.util.spec_from_file_location('sma65_readout',REPO/'experiments/2026-11-07-twopass-reader/readout.py')
readout=importlib.util.module_from_spec(spec);spec.loader.exec_module(readout)
class CompareTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
 def outputs(self):
  for b,a in readout.CONTRASTS.values():
   d={}
   for name,path,*rest in readout.BENCHMARKS:
    node=d
    for key in path[:-1]:node=node.setdefault(key,{})
    node[path[-1]]=dict(difference=0.0,ci95=[-.001,.001])
   (self.root/(b+'-vs-'+a+'.json')).write_text(json.dumps(d))
  table=readout.classify(self.root);(self.root/'readout.json').write_text(json.dumps(dict(contrasts=table,outcomes=readout.outcomes(table))))
  (self.root/'readout.md').write_text('fixture')
 def test_complete_readout(self):
  self.outputs();self.assertEqual(check_outputs(self.root,REPO)['contrasts'],7)
 def test_missing_content_token_metric_rejected(self):
  self.outputs();p=next(self.root.glob('*-vs-*.json'));d=json.loads(p.read_text());del d['coco1000']['content_token'];p.write_text(json.dumps(d))
  with self.assertRaises(AssertionError):check_outputs(self.root,REPO)
 def test_nonfinite_difference_rejected(self):
  self.outputs();p=next(self.root.glob('*-vs-*.json'));d=json.loads(p.read_text());d['pope']['difference']=float('nan');p.write_text(json.dumps(d))
  with self.assertRaises(AssertionError):check_outputs(self.root,REPO)
 def test_unpaired_keys_rejected_before_compare(self):
  module=types.SimpleNamespace(load_judge_passes=lambda _: {'images':np.asarray([str(i) for i in range(300)]),'counts':np.tile(np.asarray([1,1,3]),(1,300,1))})
  def fake_load(p):return {'rows':[dict(key=str(i),content_tokens=10) for i in range(1000)]}
  def fake_lines(p):
   p=str(p);n=256 if 'recap' in p else 7511 if 'sugarcrepe' in p else 1000 if 'imagenet' in p else 9000
   return [dict(key=str(i)+('changed' if LABELS[1] in p and i==0 else ''),image_key=str(i%500),llr_text=1,logp_image=1) for i in range(n)]
  with patch.dict(sys.modules,eval_stats=module),patch('validate_compare.load',fake_load),patch('validate_compare.lines',fake_lines):
   with self.assertRaises(AssertionError):check_inputs(self.root)
if __name__=='__main__':unittest.main()
