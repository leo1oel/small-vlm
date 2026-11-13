import json,sys,unittest
from pathlib import Path
R=Path(__file__).parent;P=R.parent/'68/package-a12';sys.path.insert(0,str(P));from metric_guard import Guard,GateFailure
V=json.loads((R/'68-public-comparison.json').read_text());ROW=V['formal']['train-n-midswitch-observed-metrics.jsonl'][0]['metrics'];ANCHOR=json.loads((P/'owner-direct-launch.json').read_text())['anchors']['n-midswitch']
class TestAnchor(unittest.TestCase):
 def test_same_observed_delta_preserved_diagnostic(self):
  g=Guard(114,'n-midswitch',False,ANCHOR);g.update(ROW);self.assertFalse(g.anchor_result['within_previous_tolerance']);self.assertGreater(g.anchor_result['metrics']['loss']['relative_error'],1e-4)
 def test_default_strict_still_rejects(self):
  a={k:v for k,v in ANCHOR.items() if k not in ('mode','first_batch')}
  with self.assertRaises(GateFailure):Guard(114,'n-midswitch',False,a).update(ROW)
 def test_nonfinite_still_rejects(self):
  for key in ('loss','grad_norm'):
   with self.assertRaises(GateFailure):Guard(114,'n-midswitch',False,ANCHOR).update(dict(ROW,**{key:float('nan')}))
 def test_different_first_batch_rejects(self):
  with self.assertRaises(GateFailure):Guard(114,'n-midswitch',False,ANCHOR).update(dict(ROW,num_input_tokens_seen=35203))
 def test_different_scope_rejects(self):
  with self.assertRaises(GateFailure):Guard(114,'n-midswitch',True,ANCHOR).update(ROW)
if __name__=='__main__':unittest.main()
