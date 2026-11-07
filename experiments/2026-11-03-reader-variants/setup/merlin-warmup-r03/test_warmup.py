import unittest
from metric_guard import Guard,GateFailure
class Warmup(unittest.TestCase):
 def run_rows(self,spikes=None,shift=680,nonfinite=None):
  g=Guard(93,'n-reader',False,reader_guard_shift=shift)
  for i in range(1,881):
   g.update(dict(step=i,loss=float('nan') if i==nonfinite else 1.,grad_norm=(spikes or {}).get(i,1.)))
  return g
 def test_transient_does_not_stop(self):
  g=self.run_rows({1:350.,6:250.,20:254.,680:999.});self.assertEqual(g.reader_check_result['window'],[681,880]);self.assertEqual(g.reader_check_result['median_window'],[700,880])
 def test_post_warmup_spike_stops(self):
  with self.assertRaises(GateFailure) as c:self.run_rows({681:11.})
  self.assertEqual(c.exception.values['step'],880);self.assertEqual(c.exception.values['offending_step'],681)
 def test_equal_threshold_passes(self):self.run_rows({681:10.})
 def test_nonfinite_before_warmup(self):
  with self.assertRaises(GateFailure) as c:self.run_rows(nonfinite=1)
  self.assertEqual(c.exception.rule,'nonfinite')
 def test_nonfinite_after_warmup(self):
  with self.assertRaises(GateFailure):self.run_rows(nonfinite=700)
 def test_original_default_preserved(self):
  with self.assertRaises(GateFailure) as c:self.run_rows({1:350.},shift=0)
  self.assertEqual(c.exception.values['step'],200)
 def test_anchor_preserved(self):
  g=Guard(93,'n-reader',False,{'row':{'loss':1},'keys':['loss'],'tolerance':1e-4},reader_guard_shift=680)
  with self.assertRaises(GateFailure) as c:g.update(dict(step=1,loss=2,grad_norm=1))
  self.assertEqual(c.exception.rule,'step1-anchor')
if __name__=='__main__':unittest.main()
