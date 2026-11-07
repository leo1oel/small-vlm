import unittest,math
from contract import ANCHOR,validate_checkpoint_config,validate_startup
from metric_guard import Guard,GateFailure,parse_record
class Gates(unittest.TestCase):
 def row(self,s=1,g=1):return dict(step=s,loss=12.357720375061035,caption_two_pass_ce=12.357720375061035,grad_norm=g,peak_memory_allocated_gib=40.)
 def run_rows(self,changes={}):
  g=Guard(101,'n-twopass',False,ANCHOR)
  for s in range(1,881):g.update(self.row(s,changes.get(s,1)))
  return g
 def test_warmup_transient_allowed(self):
  g=self.run_rows({1:99999,680:99999});self.assertEqual(g.reader_check_result['window'],[681,880]);self.assertEqual(g.reader_check_result['median_window'],[700,880])
 def test_spike_step681_stops880(self):
  with self.assertRaises(GateFailure) as e:self.run_rows({681:11})
  self.assertEqual(e.exception.values['step'],880);self.assertEqual(e.exception.values['offending_step'],681)
 def test_equal_threshold_allowed(self):self.run_rows({681:10})
 def test_nonfinite_during_warmup_stops(self):
  with self.assertRaises(GateFailure):self.run_rows({6:math.nan})
 def test_anchor_fails_first_step(self):
  r=self.row();r['loss']=r['caption_two_pass_ce']=12.4
  with self.assertRaises(GateFailure):Guard(101,'n-twopass',True,ANCHOR).update(r)
 def test_objective_mismatch_stops(self):
  r=self.row();r['caption_two_pass_ce']+=.01
  with self.assertRaises(GateFailure):Guard(101,'n-twopass',True,ANCHOR).update(r)
 def test_actual_step1_different_aggregations_allowed(self):
  r=self.row();r['loss']=12.35725212097168
  g=Guard(101,'n-twopass',True,ANCHOR);g.update(r)
  self.assertLess(g.anchor_result['loss']['relative_error'],1e-4)
 def test_interval_means_not_compared(self):
  g=Guard(101,'n-twopass',True,ANCHOR);g.update(self.row())
  r=self.row(2);r['loss']=10.;r['caption_two_pass_ce']=10.01;g.update(r)
 def test_missing_two_pass_diagnostic_stops(self):
  r=self.row();r.pop('caption_two_pass_ce')
  with self.assertRaises(GateFailure):Guard(101,'n-twopass',True,ANCHOR).update(r)
 def test_single_ce_forbidden(self):
  r=self.row();r['caption_single_ce']=0.
  with self.assertRaises(GateFailure):Guard(101,'n-twopass',True,ANCHOR).update(r)
 def test_kl_forbidden(self):
  r=self.row();r['caption_self_distill_kl']=0.
  with self.assertRaises(GateFailure):Guard(101,'n-twopass',True,ANCHOR).update(r)
 def test_peak_memory_stops(self):
  r=self.row();r['peak_memory_allocated_gib']=80
  with self.assertRaises(GateFailure):Guard(101,'n-twopass',True,ANCHOR).update(r)
 def test_reader_smoke_defers_relative_p_anchor(self):
  g=Guard(101,'n-twopass-sep',True,None)
  for s in range(1,5):g.update(self.row(s))
  self.assertIsNone(g.anchor_result)
 def test_rounded_output_ignored(self):self.assertIsNone(parse_record("{'loss':12.3577, 'step':1}"))
 def test_startup_requires_flex(self):
  f=[dict(kind='parameters',component='self_distill_teacher',count='2.2M (0.28% of 775.2M)',state='trainable'),dict(kind='throughput',flex_applied=False)]
  with self.assertRaises(AssertionError):validate_startup('n-twopass',f)
 def test_config_reader_must_match_arm(self):
  cfg=dict(self_distill=True,self_distill_single_pass_ce=False,self_distill_kl_weight=0.,self_distill_two_pass_ce_weight=1.,self_distill_teacher_norms=True,self_distill_teacher_connector=True,self_distill_second_pass_image_reader=False)
  validate_checkpoint_config('n-twopass',cfg)
  with self.assertRaises(AssertionError):validate_checkpoint_config('n-twopass-sep',cfg)
if __name__=='__main__':unittest.main()
