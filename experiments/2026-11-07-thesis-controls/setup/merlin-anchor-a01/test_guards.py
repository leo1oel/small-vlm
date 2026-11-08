import math,unittest
from contract import ARMS,ANCHORS,validate_checkpoint_config,validate_startup
from metric_guard import Guard,GateFailure,parse_record
class Gates(unittest.TestCase):
 def row(self,arm='n-twopass',step=1,grad=1):
  r=dict(step=step,loss=ANCHORS[arm]['row']['loss'],grad_norm=grad,peak_memory_allocated_gib=40.)
  if arm=='n-twopass':r['caption_two_pass_ce']=12.357720375061035
  return r
 def test_p_original_anchor_with_diagnostic_aggregation(self):
  r=self.row();r['loss']=12.35725212097168;g=Guard(102,'n-twopass',True,ANCHORS['n-twopass']);g.update(r);self.assertLess(g.anchor_result['loss']['relative_error'],1e-4)
 def test_rsep_original_anchor(self):Guard(102,'n-reader-sep',True,ANCHORS['n-reader-sep']).update(self.row('n-reader-sep'))
 def test_anchor_rejects_outside_original_tolerance(self):
  r=self.row();r['loss']*=1.0002
  with self.assertRaises(GateFailure):Guard(102,'n-twopass',True,ANCHORS['n-twopass']).update(r)
 def test_nonfinite_immediate(self):
  r=self.row();r['grad_norm']=math.nan
  with self.assertRaises(GateFailure):Guard(102,'n-twopass',True,ANCHORS['n-twopass']).update(r)
 def test_single_ce_rejected(self):
  r=self.row();r['caption_single_ce']=0
  with self.assertRaises(GateFailure):Guard(102,'n-twopass',True).update(r)
 def test_kl_rejected(self):
  r=self.row();r['caption_self_distill_kl']=0
  with self.assertRaises(GateFailure):Guard(102,'n-twopass',True).update(r)
 def test_peak_80_rejected(self):
  r=self.row();r['peak_memory_allocated_gib']=80
  with self.assertRaises(GateFailure):Guard(102,'n-twopass',True).update(r)
 def test_warmup_grad_transient_accepted(self):
  g=Guard(102,'n-reader-sep',False,ANCHORS['n-reader-sep'])
  for i in range(1,881):g.update(self.row('n-reader-sep',i,10000 if i<681 else 1))
  self.assertEqual(g.reader_check_result['window'],[681,880]);self.assertEqual(g.reader_check_result['median_window'],[700,880])
 def test_step681_spike_stops_at880(self):
  g=Guard(102,'n-reader-sep',False,ANCHORS['n-reader-sep'])
  with self.assertRaises(GateFailure) as exc:
   for i in range(1,881):g.update(self.row('n-reader-sep',i,11 if i==681 else 1))
  self.assertEqual(exc.exception.values['offending_step'],681)
 def facts(self):return [dict(kind='parameters',component='visual_expert',state='trainable',count='224.4M (100.00% of 224.4M)'),dict(kind='throughput',flex_applied=False,source_reader_sdpa=True)]
 def test_rsep_startup(self):validate_startup('n-reader-sep',self.facts())
 def test_rsep_wrong_kernel_rejected(self):
  f=self.facts();f[1]['flex_applied']=True
  with self.assertRaises(AssertionError):validate_startup('n-reader-sep',f)
 def test_rsep_frozen_writers_rejected(self):
  f=self.facts();f[0]['count']='165.7M (73.84% of 224.4M)'
  with self.assertRaises(AssertionError):validate_startup('n-reader-sep',f)
 def test_p_teacher_count_rejected(self):
  f=[dict(kind='parameters',component='self_distill_teacher',state='trainable',count='60.9M (100.00% of 60.9M)'),dict(kind='throughput',flex_applied=True)]
  with self.assertRaises(AssertionError):validate_startup('n-twopass',f)
 def test_reader_wrong_joint_config_rejected(self):
  c=dict(self_distill=False,source_routed_attention_mode='conditional_image_reader',source_conditional_separate_sources=True,source_conditional_joint_mass=True)
  with self.assertRaises(AssertionError):validate_checkpoint_config('n-reader-sep',c)
 def test_rounded_stdout_ignored(self):self.assertIsNone(parse_record("{'loss':3.4697,'step':1}"))
if __name__=='__main__':unittest.main()
