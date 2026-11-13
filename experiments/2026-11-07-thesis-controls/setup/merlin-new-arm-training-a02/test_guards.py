import copy,json,math,tempfile,unittest
from pathlib import Path
from contract import ARMS,ANCHORS,HEAD,ID,sha,validate_checkpoint_config,validate_startup,validate_initial_anchors
from metric_guard import Guard,GateFailure,parse_record

class Gates(unittest.TestCase):
 def row(self,arm='n-twopass-rsep',step=1,grad=1):
  x=dict(step=step,loss=3.5,grad_norm=grad,peak_memory_allocated_gib=40.)
  if arm!='n-reader-joint':x['caption_two_pass_ce']=3.5001
  return x
 def test_each_arm_accepts_own_step1_not_other_arm_anchor(self):
  for arm in ARMS:
   g=Guard(102,arm,True);r=self.row(arm);g.update(r);self.assertIsNone(g.anchor_result)
   formal=Guard(102,arm,False,dict(row={'loss':r['loss']},keys=['loss'],tolerance=1e-4));formal.update(r)
   self.assertEqual(formal.anchor_result['loss']['relative_error'],0)
 def test_formal_anchor_outside_original_tolerance_rejected(self):
  r=self.row();r['loss']=3.5007
  with self.assertRaises(GateFailure):Guard(102,ARMS[0],False,dict(row={'loss':3.5},keys=['loss'],tolerance=1e-4)).update(r)
 def test_nonfinite_stops_each_arm_immediately(self):
  for arm in ARMS:
   r=self.row(arm);r['loss']=math.nan
   with self.assertRaises(GateFailure):Guard(102,arm,True).update(r)
 def test_two_pass_single_ce_or_kl_rejected(self):
  for arm in ('n-twopass-rsep','n-none-twopass'):
   for field in ('caption_single_ce','caption_self_distill_kl'):
    r=self.row(arm);r[field]=0
    with self.assertRaises(GateFailure):Guard(102,arm,True).update(r)
 def test_peak80_rejected(self):
  r=self.row();r['peak_memory_allocated_gib']=80
  with self.assertRaises(GateFailure):Guard(102,ARMS[0],True).update(r)
 def test_warmup_spike_does_not_apply_early_stop(self):
  for arm in ARMS:
   g=Guard(102,arm,False)
   for i in range(1,881):g.update(self.row(arm,i,10000 if i<=680 else 1))
   self.assertEqual(g.reader_check_result['window'],[681,880]);self.assertEqual(g.reader_check_result['median_window'],[700,880])
 def test_postwarmup_spike_stops_at880(self):
  g=Guard(102,'n-reader-joint',False)
  with self.assertRaises(GateFailure) as exc:
   for i in range(1,881):g.update(self.row('n-reader-joint',i,11 if i==681 else 1))
  self.assertEqual(exc.exception.values['offending_step'],681)
 def test_nonsequential_public_rows_rejected(self):
  with self.assertRaises(GateFailure):Guard(102,ARMS[0],True).update(self.row(step=2))
 def test_rounded_stdout_ignored(self):self.assertIsNone(parse_record("{'loss':3.5,'step':1}"))
 def facts(self,arm):
  if arm=='n-reader-joint':return [dict(kind='parameters',component='visual_expert',state='trainable',count='224.4M (100.00% of 224.4M)'),dict(kind='throughput',flex_applied=False,source_reader_sdpa=True)]
  return [dict(kind='parameters',component='self_distill_teacher',state='trainable',count=('60.9M' if arm=='n-twopass-rsep' else '2.2M')+' (100.00% of 775.2M)'),dict(kind='throughput',flex_applied=True)]
 def test_exact_teacher_and_reader_startups(self):
  for arm in ARMS:validate_startup(arm,self.facts(arm))
 def test_wrong_kernel_or_frozen_group_rejected(self):
  for arm in ARMS:
   f=self.facts(arm);f[-1]['flex_applied']=not f[-1]['flex_applied']
   with self.assertRaises(AssertionError):validate_startup(arm,f)
   f=self.facts(arm);f[0]['state']='frozen'
   with self.assertRaises(AssertionError):validate_startup(arm,f)
 def test_joint_mass_off_rejected(self):
  c=dict(self_distill=False,source_routed_attention_mode='conditional_image_reader',source_conditional_separate_sources=True,source_conditional_joint_mass=False,vision_distill_transplant=True,vision_distill_transplant_applied=True)
  with self.assertRaises(AssertionError):validate_checkpoint_config('n-reader-joint',c)
  c['source_conditional_joint_mass']=True;validate_checkpoint_config('n-reader-joint',c)
 def test_plain_second_pass_rejected_for_psep(self):
  c=dict(self_distill=True,self_distill_single_pass_ce=False,self_distill_kl_weight=0.,self_distill_two_pass_ce_weight=1.,self_distill_teacher_norms=True,self_distill_teacher_connector=True,self_distill_second_pass_image_reader=True,self_distill_second_pass_separate_sources=False,vision_distill_transplant=True,vision_distill_transplant_applied=True)
  with self.assertRaises(AssertionError):validate_checkpoint_config('n-twopass-rsep',c)
  c['self_distill_second_pass_separate_sources']=True;validate_checkpoint_config('n-twopass-rsep',c)
 def test_pnone_rejects_distilled_start(self):
  c=dict(self_distill=True,self_distill_single_pass_ce=False,self_distill_kl_weight=0.,self_distill_two_pass_ce_weight=1.,self_distill_teacher_norms=True,self_distill_teacher_connector=True,self_distill_second_pass_image_reader=False,self_distill_second_pass_separate_sources=False,vision_distill_transplant=False,vision_distill_transplant_applied=False,visual_expert_init_from_text=True)
  validate_checkpoint_config('n-none-twopass',c);c['vision_distill_transplant']=True
  with self.assertRaises(AssertionError):validate_checkpoint_config('n-none-twopass',c)
 def test_both_actual_anchor_receipts_required_and_sha_bound(self):
  with tempfile.TemporaryDirectory() as t:
   c=dict(root=t,anchor_dependencies={})
   for arm,ref in ANCHORS.items():
    p=Path(t)/'setup'/ID/'a01-anchors/jobs'/('anchor-'+arm+'-a01')/'worker';p.mkdir(parents=True)
    for name,x in [('completion.json',dict(status='passed',head=HEAD,exit_code=0,phase='completed',passed_arms=[arm])),('anchor-gate.json',dict(status='passed',head=HEAD,arm=arm,train_steps=4,train_gpus=4,anchor={'loss':dict(reference=ref,actual=ref,tolerance=1e-4)}))]:
     f=p/name;f.write_text(json.dumps(x));c['anchor_dependencies'][str(f)]=sha(f)
   validate_initial_anchors(c)
   missing=copy.deepcopy(c);missing['anchor_dependencies'].pop(next(iter(missing['anchor_dependencies'])))
   with self.assertRaises(AssertionError):validate_initial_anchors(missing)
   Path(next(iter(c['anchor_dependencies']))).write_text('{}')
   with self.assertRaises(AssertionError):validate_initial_anchors(c)

if __name__=='__main__':unittest.main()
