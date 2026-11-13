import copy,json,unittest
from pathlib import Path
from contract_eval import HEAD,ARMS,shape
from validate_eval import load,caption_anchor,recap_anchor,period_free

class ComparatorTests(unittest.TestCase):
 def cfg(self,arm):
  return dict(head=HEAD,kind='comparator',arm=arm,self_distill_path='single',seed=42,parts=['scores'],gpus=1,cpus=8,memory_mib=128000,timeout_seconds=36000,approval_id=6718977979,experiment='2026-11-07-thesis-controls',root='/data',eval_dir='/data/runs/2026-11-07-thesis-controls/eval/'+arm)
 def setUp(self):self.root=Path(__file__).parent/'accepted';self.data=load(self.root/'n-none-s42/coco1000.json.gz')
 def test_exact_three_prescribed_comparators(self):
  for arm in ARMS:shape(self.cfg(arm))
 def test_extra_arm_rejected(self):
  with self.assertRaises(AssertionError):shape(self.cfg('n-dist-s42'))
 def test_new_caption_generation_rejected(self):
  c=self.cfg('n-none-s42');c['parts'].append('captions')
  with self.assertRaises(AssertionError):shape(c)
 def test_wrong_path_or_seed_rejected(self):
  for key,value in [('seed',43),('self_distill_path','two_pass'),('head','0'*40)]:
   c=self.cfg('n-none-s42');c[key]=value
   with self.assertRaises(AssertionError):shape(c)
 def test_accepted_per_image_identity(self):
  for arm in ARMS:
   d=load(self.root/arm/'coco1000.json.gz');self.assertEqual(caption_anchor(d,d)['status'],'passed')
 def test_per_item_miss_not_hidden_by_average(self):
  d=copy.deepcopy(self.data);d['rows'][0]['correct_nll_sum']+=2e-4*(d['rows'][0]['target_tokens']-1)
  self.assertEqual(caption_anchor(d,self.data)['status'],'miss')
 def test_changed_donor_rejected(self):
  d=copy.deepcopy(self.data);d['rows'][0]['donor_key']='different'
  with self.assertRaises(AssertionError):caption_anchor(d,self.data)
 def test_missing_image_rejected(self):
  d=copy.deepcopy(self.data);d['rows'].pop()
  with self.assertRaises(AssertionError):caption_anchor(d,self.data)
 def test_recap_tolerance_and_report_only_miss(self):
  d=load(self.root/'n-none-s42/tier_a.json');a=copy.deepcopy(d);a['recap256']['nll_image']['value']+=.0009
  self.assertEqual(recap_anchor(a,d)['status'],'passed');a['recap256']['nll_image']['value']+=.0002
  self.assertEqual(recap_anchor(a,d)['status'],'miss')
 def test_period_free_rows_reconstructed(self):
  rr=[dict(key=str(i),correct_no_period=i%2) for i in range(1000)]
  self.assertEqual(period_free(dict(summary=dict(top1_no_period=dict(value=.5))),rr),.5)
 def test_missing_period_free_field_rejected(self):
  rr=[dict(key=str(i),correct_no_period=i%2) for i in range(1000)];del rr[0]['correct_no_period']
  with self.assertRaises(KeyError):period_free(dict(summary=dict(top1_no_period=dict(value=.5))),rr)
 def test_period_free_summary_mismatch_rejected(self):
  rr=[dict(key=str(i),correct_no_period=i%2) for i in range(1000)]
  with self.assertRaises(AssertionError):period_free(dict(summary=dict(top1_no_period=dict(value=.6))),rr)

if __name__=='__main__':unittest.main()
