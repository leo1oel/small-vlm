import copy,unittest
from contract_eval import shape,ID,ARMS
from validate_eval import coco
class Contracts(unittest.TestCase):
 def cfg(self,arm,profile,step):
  path='single' if profile=='single-diagnostic' or arm=='n-reader-joint' else 'two_pass';suffix='-single' if profile=='single-diagnostic' else '-twopass' if path=='two_pass' else '';label=arm+'-s42'+suffix
  if profile=='milestone':label+='-'+str(step)
  return dict(arm=arm,profile=profile,step=step,self_distill_path=path,parts={'final':['scores','captions'],'milestone':['milestone'],'single-diagnostic':[]}[profile],gpus=1,cpus=8,memory_mib=128000,timeout_seconds=36000 if profile=='final' else 18000,eval_dir='/data/runs/'+ID+'/eval/'+label,root='/data')
 def test_only_prescribed_shapes(self):
  for arm in ARMS:
   for profile,steps in [('final',[22667]),('single-diagnostic',[22667]),('milestone',[1000,2500,5000,10000])]:
    if arm=='n-reader-joint' and profile=='single-diagnostic':continue
    for step in steps:shape(self.cfg(arm,profile,step))
 def test_no_rjoint_single_diagnostic(self):
  with self.assertRaises(AssertionError):shape(self.cfg('n-reader-joint','single-diagnostic',22667))
 def test_no_two_pass_rjoint(self):
  c=self.cfg('n-reader-joint','final',22667);c['self_distill_path']='two_pass'
  with self.assertRaises(AssertionError):shape(c)
 def test_extra_arm_rejected(self):
  with self.assertRaises(AssertionError):shape(self.cfg('extra','final',22667))
 def test_extra_milestone_rejected(self):
  with self.assertRaises(AssertionError):shape(self.cfg(ARMS[0],'milestone',20000))
 def test_wrong_path_rejected(self):
  c=self.cfg(ARMS[0],'final',22667);c['self_distill_path']='single'
  with self.assertRaises(AssertionError):shape(c)
 def fixture(self):
  conditions=['correct','shuffled','blank'];rows=[]
  for i in range(1000):
   r=dict(key=str(i),target_tokens=3,content_tokens=1)
   for c in conditions:r.update({c+'_nll_sum':5.,c+'_eos_nll':1.,c+'_content_nll_sum':3.})
   rows.append(r)
  return dict(checkpoint='/checkpoint',self_distill_path='two_pass',sdpa_backend='math',rows=rows,aggregate=dict(conditions=conditions,caption_token_weighted_nll=[2.]*3,content_token_weighted_nll=[3.]*3))
 def test_complete_coco_token_denominators(self):self.assertEqual(coco(self.fixture(),'/checkpoint','two_pass')['content_token_nll'],3.)
 def test_missing_content_row_rejected(self):
  d=self.fixture();del d['rows'][17]['content_tokens']
  with self.assertRaises(KeyError):coco(d,'/checkpoint','two_pass')
 def test_incorrect_aggregate_rejected(self):
  d=self.fixture();d['aggregate']['content_token_weighted_nll'][0]+=1
  with self.assertRaises(AssertionError):coco(d,'/checkpoint','two_pass')
 def test_duplicate_image_rejected(self):
  d=self.fixture();d['rows'][1]['key']='0'
  with self.assertRaises(AssertionError):coco(d,'/checkpoint','two_pass')
 def test_nonfinite_rejected(self):
  d=self.fixture();d['rows'][0]['correct_nll_sum']=float('nan')
  with self.assertRaises(AssertionError):coco(d,'/checkpoint','two_pass')

class PeriodFree(unittest.TestCase):
 def test_all_rows_and_mean(self):
  from validate_eval import period_free
  rows=[dict(key=str(i),correct_no_period=int(i<275)) for i in range(1000)]
  self.assertEqual(period_free(dict(summary=dict(top1_no_period=dict(value=.275))),rows),.275)
 def test_missing_field_rejected(self):
  from validate_eval import period_free
  rows=[dict(key=str(i),correct_no_period=0) for i in range(1000)];del rows[99]['correct_no_period']
  with self.assertRaises(KeyError):period_free(dict(summary=dict(top1_no_period=dict(value=0))),rows)
 def test_inconsistent_mean_rejected(self):
  from validate_eval import period_free
  rows=[dict(key=str(i),correct_no_period=0) for i in range(1000)]
  with self.assertRaises(AssertionError):period_free(dict(summary=dict(top1_no_period=dict(value=.1))),rows)
if __name__=='__main__':unittest.main()
