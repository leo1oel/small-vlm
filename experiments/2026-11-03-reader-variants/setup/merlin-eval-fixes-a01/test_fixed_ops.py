import copy,unittest
from fixed_ops import scope,probe_contract,FIXED,TRAIN,NEW
def config(pr,arm,kind,step=22667):
 return dict(pr=pr,arm=arm,kind=kind,step=step,head=FIXED,training_head=TRAIN[pr],seed=42,eval_workers=8,cpus=8,max_new_tokens=2048,judge_passes=3,judge_workers=8,gpus=1,memory_mib=128000,shared_root='/x',likelihood_benchmarks='/x/benchmarks',timeout_seconds=21500,science_timeout_seconds=14400)
class Contracts(unittest.TestCase):
 def test_exact_scope(self):
  for a in NEW+['n-reader-sep','n-reader-text-kv']:
   for s in [1000,2500,5000,10000,22667]:self.assertTrue(scope(config(93,a,'geometry',s)))
  for a in ['x-route-anneal','x-route-priced']:self.assertTrue(scope(config(94,a,'likelihood')))
  self.assertTrue(scope(config(94,'x-dist','probe')))
 def test_reject_scope_changes(self):
  c=config(93,'n-reader-sep','geometry')
  for k,v in [('seed',43),('head',TRAIN[93]),('arm','n-dist'),('step',4),('eval_workers',4),('kind','nongeo-scores'),('gpus',4)]:
   with self.subTest(k=k),self.assertRaises(AssertionError):scope(dict(c,**{k:v}))
 def test_held_route_arms(self):
  for a in ['x-route-floor','x-route-straight','x-route-straight-keys']:
   with self.assertRaises(AssertionError):scope(config(94,a,'likelihood'))
 def test_other_reader_metrics_stay_original(self):
  c=config(93,'n-reader','nongeo-scores');c['head']=TRAIN[93];self.assertTrue(scope(c))
  c['head']=FIXED
  with self.assertRaises(AssertionError):scope(c)
 def test_static_items_required_and_aligned(self):
  d=dict(layers=28,skip=[0.]*28,sdpa_backend='math',precision='bf16',pass_through_router=True,static_curve=[{}]*28,keep_fraction_per_layer=[1.]*28,per_image=[dict(key=str(i),tokens=3) for i in range(1000)],static_per_image=[dict(key=str(i),static=[0.]*28) for i in range(1000)])
  probe_contract(d)
  for change in ['missing','mismatch','nan']:
   q=copy.deepcopy(d)
   if change=='missing':q['static_per_image'].pop()
   elif change=='mismatch':q['static_per_image'][2]['key']='wrong'
   else:q['static_per_image'][0]['static'][0]=float('nan')
   with self.subTest(change=change),self.assertRaises(AssertionError):probe_contract(q)
if __name__=='__main__':unittest.main()
