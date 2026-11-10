import importlib.util,json,shutil,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import contract
from validate_compare import check_inputs

class PosthocTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);module=self.root/'adapter';module.mkdir();shutil.copy2(Path(contract.__file__),module/'contract.py')
  spec=importlib.util.spec_from_file_location('fixture_contract',module/'contract.py');self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)
  m=self.m;A=self.root/'setup'/m.ID/'a04-comparator-acceptance';A.mkdir(parents=True);pins={'audit_files':{},'original_completions':{},'native_jobs':{}}
  def put(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d))
  for label,values in m.controls(self.root).items():
   for w,n in values:
    v={'status':'passed','head':m.HEAD,'arm':label,'self_distill_path':'two_pass' if label.endswith('-twopass') else 'single','coco_images':1000,'recap_images':256,'likelihood_items':{'pope':9000,'sugarcrepe':7511,'imagenet100_zeroshot':1000},'samples':300,'passes':3}
    if n.endswith('-posthoc-audit.json'):
     original=self.root/'setup'/m.ID/'a02-comparator/jobs'/('comparator-'+label+'-a02');v.update(reused_judge_passes=3,pending_judge_passes=0,caption_anchor={'status':'passed','tolerance_nats_per_image':.0001},anchor_miss_policy='Report miss; within-merlin contrasts stand');put(w/n,v);pins['audit_files'][n]=m.sha(w/n)
     put(original/'worker/completion.json',{'status':'failed','exit_code':2,'head':m.HEAD});pins['original_completions'][label]=m.sha(original/'worker/completion.json');pins['native_jobs'][label]='0123456789abcdef';put(original/'submission.json',{'head':m.HEAD,'job_id':pins['native_jobs'][label]})
    else:
     put(w/n,v);put(w/'completion.json',{'status':'passed','exit_code':0,'head':m.HEAD});put(w.parent/'submission.json',{'head':m.HEAD,'job_id':'0123456789abcdef'})
  for n in ('collection.json','audit-summary.json','schema-validation.json'):put(A/n,{'fixture':n});pins['audit_files'][n]=m.sha(A/n)
  (module/'accepted-comparator-audits.json').write_text(json.dumps(pins));self.c={'root':str(self.root),'dependencies':{str(p):m.sha(p) for p in m.dependency_paths(self.root)}}
 def mutate(self,p,**updates):
  d=json.loads(p.read_text());d.update(updates);p.write_text(json.dumps(d));self.c['dependencies'][str(p)]=self.m.sha(p)
 def test_all_six_scoped_results(self):self.assertEqual(set(self.m.validate_dependencies(self.c)),set(contract.LABELS));self.assertEqual(len(self.c['dependencies']),30)
 def test_missing_audit_rejected(self):
  self.c['dependencies'].pop(next(p for p in self.c['dependencies'] if p.endswith('n-dist-s42-posthoc-audit.json')))
  with self.assertRaises(AssertionError):self.m.validate_dependencies(self.c)
 def test_changed_audit_even_with_rebound_config_rejected(self):
  p=next(Path(p) for p in self.c['dependencies'] if p.endswith('n-dist-s42-posthoc-audit.json'));self.mutate(p,coco_images=20)
  with self.assertRaises(AssertionError):self.m.validate_dependencies(self.c)
 def test_other_failed_job_rejected(self):
  p=next(Path(p) for p in self.c['dependencies'] if 'comparator-n-dist-s42-a02/submission.json' in p);self.mutate(p,job_id='f'*16)
  with self.assertRaises(AssertionError):self.m.validate_dependencies(self.c)
 def test_original_failure_remains_exact(self):
  p=next(Path(p) for p in self.c['dependencies'] if 'comparator-n-dist-s42-a02/worker/completion.json' in p);self.mutate(p,status='passed',exit_code=0)
  with self.assertRaises(AssertionError):self.m.validate_dependencies(self.c)
 def test_wrong_live_head_rejected(self):
  p=next(Path(p) for p in self.c['dependencies'] if 'eval-n-twopass-final' in p and p.endswith('completion.json'));self.mutate(p,head='0'*40)
  with self.assertRaises(AssertionError):self.m.validate_dependencies(self.c)
 def test_incomplete_live_judge_rejected(self):
  p=next(Path(p) for p in self.c['dependencies'] if 'judge-n-twopass-s42' in p and p.endswith('judge-validation.json'));self.mutate(p,passes=2)
  with self.assertRaises(AssertionError):self.m.validate_dependencies(self.c)

class JudgeSchemaTests(unittest.TestCase):
 def check(self,judges):
  def score(_):return {'rows':[dict(key=str(i),content_tokens=10) for i in range(1000)]}
  def rows(p):
   p=str(p);n=256 if 'recap' in p else 7511 if 'sugarcrepe' in p else 1000 if 'imagenet' in p else 9000
   return [dict(key=str(i),image_key=str(i%500),llr_text=1,logp_image=1) for i in range(n)]
  with patch('eval_stats.load_judge_passes',return_value=judges),patch('validate_compare.load',score),patch('validate_compare.lines',rows):return check_inputs(Path('/fixture'))
 def judges(self):return {'images':np.asarray([str(i) for i in range(300)]),'counts':np.tile(np.array([1,1,3]),(1,300,1))}
 def test_native_array_schema_passes(self):self.assertEqual(self.check(self.judges())['judge'],300)
 def test_missing_pass_rejected(self):
  j=self.judges();j['counts']=j['counts'][:0]
  with self.assertRaises(AssertionError):self.check(j)
 def test_duplicate_image_rejected(self):
  j=self.judges();j['images'][0]=j['images'][1]
  with self.assertRaises(AssertionError):self.check(j)
 def test_invalid_count_rejected(self):
  j=self.judges();j['counts'][0,0,0]=-1
  with self.assertRaises(AssertionError):self.check(j)
