import json,tempfile,unittest
from pathlib import Path
from eval_gate import validate

class EvaluationGate(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.cp='/fixture/checkpoint-4'
 def write(self,name,value,lines=False):
  p=self.root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(('\n'.join(json.dumps(v) for v in value)+'\n') if lines else json.dumps(value))
 def fixture(self,path):
  rows=[]
  for i in range(20):
   r=dict(key=f'item{i}',target_tokens=3,content_tokens=1)
   for c in ['correct','shuffled','blank']:r.update({c+'_nll_sum':2.,c+'_eos_nll':.2,c+'_content_nll_sum':.5})
   rows.append(r)
  self.write('coco1000.json',dict(checkpoint=self.cp,self_distill_path=path,sdpa_backend='math',rows=rows,aggregate=dict(conditions=['correct','shuffled','blank'],caption_token_weighted_nll=[.9]*3,content_token_weighted_nll=[.5]*3)))
  self.write('recap256.jsonl',[dict(key=f'item{i}',image=1.,gray=2.,shuffled=2.) for i in range(20)],True)
  header=dict(checkpoint=self.cp,dtype='fp32')
  if path=='two_pass':header['self_distill_path']=path
  self.write('recap256.header.json',header)
  for task,n in [('pope',360),('sugarcrepe',14),('imagenet100_zeroshot',20)]:
   rows=[dict(key=str(i),image_key=str(i//18),subset=str(i//2),correct_no_period=i%2) for i in range(n)]
   self.write('likelihood/'+task+'.jsonl',rows,True)
   self.write('likelihood/'+task+'.json',dict(scorer=dict(checkpoint=self.cp,self_distill_path=path),limit=20,n_items=n,summary=dict(top1_no_period=dict(value=.5))))
  self.write('capeval-captions.json',{str(i):'a valid caption' for i in range(20)})
  self.write('capeval-captions.metadata.json',dict(checkpoint=self.cp,num_images=20,self_distill_path=path,decoding=dict(max_new_tokens=2048,do_sample=False)))
  self.write('capeval-caption-stats.json',dict(n=20))
  if path=='single':
   self.write('geometry.json',dict(n_pairs=20));self.write('centroid_probe.json',dict(n_train=100,n_val=100))
  return dict(checkpoint=self.cp,source_checkpoint='/retained/checkpoint-4',output_dir=str(self.root),self_distill_path=path)
 def change(self,name,fn):
  p=self.root/name;x=json.loads(p.read_text());fn(x);self.write(name,x)
 def test_two_pass_complete(self):
  x=validate(self.fixture('two_pass'));self.assertEqual(x['samples'],20);self.assertTrue(x['judge_required']);self.assertFalse(x['formal_allowed'])
 def test_single_header_omission_is_the_approved_default(self):
  x=validate(self.fixture('single'));self.assertEqual(x['self_distill_path'],'single')
 def test_two_pass_missing_header_path_is_rejected(self):
  c=self.fixture('two_pass');self.change('recap256.header.json',lambda x:x.pop('self_distill_path'))
  with self.assertRaises(AssertionError):validate(c)
 def test_missing_processor_independent_scores_not_substitute_for_all_harnesses(self):
  c=self.fixture('single');(self.root/'geometry.json').unlink()
  with self.assertRaises(FileNotFoundError):validate(c)
 def test_wrong_centroid_count_rejected(self):
  c=self.fixture('single');self.change('centroid_probe.json',lambda x:x.update(n_val=20))
  with self.assertRaises(AssertionError):validate(c)
 def test_period_free_rows_mandatory(self):
  c=self.fixture('two_pass');p=self.root/'likelihood/imagenet100_zeroshot.jsonl';rows=[json.loads(s) for s in p.read_text().splitlines()];rows[0].pop('correct_no_period');self.write(str(p.relative_to(self.root)),rows,True)
  with self.assertRaises(AssertionError):validate(c)
 def test_period_free_aggregate_recomputed(self):
  c=self.fixture('two_pass');self.change('likelihood/imagenet100_zeroshot.json',lambda x:x['summary']['top1_no_period'].update(value=.55))
  with self.assertRaises(AssertionError):validate(c)
 def test_content_nll_recomputed(self):
  c=self.fixture('two_pass');self.change('coco1000.json',lambda x:x['aggregate']['content_token_weighted_nll'].__setitem__(0,.6))
  with self.assertRaises(AssertionError):validate(c)
 def test_duplicate_item_rejected(self):
  c=self.fixture('two_pass');p=self.root/'likelihood/pope.jsonl';r=[json.loads(s) for s in p.read_text().splitlines()];r[1]['key']=r[0]['key'];self.write(str(p.relative_to(self.root)),r,True)
  with self.assertRaises(AssertionError):validate(c)
 def test_empty_caption_rejected(self):
  c=self.fixture('two_pass');self.change('capeval-captions.json',lambda x:x.update({'0':''}))
  with self.assertRaises(AssertionError):validate(c)
 def test_changed_decoding_rejected(self):
  c=self.fixture('two_pass');self.change('capeval-captions.metadata.json',lambda x:x['decoding'].update(max_new_tokens=512))
  with self.assertRaises(AssertionError):validate(c)
 def test_nonfinite_result_rejected(self):
  c=self.fixture('two_pass');self.change('coco1000.json',lambda x:x['rows'][0].update(correct_nll_sum=float('nan')))
  with self.assertRaises(AssertionError):validate(c)

if __name__=='__main__':unittest.main()
