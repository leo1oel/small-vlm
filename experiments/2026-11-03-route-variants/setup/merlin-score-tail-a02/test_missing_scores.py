import copy,hashlib,json,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
D=Path(__file__).parent;sys.path.insert(0,str(D));import missing_scores_ops as ops
from public_eval_error import sanitized
class MissingFixtures(unittest.TestCase):
 def fixture(self,root):
  def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d));return hashlib.sha256(p.read_bytes()).hexdigest()
  old={k:k for k in ['pr','head','arm','scientific_base','repo','shared_root','shared_receipt_sha256','shared_mount','code_sources','checkpoint_manifests']};old.update(step=22667,control=str(root/'old-job'),output=str(root/'old-output'))
  oldconfig=root/'old-config.json';oldsha=save(oldconfig,old);donepath=root/'old-job/worker/completion.json';donesha=save(donepath,{'status':'failed','child_exit_code':1,'phase':'scores'})
  files=[]
  for n in ['coco1000.json','recap256.jsonl','recap256.header.json','timings-scores.tsv']:
   p=root/'old-output'/n;h=save(p,{'completed':True});files.append({'path':str(p),'bytes':p.stat().st_size,'sha256':h})
  gate={'status':'passed','kind':'score-prefix','head':'head','arm':'arm','original_config_sha256':oldsha,'original_completion_sha256':donesha,'files':files,'diagnosis':{'missing_inputs':[{'absent_from_local_cache_manifest':True}]}};gatepath=root/'prefix.json';gatesha=save(gatepath,gate)
  c=dict(old,kind='likelihood',gpus=1,control=str(root/'new-job'),output=str(root/'new-output'),original_config=str(oldconfig),original_config_sha256=oldsha,prefix_gate=str(gatepath),prefix_gate_sha256=gatesha,likelihood_benchmarks='shared_root/benchmarks')
  return c,donepath,gatepath
 def case(self,mutate=None,passes=False):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);c,done,gate=self.fixture(root)
   if mutate:mutate(c,done,gate)
   with patch.object(ops,'validate_base',side_effect=lambda c,s,fresh=False: self.assertEqual(c['kind'],'scores')):
    if passes:self.assertTrue(ops.validate(c,root))
    else:
     with self.assertRaises((AssertionError,KeyError)):ops.validate(c,root)
 def test_likelihood(self):self.case(passes=True)
 def test_geometry(self):self.case(lambda c,d,g:c.update(kind='geometry'),True)
 def test_no_rescore(self):self.case(lambda c,d,g:c.update(kind='scores'))
 def test_active_original(self):self.case(lambda c,d,g:d.write_text(json.dumps({'status':'running'})))
 def test_wrong_prefix_hash(self):self.case(lambda c,d,g:c.update(prefix_gate_sha256='bad'))
 def test_changed_original_result(self):self.case(lambda c,d,g:(Path(c['original_config']).parent/'old-output/coco1000.json').write_text('changed'))
 def test_wrong_benchmark_path(self):self.case(lambda c,d,g:c.update(likelihood_benchmarks='different/benchmarks'))
 def test_reused_output(self):self.case(lambda c,d,g:c.update(output=str(Path(c['original_config']).parent/'old-output')))
 def test_wrong_head(self):self.case(lambda c,d,g:c.update(head='other'))
 def test_error_message_not_exported(self):
  e=RuntimeError('evaluation worker failed:\nTraceback:\n  File "/tmp/example.py", line 12, in scoring\nFileNotFoundError: synthetic-sensitive-value')
  r=sanitized(e);b=json.dumps(r);self.assertNotIn('synthetic-sensitive-value',b);self.assertEqual(r[0]['worker_error_class'],'FileNotFoundError');self.assertEqual(r[0]['worker_frames'][0]['file'],'example.py')
 def test_real_runpy_wrapper(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);script=root/'fixture.py';script.write_text('import sys\nassert __name__=="__main__"\nassert sys.argv[1:]==["kept"]\nraise ValueError("synthetic-sensitive-value")\n');target=root/'error.json';p=subprocess.run([sys.executable,str(D/'public_eval_error.py'),str(target),str(script),'kept'],capture_output=True)
   self.assertNotEqual(p.returncode,0);r=json.loads(target.read_text());self.assertEqual(r['exceptions'][0]['error_class'],'ValueError');self.assertNotIn('synthetic-sensitive-value',target.read_text())
 def test_shell_only_missing_parts(self):
  s=(D/'missing_eval.slurm').read_text();body=s[s.index('case "$PART" in'):];self.assertNotIn('coco1000',body);self.assertNotIn('read_shock_score',body);self.assertIn('--benchmarks "$VLM_LIKELIHOOD_BENCHMARKS"',body);self.assertIn('--tasks geometry,centroid',body)
if __name__=='__main__':unittest.main()
