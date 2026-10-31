from pathlib import Path
import ast, contextlib, copy, hashlib, importlib.util, io, json, subprocess, sys, tempfile, unittest
from unittest import mock
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p))
import input_cache
spec=importlib.util.spec_from_file_location('recovery_submit',p/'submit.py'); sub=importlib.util.module_from_spec(spec);spec.loader.exec_module(sub)
class RecoveryTests(unittest.TestCase):
 def fixture(self,base):
  setup=base/'setup';(setup/'configs').mkdir(parents=True);(setup/'manifests').mkdir()
  prev=base/'previous.json';prev.write_text(json.dumps({'status':'failed','phase':'cache-recap-inputs','error_class':'TimeoutError','head':'approved'}))
  cfg={'pr':80,'gpus':0,'cpus':32,'kind':'prepare-exclusion','head':'approved','repo':'fixture','control':str(base/'job'),'sources':{},'predecessor_completion':str(prev),'predecessor_completion_sha256':sub.sha(prev)}
  path=setup/'configs/a02.json';path.write_text(json.dumps(cfg));(setup/'manifests/a02.yaml').write_text('{}')
  return path,cfg,prev
 def check_out(self,cmd,**kwargs):return 'approved\n' if cmd[-1]=='HEAD' else ''
 def test_rejects_bad_predecessor_and_gpu(self):
  for change in ['gpus','phase','status','head','hash']:
   with self.subTest(change=change),tempfile.TemporaryDirectory() as t:
    path,cfg,prev=self.fixture(Path(t))
    if change=='gpus':cfg['gpus']=4
    elif change=='hash':cfg['predecessor_completion_sha256']='0'*64
    else:
     d=json.loads(prev.read_text());d[change]='wrong';prev.write_text(json.dumps(d));cfg['predecessor_completion_sha256']=sub.sha(prev)
    path.write_text(json.dumps(cfg))
    with mock.patch.object(sub.subprocess,'run') as run, self.assertRaises(AssertionError):sub.submit(path)
    run.assert_not_called();self.assertFalse(Path(cfg['control']).exists())
 def test_exactly_once_success_unknown_timeout(self):
  for mode in ['success','unknown','timeout']:
   with self.subTest(mode=mode),tempfile.TemporaryDirectory() as t:
    path,cfg,_=self.fixture(Path(t))
    result=subprocess.CompletedProcess([],0,'https://ml.tiktok-row.net/development/instance/jobs/0123456789abcdef' if mode=='success' else 'unknown','')
    effect=subprocess.TimeoutExpired('fixture',180) if mode=='timeout' else None
    with mock.patch.object(sub.subprocess,'check_output',side_effect=self.check_out),mock.patch.object(sub.subprocess,'run',return_value=result,side_effect=effect) as run,contextlib.redirect_stdout(io.StringIO()):
     if mode=='success':self.assertEqual(sub.submit(path)['gpus'],0)
     else:
      with self.assertRaises((RuntimeError,subprocess.TimeoutExpired)):sub.submit(path)
     with self.assertRaises(FileExistsError):sub.submit(path)
    self.assertEqual(run.call_count,1);self.assertTrue((Path(cfg['control'])/'submit-invoked.json').is_file())
 def test_free_disk_is_published_without_changing_copy(self):
  with tempfile.TemporaryDirectory() as t:
   base=Path(t);source=base/'source';source.write_bytes(b'fixture')
   manifest=base/'manifest.json';manifest.write_text(json.dumps({'files':[{'source':str(source),'relative':'data','bytes':7,'sha256':hashlib.sha256(b'fixture').hexdigest()}]}))
   original=input_cache.copy_files
   def copying(root,files,**kw):
    kw['progress']({'copied_bytes':0,'total_bytes':7})
    return original(root,files,**kw)
   out=io.StringIO()
   with mock.patch.object(input_cache,'read_json_command',return_value={'filesystems':[{'fstype':'ext4','source':'/dev/local','target':'/tmp'}]}),mock.patch.object(input_cache.shutil,'disk_usage',return_value=mock.Mock(free=1<<40)),mock.patch.object(input_cache,'copy_files',side_effect=copying),contextlib.redirect_stdout(out):
    result=input_cache.stage_models(base/'cache',manifest)
   row=json.loads(out.getvalue().splitlines()[0]);self.assertEqual(row['free_bytes'],1<<40);self.assertEqual(result['status'],'passed')
   self.assertEqual((base/'cache/data').read_bytes(),b'fixture')

for f in p.glob('*.py'):ast.parse(f.read_bytes())
cfg=json.loads((p/'configs/prepare-exclusion-a02.json').read_text())
for name,sha in cfg['sources'].items():assert sub.sha(p/name)==sha,name
assert cfg['gpus']==0 and cfg['recap_cache_timeout_seconds']==28800 and cfg['timeout_seconds']==43100
# All approved scientific calls and the cache integrity implementation are untouched.
a=ast.parse((p.parent/'merlin-a01/worker.py').read_text());b=ast.parse((p/'worker.py').read_text())
for node in a.body:
 if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name!='cache':
  new=next(x for x in b.body if isinstance(x,type(node)) and x.name==node.name);assert ast.dump(node)==ast.dump(new),node.name
assert (p/'ranged_copy.py').read_bytes()==(p.parent/'merlin-a01/ranged_copy.py').read_bytes()
suite=unittest.defaultTestLoader.loadTestsFromName('test_ranged_copy');suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(RecoveryTests))
result=unittest.TextTestRunner(verbosity=2).run(suite)
assert result.wasSuccessful()
receipt={'status':'passed','tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'real_scheduler_calls':0,'scientific_functions_unchanged':True,'copy_integrity_code_unchanged':True,'predecessor_and_cpu_only_gates':True,'native_submission_one_shot':True,'source_hashes_verified':True,'config_sha256':sub.sha(p/'configs/prepare-exclusion-a02.json')}
(p/'local-validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
