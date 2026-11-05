"""CPU-only negative fixtures for the narrowly scoped post-hoc audit."""
import contextlib,copy,hashlib,io,json,runpy,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
D=Path(__file__).parent;REFERENCE=b'fixed synthetic comparison bytes';DIGEST=hashlib.sha256(REFERENCE).hexdigest()
class AuditFixtures(unittest.TestCase):
 def exercise(self,change=None,passes=False):
  with tempfile.TemporaryDirectory() as t:
   base=Path(t);config=base/'configs/task.json';config.parent.mkdir();worker=base/'job/worker';worker.mkdir(parents=True)
   c={'pr':89,'kind':'two-pass','arm':'n-selfdistill-own','step':1000,'head':'approved','control':str(base/'job'),'checkpoint_manifests':['cp.json']};done={'head':'approved','status':'failed','exit_code':2,'error_class':'FileNotFoundError','child_exit_code':0,'phase':'two-pass','frames':[{'file':'closeout_ops.py','function':'score_gate'}]};phase={'phase':'two-pass','event':'exit','exit_code':0};cache={'status':'passed','full_sha256_verified':True,'manifest_sha256':'manifest','local_root':'/local/cp'}
   data={'c':c,'done':done,'phase':phase,'cache':cache,'git_head':'1e20ab67c581d1ef1b8d8abe9deef7ed971559e1','ref_sha':DIGEST}
   if change:change(data)
   for p,obj in [(config,c),(worker/'completion.json',done),(worker/'checkpoint-cache.json',cache)]:p.write_text(json.dumps(obj))
   (worker/'phases.jsonl').write_text(json.dumps(phase)+'\n')
   calls=[];module=types.ModuleType('closeout_ops')
   module.read=lambda p:json.loads(Path(p).read_text())
   module.sha=lambda p:'manifest' if str(p).endswith('cp.json') else data['ref_sha'] if str(p).endswith('coco1000.json.gz') else hashlib.sha256(Path(p).read_bytes()).hexdigest()
   module.validate=lambda config,setup:calls.append('validate')
   def evaluation_gate(conf,cp):
    assert conf['repo'].endswith('pr94-metrics-a01') and cp=='/local/cp';calls.append('gate');return {'status':'passed','head':'approved','files':[]}
   module.evaluation_gate=evaluation_gate
   def create(p,d):
    with Path(p).open('x') as f:json.dump(d,f)
   module.create=create
   def git(cmd,**kwargs):return (data['git_head']+'\n') if cmd[-2:]==['rev-parse','HEAD'] else REFERENCE
   text=(D/'audit_pr89_reference.py').read_text().replace('d61ff5def3a7e50a177e5068d31e39b68e9feec426ad05e1f89dfacfa06e848c',DIGEST)
   fixture=base/'audit_fixture.py';fixture.write_text(text)
   with patch.dict(sys.modules,{'closeout_ops':module}),patch.object(sys,'argv',[str(fixture),str(config)]),patch('subprocess.check_output',side_effect=git),contextlib.redirect_stdout(io.StringIO()):
    if passes:runpy.run_path(str(fixture),run_name='__main__')
    else:
     with self.assertRaises(AssertionError):runpy.run_path(str(fixture),run_name='__main__')
   out=worker/'evaluation-gate-recovery.json'
   self.assertEqual(out.exists(),passes);self.assertEqual(json.loads((worker/'completion.json').read_text()),done);self.assertIn('validate',calls)
   if passes:
    receipt=json.loads(out.read_text());self.assertFalse(receipt['new_gpu_work']);self.assertTrue(receipt['original_completion_preserved']);self.assertEqual(receipt['reference_sha256'],DIGEST)
   else:self.assertNotIn('gate',calls)
 def test_success(self):self.exercise(passes=True)
 def test_wrong_head(self):self.exercise(lambda d:d['done'].update(head='other'))
 def test_wrong_error(self):self.exercise(lambda d:d['done'].update(error_class='AssertionError'))
 def test_child_failed(self):self.exercise(lambda d:d['done'].update(child_exit_code=2))
 def test_wrong_frame(self):self.exercise(lambda d:d['done'].update(frames=[]))
 def test_wrong_last_phase(self):self.exercise(lambda d:d['phase'].update(exit_code=2))
 def test_unverified_checkpoint(self):self.exercise(lambda d:d['cache'].update(full_sha256_verified=False))
 def test_wrong_reference(self):self.exercise(lambda d:d.update(ref_sha='bad'))
 def test_wrong_reference_head(self):self.exercise(lambda d:d.update(git_head='bad'))
if __name__=='__main__':unittest.main()
