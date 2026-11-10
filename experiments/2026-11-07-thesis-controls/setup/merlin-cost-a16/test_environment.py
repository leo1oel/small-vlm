import ast,hashlib,os,tempfile,unittest
from pathlib import Path
from offline_config_preflight import cache_environment
class CacheEnvironmentTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name);p=self.root/'models-eval-inputs.json';p.write_text('{}');home='/tmp/small-vlm-inputs/'+hashlib.sha256(p.read_bytes()).hexdigest()+'/hf';self.env=dict(HF_HOME=home,VLM_HF_HOME=home,HF_HUB_CACHE=home+'/hub',HUGGINGFACE_HUB_CACHE=home+'/hub',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 def test_verified_local_cache_bound(self):self.assertEqual(str(cache_environment(self.root,self.env)),self.env['HF_HOME'])
 def test_old_missing_alias_rejected(self):
  self.env.pop('HF_HOME')
  with self.assertRaises(KeyError):cache_environment(self.root,self.env)
 def test_legacy_cache_override_rejected(self):
  self.env['TRANSFORMERS_CACHE']='/elsewhere'
  with self.assertRaises(AssertionError):cache_environment(self.root,self.env)
 def test_network_or_other_cache_rejected(self):
  for key,val in [('HF_HOME','/elsewhere'),('HF_HUB_CACHE','/elsewhere'),('HF_HUB_OFFLINE','0')]:
   with self.assertRaises(AssertionError):cache_environment(self.root,dict(self.env,**{key:val}))
 def test_actual_worker_exports_before_direct_child(self):
  text=(Path(__file__).parent/'worker.py').read_text();tree=ast.parse(text);updates=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='update'];keys=[{k.arg for k in n.keywords} for n in updates];self.assertTrue(any({'HF_HOME','VLM_HF_HOME','HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE'}<=k for k in keys));self.assertLess(text.index('HF_HOME=str'),text.index("run('inference-cost'"));self.assertIn("os.environ.pop('TRANSFORMERS_CACHE',None)",text)
if __name__=='__main__':unittest.main()
