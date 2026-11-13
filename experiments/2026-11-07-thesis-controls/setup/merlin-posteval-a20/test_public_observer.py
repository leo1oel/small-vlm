"""Exercise the actual worker's Bash/Python exception wiring with synthetic inputs."""
import ast,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path

class PublicObserver(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.work=Path(self.tmp.name)
  package=Path(__file__).parent
  tree=ast.parse((package/'worker.py').read_text())
  calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='update' and any(k.arg=='BASH_ENV' for k in n.keywords)]
  self.assertEqual(len(calls),1)
  scope={'S':package,'W':self.work,'PY':Path(sys.executable),'str':str}
  values={k.arg:eval(compile(ast.Expression(k.value),'<worker-env>','eval'),scope) for k in calls[0].keywords}
  self.env=dict(os.environ,**values)
  self.receipt=Path(self.env['VLM_PUBLIC_EXCEPTION_FILE'])
 def run_script(self,text):
  script=self.work/'fixture.py';script.write_text(text)
  return subprocess.run(['bash','-c','python -u "$1" expected-argument','bash',str(script)],env=self.env,capture_output=True,text=True)
 def test_success_preserves_arguments_and_exit(self):
  p=self.run_script('import json,sys\nprint(json.dumps(sys.argv[1:]))\n')
  self.assertEqual(p.returncode,0);self.assertEqual(json.loads(p.stdout),['expected-argument']);self.assertFalse(self.receipt.exists())
 def test_exception_receipt_has_type_and_frames_without_values(self):
  p=self.run_script("raise ValueError('synthetic-private-detail')\n")
  self.assertNotEqual(p.returncode,0)
  rows=[json.loads(x) for x in self.receipt.read_text().splitlines()];self.assertEqual(len(rows),1)
  self.assertEqual(rows[0]['error_class'],'ValueError');self.assertTrue(rows[0]['frames'])
  self.assertNotIn('synthetic-private-detail',self.receipt.read_text())

if __name__=='__main__':unittest.main()
