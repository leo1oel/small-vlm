import hashlib,json,shutil,tempfile,unittest
from pathlib import Path
import bootstrap
class BootstrapTests(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.p=Path(self.t.name);(self.p/'configs').mkdir();self.c=self.p/'control';self.c.mkdir();shutil.copyfile(Path(bootstrap.__file__),self.p/'bootstrap.py')
 def prepare(self,source):
  (self.p/'worker.py').write_text(source);c=dict(control=str(self.c),sources={n:hashlib.sha256((self.p/n).read_bytes()).hexdigest() for n in ('bootstrap.py','worker.py')});p=self.p/'configs/x.json';p.write_text(json.dumps(c));(self.c/'submission.json').write_text(json.dumps(dict(job_id='a'*16,config_sha256=hashlib.sha256(p.read_bytes()).hexdigest())));return p
 def test_success(self):
  self.assertEqual(bootstrap.execute(self.prepare('raise SystemExit(0)')),0);self.assertTrue((self.c/'bootstrap-start.json').exists())
 def test_failure_is_sanitized(self):
  self.assertEqual(bootstrap.execute(self.prepare("raise OSError('do-not-log-this-private-value')")),2);r=(self.c/'bootstrap-error-public.json').read_text();self.assertNotIn('do-not-log',r);self.assertEqual(json.loads(r)['error_class'],'OSError')
 def test_changed_worker_rejected(self):
  p=self.prepare('raise SystemExit(0)');(self.p/'worker.py').write_text('raise SystemExit(99)');self.assertEqual(bootstrap.execute(p),2);self.assertFalse((self.c/'bootstrap-start.json').exists())
 def test_existing_worker_rejected(self):
  p=self.prepare('raise SystemExit(0)');(self.c/'worker').mkdir();self.assertEqual(bootstrap.execute(p),2)
 def test_no_consumed_replay(self):
  p=self.prepare('raise SystemExit(0)');bootstrap.execute(p)
  with self.assertRaises(FileExistsError):bootstrap.execute(p)
if __name__=='__main__':unittest.main()
