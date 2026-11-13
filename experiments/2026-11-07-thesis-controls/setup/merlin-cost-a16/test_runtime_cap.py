import contextlib,hashlib,io,tempfile,threading,time,unittest
from pathlib import Path
from unittest.mock import patch
import runtime_stage as m
class RuntimeCap(unittest.TestCase):
 def fixture(self):
  t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);d=Path(t.name);s=d/'source';s.write_bytes(bytes(range(256))*4097);return s,d/'copy',hashlib.sha256(s.read_bytes()).hexdigest()
 def copy(self,s,d,h,**kw):
  with contextlib.redirect_stdout(io.StringIO()):return m.copy_runtime_archive(s,d,h,range_bytes=65536,buffer_bytes=4096,**kw)
 def test_default_bound_and_bytes(self):
  s,d,h=self.fixture();active=peak=0;lock=threading.Lock();orig=m.os.pread
  def read(*a):
   nonlocal active,peak
   with lock:active+=1;peak=max(peak,active)
   try:time.sleep(.001);return orig(*a)
   finally:
    with lock:active-=1
  with patch.object(m.os,'pread',read):r=self.copy(s,d,h)
  self.assertEqual(s.read_bytes(),d.read_bytes());self.assertEqual(r['workers'],8);self.assertGreater(peak,1);self.assertLessEqual(peak,8)
 def test_ninth_reader_rejected(self):
  s,d,h=self.fixture()
  with self.assertRaises(ValueError):self.copy(s,d,h,workers=9)
  self.assertFalse(d.exists())
 def test_hash_corruption_rejected(self):
  s,d,h=self.fixture()
  with self.assertRaises(RuntimeError):self.copy(s,d,'0'*64)
  self.assertTrue(d.exists())
 def test_partial_preserved(self):
  s,d,h=self.fixture();d.write_bytes(b'partial')
  with self.assertRaises(FileExistsError):self.copy(s,d,h)
  self.assertEqual(d.read_bytes(),b'partial')
 def test_short_read_rejected(self):
  s,d,h=self.fixture()
  with patch.object(m.os,'pread',return_value=b''),self.assertRaises(RuntimeError):self.copy(s,d,h)
if __name__=='__main__':unittest.main()
