import tempfile,unittest,json,shutil,os
from pathlib import Path
from unittest.mock import patch
from checkpoint_cache import copy_one,stage,verify,stamp,sha
class T(unittest.TestCase):
 def setUp(self):self.t=tempfile.TemporaryDirectory();self.b=Path(self.t.name);self.s=self.b/'source';self.s.mkdir();self.d=self.b/'local';self.identity=self.b/'identity.json'
 def tearDown(self):self.t.cleanup()
 def setup_files(self):
  for n,b in [('model.safetensors',bytes(range(256))*500),('config.json',b'{"size":1}'),('checkpoint_complete.json',b'{"global_step":1000}')]: (self.s/n).write_bytes(b)
  self.c=dict(path=str(self.s),files={p.name:stamp(p) for p in self.s.iterdir()},config_sha256=sha(self.s/'config.json'),marker_sha256=sha(self.s/'checkpoint_complete.json'));self.identity.write_text(json.dumps(self.c))
 def run_stage(self):
  with patch('checkpoint_cache.subprocess.check_output',return_value=json.dumps({'filesystems':[{'fstype':'overlay','source':'overlay','target':'/'}]})),patch('checkpoint_cache.shutil.disk_usage',return_value=shutil._ntuple_diskusage(1<<40,0,1<<40)):return stage(self.d,self.identity)
 def test_bytes_and_reuse(self):
  self.setup_files();r=self.run_stage();self.assertTrue(r['local_full_sha_rechecked']);self.assertEqual(r,self.run_stage());self.assertEqual((self.d/'model.safetensors').read_bytes(),(self.s/'model.safetensors').read_bytes())
 def test_changed_source(self):
  self.setup_files();(self.s/'model.safetensors').write_bytes(b'changed')
  with self.assertRaises(AssertionError):self.run_stage()
  self.assertFalse((self.d/'verified.json').exists())
 def test_corrupted_local_not_published(self):
  self.setup_files();d=self.b/'one';p=self.s/'model.safetensors'
  with self.assertRaises(AssertionError):copy_one(p,d,stamp(p),lambda t:t.write_bytes(b'bad'))
  self.assertFalse(d.exists());self.assertTrue(d.with_name('one.partial').exists())
 def test_source_changes_during_copy(self):
  self.setup_files();d=self.b/'one';p=self.s/'model.safetensors'
  with self.assertRaises(AssertionError):copy_one(p,d,stamp(p),lambda t:os.utime(p,None))
  self.assertFalse(d.exists())
 def test_partial_refused(self):
  self.setup_files();self.d.mkdir()
  with self.assertRaises(AssertionError):self.run_stage()
 def test_cache_modified(self):
  self.setup_files();self.run_stage();os.utime(self.d/'model.safetensors',None)
  with self.assertRaises(AssertionError):self.run_stage()
 def test_workers_bound(self):
  self.setup_files()
  with self.assertRaises(AssertionError):stage(self.d,self.identity,9)
 def test_symlink_refused(self):
  self.setup_files();q=self.b/'link';q.symlink_to(self.s/'model.safetensors')
  with self.assertRaises(AssertionError):copy_one(q,self.b/'one',stamp(q))
 def test_existing_destination_not_overwritten(self):
  self.setup_files();p=self.s/'model.safetensors';d=self.b/'one';d.write_bytes(b'old')
  with self.assertRaises(AssertionError):copy_one(p,d,stamp(p))
  self.assertEqual(d.read_bytes(),b'old')
 def test_ranges_bounded_and_full_sha(self):
  import threading,time
  import checkpoint_cache as cache
  self.setup_files();p=self.s/'model.safetensors';counts=[0,0];lock=threading.Lock();original=cache.read_range
  def measured(*args):
   with lock:counts[0]+=1;counts[1]=max(counts)
   try:time.sleep(.002);return original(*args)
   finally:
    with lock:counts[0]-=1
  with patch('checkpoint_cache.read_range',side_effect=measured):
   r=copy_one(p,self.b/'one',stamp(p),workers=4,chunk_bytes=1024)
  self.assertLessEqual(counts[1],4);self.assertGreater(counts[1],1);self.assertEqual(r['sha256'],sha(p));self.assertEqual(r['bytes'],p.stat().st_size)
 def test_short_range_retains_partial(self):
  self.setup_files();p=self.s/'model.safetensors'
  with patch('checkpoint_cache.read_range',return_value=b'bad'):
   with self.assertRaises(AssertionError):copy_one(p,self.b/'one',stamp(p))
  self.assertTrue((self.b/'one.partial').exists());self.assertFalse((self.b/'one').exists())
 def test_interrupt_retains_partial(self):
  self.setup_files();p=self.s/'model.safetensors'
  with patch('checkpoint_cache.read_range',side_effect=InterruptedError()):
   with self.assertRaises(InterruptedError):copy_one(p,self.b/'one',stamp(p))
  self.assertTrue((self.b/'one.partial').exists());self.assertFalse((self.b/'one').exists())
if __name__=='__main__':unittest.main()
class Stage1(T):
 def test_vision_config(self):
  self.setup_files();(self.s/'config.json').rename(self.s/'vision_distill_config.json');self.c.update(config_filename='vision_distill_config.json',files={p.name:stamp(p) for p in self.s.iterdir()});self.identity.write_text(json.dumps(self.c));r=self.run_stage();self.assertTrue(r['local_full_sha_rechecked'])
