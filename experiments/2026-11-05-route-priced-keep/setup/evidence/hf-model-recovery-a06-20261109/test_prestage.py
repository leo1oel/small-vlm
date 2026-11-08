"""CPU fixtures for the single NAS phase and stat-only upload cache reuse."""
from pathlib import Path
import json, tempfile, unittest
from unittest.mock import patch
import hf_worker as w

class Prestage(unittest.TestCase):
 def fixture(self,p):
  batches=[]
  for i in range(2):
   src=p/f'source-{i}.bin';src.write_bytes(bytes([i+1])*10003)
   batches.append(dict(id=f'cp-{i}',files=[dict(relative=f'cp-{i}/model.bin',source=str(src),bytes=src.stat().st_size,sha256=w.file_sha(src),source_stat=w.identity(src))]))
  return dict(batches=batches,scope='synthetic')
 def test_full_stage_then_reuse_opens_no_nas_payload(self):
  with tempfile.TemporaryDirectory() as t,patch('hf_worker.local_disk',return_value={}):
   p=Path(t);cache=p/'cache';cache.mkdir();control=p/'control';control.mkdir();plan=self.fixture(p)
   staged=w.prestage_missing_batches(plan,cache,control,lambda *a,**k:None)
   ready=json.loads((control/'nas-staging-complete.json').read_text())
   self.assertEqual((ready['files'],ready['bytes']),(2,20006))
   self.assertEqual(ready['nas_streams'],4)
   self.assertTrue(ready['full_sha256_verified'] and ready['nas_source_payload_reads_finished'])
   sources={Path(x['source']) for b in plan['batches'] for x in b['files']};original=Path.open
   def guarded(path,*a,**k):
    if path in sources:raise AssertionError('NAS payload reopened after staging')
    return original(path,*a,**k)
   with patch.object(Path,'open',guarded),patch('ranged_copy.copy_files',side_effect=AssertionError('second copy')) as copy:
    for b in plan['batches']:
     dest=w.stage_batch(cache,b['files'],lambda *a,**k:None,reuse_only=True)
     self.assertEqual(dest,staged[b['id']])
     for x in b['files']:self.assertEqual(w.file_sha(dest/x['relative']),x['sha256'])
    copy.assert_not_called()
 def test_missing_cache_after_stage_never_triggers_new_copy(self):
  with tempfile.TemporaryDirectory() as t,patch('hf_worker.local_disk',return_value={}):
   p=Path(t);cache=p/'cache';cache.mkdir();plan=self.fixture(p)
   with patch('ranged_copy.copy_files') as copy:
    with self.assertRaises(AssertionError):w.stage_batch(cache,plan['batches'][0]['files'],lambda *a,**k:None,reuse_only=True)
    copy.assert_not_called()
 def test_failed_partial_stage_has_no_global_ready_receipt(self):
  with tempfile.TemporaryDirectory() as t,patch('hf_worker.local_disk',return_value={}):
   p=Path(t);cache=p/'cache';cache.mkdir();control=p/'control';control.mkdir();plan=self.fixture(p)
   plan['batches'][1]['files'][0]['sha256']='0'*64
   with self.assertRaises(ValueError):w.prestage_missing_batches(plan,cache,control,lambda *a,**k:None)
   self.assertFalse((control/'nas-staging-complete.json').exists())
   self.assertEqual(len(list(cache.rglob('complete.json'))),1)
 def test_capacity_checks_whole_remaining_payload_before_copy(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);cache=p/'cache';cache.mkdir();control=p/'control';control.mkdir();plan=self.fixture(p)
   with patch('hf_worker.local_disk',side_effect=AssertionError('capacity')) as disk,patch('ranged_copy.copy_files') as copy:
    with self.assertRaises(AssertionError):w.prestage_missing_batches(plan,cache,control,lambda *a,**k:None)
    disk.assert_called_once_with(cache,100_000_020_006);copy.assert_not_called()

if __name__=='__main__':unittest.main()
