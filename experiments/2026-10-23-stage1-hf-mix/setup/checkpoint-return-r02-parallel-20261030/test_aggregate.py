import tempfile,unittest,json,copy
from pathlib import Path
from aggregate import merge_records
class T(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.sha='a'*64;self.orig={'experiment':'e','runs':[{'run':'a-s42','source':'/source','checkpoints':[]}]};self.records=[]
  for step in [1,2]:
   n=f'id-{step}.json';(self.p/n).write_text(json.dumps({'files':{'model.safetensors':{'size':3}}}));self.orig['runs'][0]['checkpoints'].append({'step':step,'identity':n,'known_sha256':{'model.safetensors':self.sha}})
   self.records.append({'run':'a-s42','experiment':'e','runner':'seed','container':'data','prefix':'yiming/small-vlm/runs/seed/e/a-s42','source':'/source','checkpoints':{f'checkpoint-{step}':{'optimizer':False,'files':{'model.safetensors':{'blob':f'yiming/small-vlm/runs/seed/e/a-s42/checkpoint-{step}/model.safetensors','bytes':3,'sha256':self.sha}}}}})
 def tearDown(self):self.tmp.cleanup()
 def test_complete(self):r,n=merge_records(self.orig,self.records,self.p);self.assertEqual(n,6);self.assertEqual(len(r['a-s42']['checkpoints']),2)
 def test_overlap(self):self.assertRaises(AssertionError,merge_records,self.orig,self.records+self.records[:1],self.p)
 def test_missing(self):self.assertRaises(AssertionError,merge_records,self.orig,self.records[:1],self.p)
 def test_sha_mismatch(self):self.records[0]['checkpoints']['checkpoint-1']['files']['model.safetensors']['sha256']='b'*64;self.assertRaises(AssertionError,merge_records,self.orig,self.records,self.p)
 def test_optimizer_refused(self):self.records[0]['checkpoints']['checkpoint-1']['optimizer']=True;self.assertRaises(AssertionError,merge_records,self.orig,self.records,self.p)
 def test_path_mismatch(self):self.records[0]['prefix']='wrong';self.assertRaises(AssertionError,merge_records,self.orig,self.records,self.p)
if __name__=='__main__':unittest.main()
