import hashlib,sys,tempfile,unittest
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,'/tmp/small-vlm-launch-20261112/finish-114-115-116-a01/68/posttrain/n-midswitch/evaluation/package')
from resume_contract import verify_files
class ResumeRecords(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.p=self.root/'scores.json';self.p.write_bytes(b'{"count":1000}\n');self.rows=[dict(relative=self.p.name,bytes=self.p.stat().st_size,sha256=hashlib.sha256(self.p.read_bytes()).hexdigest())]
 def tearDown(self):self.tmp.cleanup()
 def test_exact_reuse(self):self.assertTrue(verify_files(self.root,self.rows))
 def test_same_length_corruption_rejected(self):
  self.p.write_bytes(b'{"count":9000}\n')
  with self.assertRaises(AssertionError):verify_files(self.root,self.rows)
 def test_truncation_rejected(self):
  self.p.write_bytes(b'{}')
  with self.assertRaises(AssertionError):verify_files(self.root,self.rows)
 def test_missing_rejected(self):
  self.p.unlink()
  with self.assertRaises(AssertionError):verify_files(self.root,self.rows)
 def test_symlink_rejected(self):
  other=self.root/'other.json';self.p.rename(other);self.p.symlink_to(other)
  with self.assertRaises(AssertionError):verify_files(self.root,self.rows)
 def test_duplicate_rejected(self):
  with self.assertRaises(AssertionError):verify_files(self.root,self.rows*2)
 def test_path_escape_rejected(self):
  with self.assertRaises(AssertionError):verify_files(self.root,[dict(self.rows[0],relative='../scores.json')])
class EvaluationCoverage(unittest.TestCase):
 def row(self,path,geometry):
  return dict(config=dict(head='fixture',self_distill_path=path),**{'completion.json':dict(status='passed',exit_code=0,head='fixture'),'evaluation-validation.json':dict(status='passed',caption_count=300,coco_images=1000,recap_images=256,likelihood_items=dict(pope=9000,sugarcrepe=7511,imagenet100_zeroshot=1000),geometry_and_centroid=geometry)})
 def check(self,row):
  sys.path.insert(0,'/tmp/small-vlm-launch-20261112/finish-114-115-116-a01')
  import downstream_ops
  return downstream_ops.passed(row,'evaluation')
 def test_single_requires_centroid(self):
  with self.assertRaises(AssertionError):self.check(self.row('single',False))
 def test_complete_single_accepted(self):self.assertTrue(self.check(self.row('single',True)))
 def test_existing_twopass_unaffected(self):self.assertTrue(self.check(self.row('two_pass',False)))
if __name__=='__main__':unittest.main()
