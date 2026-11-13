import json,tempfile,unittest
from pathlib import Path
from preparation_budget import audit,EXPERIMENTS

class BudgetTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.r=Path(self.tmp.name)
 def write(self,path,value):
  p=self.r/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value)+'\n');return p
 def job(self,name='p',kind='train',stage=None,terminal=None):
  c=Path('setup')/EXPERIMENTS[0]/'a07-formal/jobs'/name
  self.write(c/'submission.json',dict(kind=kind,arm='n-twopass',job_id='fixture'))
  if stage:self.write(c/'worker/phases.jsonl',dict(event='start',phase=stage))
  if terminal:self.write(c/'worker/completion.json',dict(status=terminal,exit_code=0 if terminal=='passed' else 2))
  return c
 def hf(self,ready=False):
  c=Path('setup/hf-delivery-20261108/a06/jobs/upload-models-a06');(self.r/c).mkdir(parents=True)
  if ready:self.write(c/'nas-staging-complete.json',dict(status='passed',full_sha256_verified=True,nas_source_payload_reads_finished=True,subsequent_source_access='stat only',nas_streams=4,strict_identity_reuse=True,batches=[{}]*16,bytes=61397566567,files=160))
 def test_no_existing_pool(self):self.assertEqual(audit(self.r)['total_source_streams'],8)
 def test_queued_reserves_eight(self):
  self.job();r=audit(self.r);self.assertEqual(r['status'],'passed');self.assertEqual(r['total_source_streams'],16)
 def test_two_queued_gpu_pools_block_a_third(self):
  self.job('p');self.job('pr');r=audit(self.r)
  self.assertEqual(r['status'],'waiting-for-existing-preparation');self.assertEqual(r['existing_reserved_source_streams'],16);self.assertEqual(r['source_pools_after_submission'],3)
 def test_hf_releases_then_two_gpu_pools_allowed(self):
  self.hf(True);self.job();r=audit(self.r)
  self.assertEqual(r['status'],'passed');self.assertEqual(r['total_source_streams'],16);self.assertEqual(r['limit'],16)
 def test_unknown_submission_reserves_eight(self):
  c=self.job();(self.r/c/'submission.json').unlink();self.write(c/'submit-invoked.json',{})
  self.assertEqual(audit(self.r)['existing_reserved_source_streams'],8)
 def test_hf_four_plus_new_eight(self):
  self.hf();r=audit(self.r);self.assertEqual(r['status'],'passed');self.assertEqual(r['total_source_streams'],12)
 def test_third_pool_rejected(self):
  self.hf();self.job();self.assertEqual(audit(self.r,4)['status'],'waiting-for-existing-preparation')
 def test_training_copies_done(self):
  self.job(stage='train-n-twopass');self.hf();self.assertEqual(audit(self.r)['total_source_streams'],12)
 def test_model_phase_still_reserved(self):
  self.job(stage='models-eval-cache');self.assertEqual(audit(self.r)['existing_reserved_source_streams'],8)
 def test_terminal_is_not_polled(self):
  self.job(terminal='failed');r=audit(self.r);self.assertEqual(r['status'],'passed');self.assertEqual(r['native_queries'],0)
 def test_hf_full_local_stage_releases(self):
  self.hf(True);self.assertEqual(audit(self.r)['total_source_streams'],8)
 def test_partial_hf_marker_rejected(self):
  self.hf(True);p=self.r/'setup/hf-delivery-20261108/a06/jobs/upload-models-a06/nas-staging-complete.json';d=json.loads(p.read_text());d['files']=159;p.write_text(json.dumps(d))
  with self.assertRaises(AssertionError):audit(self.r)
 def test_preserved_old_cpu_packaging_still_reserves_eight(self):
  (self.r/'setup/hf-delivery-20261108/resume-a01/jobs/package-resume-a01').mkdir(parents=True)
  self.assertEqual(audit(self.r)['existing_reserved_source_streams'],8)
 def test_new_cpu_packaging_can_overlap_one_gpu_preparation(self):
  (self.r/'setup/hf-delivery-20261108/resume-a02/jobs/package-resume-a02').mkdir(parents=True)
  self.assertEqual(audit(self.r)['total_source_streams'],12)
  self.assertEqual(audit(self.r)['status'],'passed')
 def test_third_pool_with_new_cpu_packaging_rejected(self):
  (self.r/'setup/hf-delivery-20261108/resume-a02/jobs/package-resume-a02').mkdir(parents=True);self.job()
  self.assertEqual(audit(self.r,4)['status'],'waiting-for-existing-preparation')
 def test_resume_upload_reserves_four(self):
  (self.r/'setup/hf-delivery-20261108/resume-upload-a01/jobs/upload-resume-a01').mkdir(parents=True)
  self.assertEqual(audit(self.r)['total_source_streams'],12)
  self.assertEqual(audit(self.r)['status'],'passed')
 def test_resume_upload_terminal_releases(self):
  self.write('setup/hf-delivery-20261108/resume-upload-a01/jobs/upload-resume-a01/completion.json',dict(status='passed'))
  self.assertEqual(audit(self.r)['existing_reserved_source_streams'],0)
 def test_evaluation_and_judge_release_after_local_stage(self):
  self.job('eval','smoke-evaluation','tier-a-scores');self.job('judge','smoke-judge','judge');self.job('comparator','comparator','tier-a-scores')
  self.assertEqual(audit(self.r)['existing_reserved_source_streams'],0)

if __name__=='__main__':unittest.main()
