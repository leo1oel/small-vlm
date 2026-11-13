import json,tempfile,unittest
from pathlib import Path
from contract_eval import training_targets,validate_training,checkpoint_targets,sha,HEAD,HEAD65

class Dependencies(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.config=dict(root=str(self.root),training_completions={},dependencies={})
  for arm,(worker,head) in training_targets(self.root).items():
   worker.mkdir(parents=True)
   files={'training-complete.json':dict(status='passed',head=head,arm=arm,global_step=22667,train_gpus=4),'completion.json':dict(status='passed',exit_code=0,head=head),'checkpoint-inventory.json':dict(status='passed',optimizer_return=False,checkpoints=[dict(step=s) for s in [1000,2500,5000,10000,22667]]),arm+'-training-verification.json':dict(status='passed',metrics_rows=22667),'train-'+arm+'-post-warmup-gate.json':dict(status='passed',step=880,window=[681,880],median_window=[700,880])}
   for name,data in files.items():(worker/name).write_text(json.dumps(data));self.config['dependencies'][str(worker/name)]=sha(worker/name)
   p=worker.parent/'submission.json';p.write_text(json.dumps(dict(job_id='fixture-only')));self.config['dependencies'][str(p)]=sha(p)
   self.config['training_completions'][arm]=str(worker/'training-complete.json')
 def replace(self,arm,name,**fields):
  worker,_=training_targets(self.root)[arm];p=worker/name;d=json.loads(p.read_text());d.update(fields);p.write_text(json.dumps(d));self.config['dependencies'][str(p)]=sha(p)
 def test_both_scientific_heads_are_required(self):
  validate_training(self.config)
  heads={h for w,h in training_targets(self.root).values()};self.assertEqual(heads,{HEAD,HEAD65})
 def test_sma65_cannot_claim_sma66_head(self):
  self.replace('n-twopass-sep','training-complete.json',head=HEAD)
  with self.assertRaises(AssertionError):validate_training(self.config)
 def test_failed_formal_rejected(self):
  self.replace('n-none-twopass','completion.json',status='failed',exit_code=2)
  with self.assertRaises(AssertionError):validate_training(self.config)
 def test_missing_native_receipt_rejected(self):
  self.config['dependencies'].pop(next(p for p in self.config['dependencies'] if p.endswith('/submission.json')))
  with self.assertRaises(AssertionError):validate_training(self.config)
 def test_incomplete_metrics_rejected(self):
  self.replace('n-reader-joint','n-reader-joint-training-verification.json',metrics_rows=22666)
  with self.assertRaises(AssertionError):validate_training(self.config)
 def test_failed_guard_rejected(self):
  self.replace('n-twopass-rsep','train-n-twopass-rsep-post-warmup-gate.json',status='failed')
  with self.assertRaises(AssertionError):validate_training(self.config)
 def test_exact_checkpoint_mapping(self):
  targets=checkpoint_targets(self.root)
  self.assertEqual(len(set(targets.values())),6)
  self.assertIn('/2026-11-07-twopass-reader/n-twopass-sep/',targets['p+r-two-pass'])
  self.assertIn('/2026-11-07-thesis-controls/n-twopass-rsep/',targets['p+sep-two-pass'])

if __name__=='__main__':unittest.main()
