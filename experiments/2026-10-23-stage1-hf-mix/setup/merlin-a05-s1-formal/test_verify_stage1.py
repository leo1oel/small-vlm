import json,tempfile,unittest
from pathlib import Path
from verify_stage1 import validate

class Stage1GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name);self.cp=self.out/'checkpoint-4';self.cp.mkdir()
        self.files={
            'trainer_state.json':dict(global_step=4,log_history=[dict(step=i,loss=.4,grad_norm=.1) for i in range(1,5)]),
            'checkpoint_complete.json':dict(global_step=4,world_size=1),
            'vision_distill_config.json':dict(training_contract=dict(max_steps=12520,seed=42,world_size=1,per_device_train_batch_size=128,gradient_accumulation_steps=8,bf16=True,fp16=False,warmup_steps=376,language_model_lr=3e-4,connector_lr=1e-3),dataset_mixture=dict(weights=dict(imagenet=.25,cc12m=.25,places365=.25,docmatix=.125,websight=.125),micro_batches_per_rank=100160,total_expected_images_global=12820480,exclusion=dict(sha256='fixed',count=7004909,hamming_radius=2))),
            'hf_stream_state_rank0.json':dict(topology=dict(world_size=1,batch_size=128),loader_state=dict(micro_batches=32,stats={}))}
        self.save()
    def save(self):
        for n,d in self.files.items():(self.cp/n).write_text(json.dumps(d))
    def test_valid(self):self.assertEqual(validate(self.out,1,4,'fixed')['status'],'passed')
    def test_reject_short_horizon(self):
        self.files['vision_distill_config.json']['training_contract']['max_steps']=4;self.save()
        with self.assertRaises(AssertionError):validate(self.out,1,4,'fixed')
    def test_reject_wrong_exclusion(self):
        with self.assertRaises(AssertionError):validate(self.out,1,4,'other')
    def test_reject_missing_rank_state(self):
        (self.cp/'hf_stream_state_rank0.json').unlink()
        with self.assertRaises(FileNotFoundError):validate(self.out,1,4,'fixed')
    def test_reject_wrong_micro_batches(self):
        self.files['hf_stream_state_rank0.json']['loader_state']['micro_batches']=8;self.save()
        with self.assertRaises(AssertionError):validate(self.out,1,4,'fixed')
    def test_reject_nonfinite_gradient(self):
        self.files['trainer_state.json']['log_history'][0]['grad_norm']=float('nan');self.save()
        with self.assertRaises(AssertionError):validate(self.out,1,4,'fixed')
if __name__=='__main__':unittest.main()
