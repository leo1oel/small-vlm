import json,tempfile,unittest
from pathlib import Path
from launch_gates import HEAD,SHARED_HEAD,EXCLUSION,sha,validate_evidence

class Stage2Gates(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.manifest=self.root/'all-inputs.json';self.manifest.write_text('{}')
        self.stage=self.root/'stage.json';self.stage.write_text(json.dumps(dict(status='passed',exit_code=0,head=SHARED_HEAD)))
        self.shared=self.root/'shared';self.shared.mkdir()
        self.ready=self.shared/'completion.json';self.ready.write_text(json.dumps(dict(status='passed',full_sha256_verified=True,manifest_sha256=sha(self.manifest),files=15765,bytes=585613985799)))
        self.done=self.root/'smoke-completion.json';self.done.write_text(json.dumps(dict(status='passed',exit_code=0,head=HEAD)))
        self.v=self.root/'stage1-verification.json';self.v.write_text(json.dumps(dict(status='passed',step=4,world_size=1,head=HEAD,training_contract=dict(max_steps=12520,seed=42),dataset_mixture=dict(exclusion=dict(sha256=EXCLUSION)))))
        self.gate=self.root/'smoke-gate.json';self.gate.write_text(json.dumps(dict(status='passed',formal_allowed=True,head=HEAD,verification_sha256=sha(self.v))))
        self.cfg=dict(pr=80,kind='train',head=HEAD,arm='n-dist',stage_completion=str(self.stage),stage_completion_sha256=sha(self.stage),shared_root=str(self.shared),shared_receipt_sha256=sha(self.ready),smoke_completion=str(self.done),smoke_completion_sha256=sha(self.done),smoke_gate=str(self.gate),smoke_gate_sha256=sha(self.gate),campaign_root=str(self.root/'campaign'))
    def check(self):validate_evidence(self.cfg,self.root)
    def test_both_baselines(self):
        for arm in ['n-dist','x-dist']:
            self.cfg['arm']=arm;self.check()
    def test_reject_wrong_shared_producer(self):
        self.stage.write_text(json.dumps(dict(status='passed',exit_code=0,head=HEAD)));self.cfg['stage_completion_sha256']=sha(self.stage)
        with self.assertRaises(AssertionError):self.check()
    def test_reject_false_sha_receipt(self):
        data=json.loads(self.ready.read_text());data['full_sha256_verified']=False;self.ready.write_text(json.dumps(data));self.cfg['shared_receipt_sha256']=sha(self.ready)
        with self.assertRaises(AssertionError):self.check()
    def test_reject_smoke_failure(self):
        self.done.write_text(json.dumps(dict(status='failed',exit_code=2,head=HEAD)));self.cfg['smoke_completion_sha256']=sha(self.done)
        with self.assertRaises(AssertionError):self.check()
    def test_reject_changed_evidence(self):
        self.v.write_text(self.v.read_text()+' ')
        with self.assertRaises(AssertionError):self.check()
    def test_reject_existing_output(self):
        (Path(self.cfg['campaign_root'])/'n-dist/0.6b/s42/cosine').mkdir(parents=True)
        with self.assertRaises(AssertionError):self.check()
    def test_mix_requires_formal_stage1(self):
        self.cfg['arm']='n-dist-mix'
        with self.assertRaises(KeyError):self.check()
    def test_mix_verified_prior_and_tamper(self):
        cp=Path(self.cfg['campaign_root'])/'s1-arm-e-mix/0.6b/s42/cosine/checkpoint-12520';cp.mkdir(parents=True)
        (cp/'model.safetensors').write_bytes(b'fixture bytes')
        (cp/'checkpoint_complete.json').write_text(json.dumps(dict(global_step=12520,world_size=4)))
        done=self.root/'formal-completion.json';done.write_text(json.dumps(dict(status='passed',exit_code=0,head=HEAD)))
        ver=self.root/'formal-verification.json';ver.write_text(json.dumps(dict(status='passed',step=12520,world_size=4,head=HEAD,checkpoint=str(cp),training_contract=dict(max_steps=12520,seed=42),dataset_mixture=dict(exclusion=dict(sha256=EXCLUSION)))))
        self.cfg.update(arm='n-dist-mix',stage1_completion=str(done),stage1_completion_sha256=sha(done),stage1_verification=str(ver),stage1_verification_sha256=sha(ver),prior_files={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in cp.iterdir()})
        self.check();self.cfg['arm']='x-dist-mix';self.check()
        (cp/'model.safetensors').write_bytes(b'Fixture bytes')
        with self.assertRaises(AssertionError):self.check()

if __name__=='__main__':unittest.main()
