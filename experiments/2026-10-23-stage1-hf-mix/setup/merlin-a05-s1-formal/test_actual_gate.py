import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import submit as submitter


class ActualStage1GateTest(unittest.TestCase):
    def test_reject_failed_mismatched_or_changed_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); head='ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce'
            bench=root/'benchmark-completion.json'; bg=root/'benchmark-gate.json'
            done=root/'completion.json'; gate=root/'smoke-gate.json'; v=root/'stage1-verification.json'
            good_done=dict(status='passed',exit_code=0,head=head)
            bench.write_text(json.dumps(good_done)); done.write_text(json.dumps(good_done))
            bg.write_text(json.dumps(dict(smoke_allowed=True,head=head,images_per_second_per_rank=220.6,verdict='gpu-bound',source_failures=dict(imagenet=0,cc12m=0,places365=0,docmatix=0,websight=0))))
            good_v=dict(status='passed',step=4,world_size=1,head=head,training_contract=dict(max_steps=12520,seed=42),dataset_mixture=dict(exclusion=dict(sha256='exact-exclusion')))
            v.write_text(json.dumps(good_v))
            good_gate=dict(status='passed',formal_allowed=True,head=head,verification_sha256=submitter.sha(v))
            gate.write_text(json.dumps(good_gate))
            cfg=dict(pr=80,kind='stage1-train',head=head,repo=str(root/'repo'),sources={},benchmark_completion=str(bench),benchmark_completion_sha256=submitter.sha(bench),benchmark_gate=str(bg),benchmark_gate_sha256=submitter.sha(bg),smoke_completion=str(done),smoke_completion_sha256=submitter.sha(done),smoke_gate=str(gate),smoke_gate_sha256=submitter.sha(gate),exclusion_sha256='exact-exclusion',campaign_root=str(root/'out'))
            real_sha=submitter.sha
            def digest(p):
                if Path(p).name=='uv.lock':return '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
                return real_sha(p)
            with patch.object(submitter.subprocess,'check_output',side_effect=lambda a,**k:head if a[-1]=='HEAD' else ''), patch.object(submitter,'sha',side_effect=digest), patch.object(submitter.subprocess,'run') as scheduler:
                submitter.gates(cfg,root)
                for change in [dict(status='failed',exit_code=2),dict(head='other'),dict(exit_code=1)]:
                    done.write_text(json.dumps(dict(good_done,**change)));cfg['smoke_completion_sha256']=real_sha(done)
                    with self.assertRaises(AssertionError):submitter.gates(cfg,root)
                done.write_text(json.dumps(good_done));cfg['smoke_completion_sha256']=real_sha(done)
                for change in [dict(formal_allowed=False),dict(head='other'),dict(status='failed')]:
                    gate.write_text(json.dumps(dict(good_gate,**change)));cfg['smoke_gate_sha256']=real_sha(gate)
                    with self.assertRaises(AssertionError):submitter.gates(cfg,root)
                gate.write_text(json.dumps(good_gate));cfg['smoke_gate_sha256']=real_sha(gate)
                for change in [dict(step=3),dict(world_size=4),dict(head='other'),dict(training_contract=dict(max_steps=4,seed=42)),dict(dataset_mixture=dict(exclusion=dict(sha256='changed')))]:
                    v.write_text(json.dumps(dict(good_v,**change)))
                    gate.write_text(json.dumps(dict(good_gate,verification_sha256=real_sha(v))));cfg['smoke_gate_sha256']=real_sha(gate)
                    with self.assertRaises(AssertionError):submitter.gates(cfg,root)
                v.write_text(json.dumps(good_v));gate.write_text(json.dumps(good_gate));cfg['smoke_gate_sha256']=real_sha(gate)
                v.write_text(v.read_text()+' ')
                with self.assertRaises(AssertionError):submitter.gates(cfg,root)
                v.write_text(json.dumps(good_v))
                out=Path(cfg['campaign_root'])/'s1-arm-e-mix/0.6b/s42/cosine';out.mkdir(parents=True)
                with self.assertRaises(AssertionError):submitter.gates(cfg,root)
                scheduler.assert_not_called()


if __name__=='__main__':unittest.main()
