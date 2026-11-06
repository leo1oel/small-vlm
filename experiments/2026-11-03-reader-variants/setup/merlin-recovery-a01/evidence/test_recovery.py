import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import recovery_gate as gate
import recovery_contract as contract

OLD=Path('/tmp/small-vlm-sma59-61-metrics-20261104/src/test_smoke_gate.py')
spec=importlib.util.spec_from_file_location('old_gate_fixtures',OLD)
fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)


class RecoveryGates(fixtures.Gates):
    # Keep only the fixture builder; inherited tests are removed below.
    def recovery(self,pr):
        controls=self.fixture(pr)
        setup=Path(next(iter(controls.values()))).parent/'setup';setup.mkdir()
        (setup/'accepted-audits.json').write_text(json.dumps({'arms':{a:{'bindings':[]} for a in controls}}))
        (setup/'anchors.json').write_text(json.dumps({'x-dist':{'step1':{'loss':10.}}}))
        accepted={a:dict(status='accepted-posthoc',head='approved',arm=a,step1={'step':1,'loss':10.},checkpoint='retained/'+a,audit_sha256='audit-'+a) for a in controls}
        for a,c in controls.items():
            p=Path(c)/'worker';old=json.loads((p/'smoke-gate.json').read_text())
            value=dict(head='approved',arm=a,status='passed',training_evidence=accepted[a],training_steps_executed=0,passed=old['passed'][a],probes=old['probes'])
            if a=='x-dist':
                probe=dict(pass_through_router=True,static_curve=[{}]*28,layers=28,skip=[0.]*28,per_image=[{}]*5,sdpa_backend='math',keep_fraction_per_layer=[1.]*28)
                target=p/'xdist-probe.json';target.write_text(json.dumps(probe))
                value['probes']=[dict(output=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())]
                (p/'probe-anchor.json').write_text(json.dumps(dict(status='passed',images=5,absolute_weighted_difference=0.)))
            (p/'evaluation-complete.json').write_text(json.dumps(value))
            (p/'checkpoint-cache.json').write_text(json.dumps(dict(status='passed',full_sha256_verified=True,source=accepted[a]['checkpoint'],local_root=value['passed']['checkpoint'])))
        self.addCleanup(patch.stopall)
        patch.object(gate,'accept',side_effect=lambda _s,_p,a,_h,_r:accepted[a]).start()
        return setup,controls,accepted
    def test_independent_readers_release(self):
        setup,controls,_=self.recovery(93)
        for a in controls:
            if a!='n-reader':(Path(controls[a])/'worker/completion.json').unlink()
        self.assertTrue(gate.build(setup,93,'approved',controls,'n-reader')['formal_allowed'])
    def test_all_prescribed_arms_release(self):
        for pr in gate.ARMS:
            setup,controls,_=self.recovery(pr)
            for a in gate.ARMS[pr]:self.assertEqual(gate.build(setup,pr,'approved',controls,a)['eligible_arms'],[a])
    def test_own_failure_holds(self):
        setup,controls,_=self.recovery(89);p=Path(controls['n-selfdistill-own'])/'worker/completion.json'
        p.write_text(json.dumps(dict(head='approved',status='failed',exit_code=2)))
        self.assertFalse(gate.build(setup,89,'approved',controls,'n-selfdistill-own')['formal_allowed'])
    def test_missing_shared_probe_blocks_routes(self):
        setup,controls,_=self.recovery(94)
        (Path(controls['x-dist'])/'worker/completion.json').unlink()
        self.assertFalse(gate.build(setup,94,'approved',controls,'x-route-floor')['formal_allowed'])
    def test_unrelated_route_eval_does_not_block(self):
        setup,controls,_=self.recovery(94)
        for a in ['x-route-floor','x-route-straight','x-route-straight-keys','x-route-priced']:
            (Path(controls[a])/'worker/completion.json').unlink()
        self.assertTrue(gate.build(setup,94,'approved',controls,'x-route-anneal')['formal_allowed'])
    def test_changed_score_rejected(self):
        setup,controls,_=self.recovery(93)
        (Path(controls['n-reader'])/'worker/single.json').write_text('{}')
        with self.assertRaises(AssertionError):gate.build(setup,93,'approved',controls,'n-reader')
    def test_text_kv_anchor_not_relaxed(self):
        setup,controls,accepted=self.recovery(93);accepted['n-reader-sep']['step1']['loss']=11.
        with self.assertRaises(Exception):gate.build(setup,93,'approved',controls,'n-reader-text-kv')
    def test_training_rerun_rejected(self):
        setup,controls,_=self.recovery(89);p=Path(controls['n-selfdistill-own'])/'worker/evaluation-complete.json'
        d=json.loads(p.read_text());d['training_steps_executed']=4;p.write_text(json.dumps(d))
        with self.assertRaises(AssertionError):gate.build(setup,89,'approved',controls,'n-selfdistill-own')


for name in list(fixtures.Gates.__dict__):
    if name.startswith('test_'):delattr(fixtures.Gates,name)


class AcceptedAudit(unittest.TestCase):
    def test_real_checkpoint_audit_binds_exact_public_bytes(self):
        root=Path('/tmp/small-vlm-sma59-61-recovery-20261105/package-pr89')
        old=Path('/tmp/small-vlm-sma59-61-20261104/pr-89/experiments/2026-10-31-selfdistill-own-teacher/setup/evidence/smoke-metrics-a01/n-selfdistill-own')
        with tempfile.TemporaryDirectory() as temp:
            setup=Path(temp)
            import shutil
            for name in ['recovery-approval.json','accepted-audits.json']:
                shutil.copyfile(root/name,setup/name)
            shutil.copytree(root/'audits',setup/'audits')
            bundle=json.loads((setup/'accepted-audits.json').read_text())
            for item in bundle['arms']['n-selfdistill-own']['bindings']:item['path']=str(old/item['name'])
            (setup/'accepted-audits.json').write_text(json.dumps(bundle))
            head='e044761943e8bc92b081e09553004f950028c10f'
            self.assertEqual(contract.accept(setup,89,'n-selfdistill-own',head)['status'],'accepted-posthoc')
            bundle['arms']['n-selfdistill-own']['audit_sha256']='0'*64
            (setup/'accepted-audits.json').write_text(json.dumps(bundle))
            with self.assertRaises(AssertionError):contract.accept(setup,89,'n-selfdistill-own',head)


if __name__=='__main__':unittest.main()
