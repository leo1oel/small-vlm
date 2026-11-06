"""Accept all four prescribed SMA-62 smokes; writes a gate, never a submission."""
import datetime
import json
import sys
from pathlib import Path
from contract import ARMS, HEAD, ANCHOR, sha, validate_identity
from eval_gate import validate as validate_evaluation
from metric_guard import Guard

def build(setup, destination):
    setup=Path(setup); destination=Path(destination); bindings={}; smokes={}
    def read(path, digest=None):
        path=Path(path); value=sha(path)
        if digest is not None: assert value==digest
        bindings[str(path)]=value
        return json.loads(path.read_text())
    for arm in ARMS:
        config=setup/'configs'/('smoke-'+arm+'-a01.json')
        cfg=read(config); validate_identity(cfg,setup)
        assert cfg['kind']=='smoke' and cfg['arm']==arm
        control=Path(cfg['control']); work=control/'worker'
        submission=read(control/'submission.json')
        assert submission['config_sha256']==sha(config) and submission['head']==HEAD
        manifest=setup/'manifests'/(config.stem+'.yaml')
        read(manifest,submission['manifest_sha256'])
        completion=read(work/'completion.json')
        assert completion['status']=='passed' and completion['exit_code']==0 and completion['head']==HEAD
        gate=read(work/'smoke-gate.json')
        assert gate['status']=='passed' and gate['head']==HEAD and gate['arm']==arm
        assert gate['train_steps']==4 and gate['train_gpus']==4
        verify=read(work/(arm+'-training-verification.json'))
        assert verify['status']=='passed' and verify['metrics_rows']==4
        assert verify['checkpoint']==gate['training_checkpoint']
        expected=Path(cfg['campaign_root'])/arm/'0.6b/s42/cosine-smoke/checkpoint-4'
        assert verify['checkpoint']==str(expected)
        state=read(expected/'trainer_state.json',verify['trainer_state_sha256'])
        saved=[r for r in state['log_history'] if 'loss' in r]
        assert saved==verify['rows'] and state['global_step']==4
        guard=Guard(95,arm,True,ANCHOR)
        for row in verify['rows']: guard.update(row)
        assert len(guard.rows)==4 and guard.anchor_result==verify['anchor']
        assert read(work/'config-load-validation.json')['status']=='passed'
        assert read(work/'public-protocol-fixture.json')['status']=='passed'
        shared=read(work/'shared-input-verification.json')
        assert shared['status']=='passed' and shared['corpus_bytes_copied']==0
        assert shared['receipt_sha256']==cfg['shared_receipt_sha256']
        local=read(work/'checkpoint-local.json')
        assert local['status']=='passed' and local['full_sha256_verified'] is True
        assert local['source']==str(expected) and local['local_root']==gate['evaluation']['checkpoint']
        read(work/'checkpoint-input.json',local['manifest_sha256'])
        result=validate_evaluation(95,arm,gate['evaluation'],[],read)
        smokes[arm]=dict(status='passed',native_job_id=submission['job_id'],step1=guard.anchor_result,evaluation=result)
    result=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),head=HEAD,status='passed',formal_allowed=True,eligible_arms=ARMS,smokes=smokes,bindings=[dict(path=p,sha256=s) for p,s in sorted(bindings.items())])
    destination.parent.mkdir(exist_ok=True,parents=True)
    with destination.open('x') as f: json.dump(result,f,indent=2,sort_keys=True); f.write('\n')
    print(json.dumps(dict(status='passed',formal_allowed=True,eligible_arms=ARMS,gate=str(destination),sha256=sha(destination))))
    return result

if __name__=='__main__': build(*sys.argv[1:])
