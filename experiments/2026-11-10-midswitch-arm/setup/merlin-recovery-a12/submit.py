"""One-shot SMA-68 native submission. Unknown outcomes require reconciliation."""
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path
from contract import ARMS, HEAD, ID, sha, validate_identity

def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2,sort_keys=True); f.write('\n'); f.flush()

def validate(config):
    config=Path(config); setup=config.parent.parent; cfg=json.loads(config.read_text())
    validate_identity(cfg,setup,require_gate=cfg['kind']=='train')
    from hdfs_route import source_receipt
    source_receipt(cfg)
    from hdfs_inputs import mapping
    route, assets = mapping(mount='cpu')
    wanted=json.loads((setup/"local-inputs.json").read_text())["files"]
    assert all(assets[f["source"]]["sha256"]==f["sha256"] and assets[f["source"]]["bytes"]==f["bytes"] for f in wanted)
    control=Path(cfg['control'])
    assert control==setup/'jobs'/config.stem
    expected_root=Path(cfg['root'])/'runs'/(ID+('-smoke-a11' if cfg['kind']=='smoke' else '-recovery-a12'))
    assert Path(cfg['campaign_root'])==expected_root
    out=expected_root/cfg['arm']/'0.6b/s42'/('cosine-smoke' if cfg['kind']=='smoke' else 'cosine')
    assert not control.exists() and not out.exists(), 'existing attempt: reconcile, never replay'
    if cfg['kind']=='smoke':
        assert not (Path(cfg['root'])/'runs'/ID).exists(), 'formal work already exists'
    assert not any(p.exists() for p in [Path(cfg['root'])/'setup/STOP',setup/'STOP'])
    manifest=setup/'manifests'/(config.stem+'.yaml'); m=json.loads(manifest.read_text())
    roles=m['jobDefVersion']['resource']['arnoldConfig']['roles']
    assert len(roles)==1
    role=roles[0]
    assert (role['num'],role['gpu'],role['gpuv'],role['cpu'],role['memory'])==(1,4,'H100-SXM-80GB',32,512000)
    outer=57600
    expected='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s '+str(outer)+'s /usr/bin/python3 '+str(setup/'worker.py')+' '+str(config)+'\n'
    assert m['jobRunParams']['entrypointFullScript']==expected
    return cfg,manifest

def submit(config):
    cfg,manifest=validate(config); control=Path(cfg['control']); control.mkdir(parents=True,exist_ok=False)
    write(control/'submit-invoked.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),config_sha256=sha(config),manifest_sha256=sha(manifest)))
    try:
        r=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)],capture_output=True,text=True,timeout=180)
    except BaseException as e:
        write(control/'submission-unknown.json',dict(error_class=type(e).__name__,action='Reconcile platform state; never retry blindly.'))
        raise RuntimeError('submission outcome unknown') from None
    raw=r.stdout+r.stderr; ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',raw))
    if len(ids)!=1:
        import hashlib
        write(control/'submission-unknown.json',dict(cli_exit_code=r.returncode,candidate_ids=sorted(ids),output_sha256=hashlib.sha256(raw.encode()).hexdigest()))
        raise RuntimeError('submission outcome unknown')
    receipt=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=ids.pop(),cli_exit_code=r.returncode,config_sha256=sha(config),manifest_sha256=sha(manifest),head=HEAD,kind=cfg['kind'],arm=cfg['arm'],seed=42,gpus=4,cpus=32)
    write(control/'submission.json',receipt); print(json.dumps(receipt),flush=True)
    return receipt

if __name__=='__main__':
    submit(Path(sys.argv[1]))
