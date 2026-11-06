"""One-shot native formal training submission. No retries or remote logging."""
import datetime,hashlib,json,re,subprocess,sys
from pathlib import Path

CODE={r['pr']:r for r in json.loads((Path(__file__).parent/'approved_code.json').read_text())}
APPROVED={pr:r['code_head'] for pr,r in CODE.items()}
ARMS={89:['n-selfdistill-own'],93:['n-reader-kv-copy','n-reader','n-reader-avr','n-reader-sep','n-reader-text-kv','n-reader-gains'],94:['x-route-anneal','x-route-floor','x-route-straight','x-route-straight-keys','x-route-priced']}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,sort_keys=True);f.write('\n')
def validate(config):
    config=Path(config);setup=config.parent.parent;cfg=json.loads(config.read_text())
    from warmup_contract import validate_relaunch
    validate_relaunch(cfg,setup)
    assert cfg['kind']=='train' and cfg['head']==APPROVED[cfg['pr']] and cfg['arm'] in ARMS[cfg['pr']] and isinstance(cfg['step1_anchor'],dict)
    assert cfg['scientific_base']==CODE[cfg['pr']]['scientific_base'] and cfg['metrics_approval_id']==CODE[cfg['pr']]['approval_id']
    from recovery_contract import APPROVALS
    assert cfg['recovery_approval_id']==APPROVALS[cfg['pr']] and cfg['tqdm_disable']==1
    assert cfg['public_metrics']==1 and cfg['code_sources']==CODE[cfg['pr']]['runtime_sources']
    for f,h in cfg['code_sources'].items():assert sha(Path(cfg['repo'])/f)==h
    prior=Path(cfg['previous_completion']);assert sha(prior)==cfg['previous_completion_sha256']
    receipt=json.loads(prior.read_text());assert receipt['status']=='failed' and receipt['exit_code']==2 and receipt['head']==cfg['scientific_base']
    assert cfg['gpus']==4 and cfg['cpus']==32 and cfg['timeout_seconds']==57500
    assert subprocess.check_output(['git','-C',cfg['repo'],'rev-parse','HEAD'],text=True).strip()==cfg['head']
    assert not subprocess.check_output(['git','-C',cfg['repo'],'status','--porcelain'],text=True).strip()
    for f,h in cfg['sources'].items():assert sha(setup/f)==h,'source identity changed'
    assert sha(Path(cfg['repo'])/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    p=Path(cfg['stage_completion']);assert sha(p)==cfg['stage_completion_sha256']
    d=json.loads(p.read_text());assert d['status']=='passed' and d['exit_code']==0 and d['head']==cfg['stage_head']
    p=Path(cfg['shared_root'])/'completion.json';assert sha(p)==cfg['shared_receipt_sha256']
    d=json.loads(p.read_text());assert d['status']=='passed' and d['full_sha256_verified'] and d['manifest_sha256']==sha(setup/'all-inputs.json')
    assert (d['files'],d['bytes'])==(15765,585613985799)
    assert not Path(cfg['control']).exists() and not (Path(cfg['campaign_root'])/cfg['arm']/'0.6b/s42/cosine').exists(),'existing attempt: reconcile, never replay'
    gate_path=Path(cfg['smoke_gate']);assert sha(gate_path)==cfg['smoke_gate_sha256']
    gate=json.loads(gate_path.read_text());assert gate['schema']==3 and gate['head']==cfg['head'] and gate['formal_allowed'] and cfg['arm'] in gate['eligible_arms']
    for item in gate['bindings']:assert sha(item['path'])==item['sha256']
    assert not any(p.exists() for p in [Path(cfg['root'])/'setup/STOP',setup/'STOP'])
    manifest=setup/'manifests'/(config.stem+'.yaml');m=json.loads(manifest.read_text())
    roles=m['jobDefVersion']['resource']['arnoldConfig']['roles']
    assert len(roles)==1 and roles[0]['num']==1 and roles[0]['gpu']==4 and roles[0]['gpuv']=='H100-SXM-80GB' and roles[0]['cpu']==32 and roles[0]['memory']==512000
    expected='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 57600s /usr/bin/python3 '+str(setup/'train_worker.py')+' '+str(config)+'\n'
    assert m['jobRunParams']['entrypointFullScript']==expected
    return cfg,manifest
def submit(config):
    cfg,manifest=validate(config);control=Path(cfg['control']);control.mkdir(parents=True,exist_ok=False)
    write(control/'submit-invoked.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),config_sha256=sha(config),manifest_sha256=sha(manifest)))
    try:r=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)],capture_output=True,text=True,timeout=180)
    except BaseException as e:
        write(control/'submission-unknown.json',dict(error_class=type(e).__name__,action='Reconcile native state; never retry blindly.'));raise RuntimeError('submission outcome unknown') from None
    raw=r.stdout+r.stderr;ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',raw))
    if len(ids)!=1:
        write(control/'submission-unknown.json',dict(cli_exit_code=r.returncode,candidate_ids=sorted(ids),output_sha256=hashlib.sha256(raw.encode()).hexdigest()));raise RuntimeError('submission outcome unknown')
    receipt=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=ids.pop(),cli_exit_code=r.returncode,config_sha256=sha(config),manifest_sha256=sha(manifest),head=cfg['head'],kind='train',arm=cfg['arm'],gpus=4,cpus=32)
    write(control/'submission.json',receipt);print(json.dumps(receipt),flush=True)
    return receipt
if __name__=='__main__':submit(Path(sys.argv[1]))
