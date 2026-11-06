"""SMA-62's fixed approval, input, smoke and checkpoint contracts; no scheduler."""
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

HEAD = '419d042f66a2e0538ebfd07ad592edc47855dee6'
ID = '2026-11-05-route-priced-keep'
ARMS = ['x-route-priced-l009', 'x-route-priced-l015', 'x-route-priced-l024', 'x-route-priced-l015-held']
PRICES = dict(zip(ARMS, [.09, .15, .24, .15]))
WEIGHTS = [.018,.012,.006,1,1,1,1,1,1,1,.299,.082,1,1,1,1,1,1,1,.208,.042,.07,.062,.085,.068,.029,.043,.018]
ANCHOR = dict(row={'loss':6.859247207641602},tolerance=1e-4,keys=['loss'])
LOCK = '47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def expected_weights(arm):
    assert arm in ARMS
    return [v*.4 if v<1 else v for v in WEIGHTS] if arm.endswith('-held') else WEIGHTS

def validate_checkpoint_config(arm, cfg):
    assert arm in ARMS
    assert cfg['image_depth_router'] is True
    for k,v in {'penalty_weight':PRICES[arm],'grad_floor':0,'straight_through':False,'soft_keys':False,'gating':'soft','anneal_start':.03,'anneal_end':.132351,'temperature_end':.05,'schedule_steps':22667}.items():
        assert cfg['image_depth_router_'+k] == v, 'checkpoint router config mismatch: '+k
    actual=cfg['image_depth_router_penalty_layer_weights']
    assert len(actual)==28 and all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14) for a,b in zip(actual,expected_weights(arm)))

def validate_identity(cfg, setup, require_gate=False):
    setup=Path(setup)
    assert cfg['head']==cfg['scientific_base']==HEAD and cfg['pr']==95 and cfg['experiment']==ID
    assert cfg['arm'] in ARMS and cfg['kind'] in ('smoke','train')
    assert (cfg['gpus'],cfg['cpus'],cfg['memory_mib'])==(4,32,512000)
    assert cfg['seed']==42 and cfg['step1_anchor']==ANCHOR
    assert cfg['public_metrics']==cfg['tqdm_disable']==1
    assert cfg['approval_id']==6692692084
    assert cfg['timeout_seconds']==(14300 if cfg['kind']=='smoke' else 57500)
    repo=Path(cfg['repo'])
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True,timeout=20).strip()==HEAD
    assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True,timeout=30).strip()
    assert sha(repo/'uv.lock')==LOCK
    for name,digest in cfg['code_sources'].items():
        assert sha(repo/name)==digest, 'approved code bytes changed'
    for name,digest in cfg['sources'].items():
        assert sha(setup/name)==digest, 'operational source bytes changed'
    previous=Path(cfg['stage_completion'])
    assert sha(previous)==cfg['stage_completion_sha256']
    stage=json.loads(previous.read_text())
    assert stage['status']=='passed' and stage['exit_code']==0 and stage['head']==cfg['stage_head']
    receipt=Path(cfg['shared_root'])/'completion.json'
    assert sha(receipt)==cfg['shared_receipt_sha256']
    shared=json.loads(receipt.read_text())
    assert shared['status']=='passed' and shared['full_sha256_verified'] is True
    assert shared['manifest_sha256']==sha(setup/'all-inputs.json')
    assert (shared['files'],shared['bytes'])==(15765,585613985799)
    if require_gate:
        validate_release_gate(cfg['smoke_gate'],cfg['smoke_gate_sha256'])

def validate_release_gate(path, digest):
    path=Path(path); assert sha(path)==digest
    gate=json.loads(path.read_text())
    assert gate['head']==HEAD and gate['status']=='passed' and gate['formal_allowed'] is True
    assert gate['eligible_arms']==ARMS and set(gate['smokes'])==set(ARMS)
    assert gate['bindings'] and len({r['path'] for r in gate['bindings']})==len(gate['bindings'])
    for item in gate['bindings']:
        assert sha(item['path'])==item['sha256'], 'smoke binding changed'
    return gate

def guard_snapshot(rows):
    from metric_guard import Guard
    check=Guard(95,'x-route-priced-audit',False,ANCHOR)
    for row in rows: check.update(row)
    post=[r for r in rows if r['step']>680]
    return dict(status='passed',step=rows[-1]['step'],finite=True,
                max_grad_after680=max((r['grad_norm'] for r in post),default=None),
                above10_last500=sum(r['grad_norm']>10 for r in rows[-500:] if r['step']>680),
                mean_keep_last50=statistics.mean(r['route_keep'] for r in rows[-50:]),
                rules=dict(grad_max_after680=1000,above10_per500_max=30,mean_keep50_min_after2267=.03))
