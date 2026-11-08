"""Fixed SMA-65 scientific identity and strict operational gates; no scheduler."""
import hashlib,json,math,subprocess
from pathlib import Path
HEAD='16c9545e2cf2d8aaddb06c108df1efe47bf97608'
ID='2026-11-07-twopass-reader'
ARMS=['n-twopass','n-twopass-sep']
ANCHOR={'row':{'loss':12.357720375061035,'caption_two_pass_ce':12.357720375061035},'tolerance':1e-4,'keys':['loss','caption_two_pass_ce']}
LOCK='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_checkpoint_config(arm,cfg):
    assert arm in ARMS
    expected={'self_distill':True,'self_distill_single_pass_ce':False,'self_distill_kl_weight':0.,'self_distill_two_pass_ce_weight':1.,'self_distill_teacher_norms':True,'self_distill_teacher_connector':True,'self_distill_second_pass_image_reader':arm==ARMS[1]}
    for k,v in expected.items():assert cfg[k]==v, 'checkpoint option mismatch: '+k

def validate_startup(arm,facts):
    teachers=[r for r in facts if r.get('kind')=='parameters' and r.get('component')=='self_distill_teacher']
    assert len(teachers)==1 and teachers[0]['state']=='trainable'
    expected='60.9M' if arm==ARMS[1] else '2.2M'
    assert teachers[0]['count'].split()[0]==expected, 'teacher parameter count mismatch'
    throughput=[r for r in facts if r.get('kind')=='throughput']
    assert throughput and all(r['flex_applied'] for r in throughput), 'FlexAttention not applied'
    return {'teacher':teachers[0],'flex_attention':True}

def validate_identity(cfg,setup,require_gate=False):
    setup=Path(setup)
    assert cfg['head']==cfg['scientific_base']==HEAD and cfg['pr']==101 and cfg['experiment']==ID
    assert cfg['arm'] in ARMS and cfg['kind'] in ('smoke','train')
    assert (cfg['gpus'],cfg['cpus'],cfg['memory_mib'])==(4,32,512000)
    assert cfg['seed']==42 and cfg['public_metrics']==cfg['tqdm_disable']==1
    assert cfg['approval_id']==6709766084
    assert cfg['timeout_seconds']==(21500 if cfg['kind']=='smoke' else 57500)
    if cfg['arm']==ARMS[0]:assert cfg['step1_anchor']==ANCHOR
    elif cfg['kind']=='smoke':assert cfg['step1_anchor'] is None
    else:
        assert cfg['step1_anchor']['keys']==ANCHOR['keys'] and cfg['step1_anchor']['tolerance']==1e-4
    repo=Path(cfg['repo'])
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True,timeout=30).strip()==HEAD
    assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True,timeout=90).strip()
    assert sha(repo/'uv.lock')==LOCK
    for n,d in cfg['code_sources'].items():assert sha(repo/n)==d,'approved source changed'
    for n,d in cfg['sources'].items():assert sha(setup/n)==d,'operational source changed'
    previous=Path(cfg['stage_completion']);assert sha(previous)==cfg['stage_completion_sha256']
    stage=json.loads(previous.read_text());assert stage['status']=='passed' and stage['exit_code']==0 and stage['head']==cfg['stage_head']
    receipt=Path(cfg['shared_root'])/'completion.json';assert sha(receipt)==cfg['shared_receipt_sha256']
    shared=json.loads(receipt.read_text());assert shared['status']=='passed' and shared['full_sha256_verified'] is True
    assert shared['manifest_sha256']==sha(setup/'all-inputs.json') and (shared['files'],shared['bytes'])==(15765,585613985799)
    recovery=cfg['observation_recovery']
    assert recovery['rule']=='two-pass-objective' and recovery['scientific_change'] is False
    assert recovery['trainer_source_sha256']==sha(repo/'src/vlm/train/vlm_trainer.py')
    for previous in recovery['prior_attempts']:
        assert sha(previous['completion'])==previous['completion_sha256'] and sha(previous['error'])==previous['error_sha256']
        done=json.loads(Path(previous['completion']).read_text());err=json.loads(Path(previous['error']).read_text())
        assert done['status']=='failed' and done['exit_code']==2 and done['head']==HEAD and err['rule']=='two-pass-objective'
        assert err['values']=={'caption_two_pass_ce':12.357720375061035,'forbidden':[],'loss':12.35725212097168,'step':1}
    if require_gate:
        gate=validate_release_gate(cfg['smoke_gate'],cfg['smoke_gate_sha256'])
        if cfg['arm']==ARMS[1]:assert cfg['step1_anchor']['row']==gate['p_step1']

def validate_release_gate(path,digest):
    path=Path(path);assert sha(path)==digest;g=json.loads(path.read_text())
    assert g['head']==HEAD and g['status']=='passed' and g['formal_allowed'] is True
    assert g['eligible_arms']==ARMS and set(g['smokes'])==set(ARMS)
    assert g['bindings'] and len({x['path'] for x in g['bindings']})==len(g['bindings'])
    for r in g['bindings']:assert sha(r['path'])==r['sha256'],'smoke binding changed'
    for a in ARMS:assert g['smokes'][a]['judge']['status']=='passed'
    return g
