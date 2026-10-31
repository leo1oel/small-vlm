import hashlib,json,subprocess
from pathlib import Path
HEAD='ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce'
SHARED_HEAD='0c06930c2717cca10d9494822fbb57f97b1bcb8c'
EXCLUSION='7a6b794df55024c6f5ca7ef27290a4c84e10cf129715d49c30b1747e448c9738'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def checked(path,digest):
    assert sha(path)==digest,'changed receipt'
    return json.loads(Path(path).read_text())

def validate_evidence(cfg,setup):
    assert cfg['pr']==80 and cfg['kind']=='train' and cfg['head']==HEAD
    assert cfg['arm'] in ['n-dist','x-dist','n-dist-mix','x-dist-mix']
    stage=checked(cfg['stage_completion'],cfg['stage_completion_sha256'])
    assert stage['status']=='passed' and stage['exit_code']==0 and stage['head']==SHARED_HEAD
    ready=checked(Path(cfg['shared_root'])/'completion.json',cfg['shared_receipt_sha256'])
    assert ready['status']=='passed' and ready['full_sha256_verified'] is True
    assert ready['manifest_sha256']==sha(setup/'all-inputs.json')
    assert ready['files']==15765 and ready['bytes']==585613985799
    done=checked(cfg['smoke_completion'],cfg['smoke_completion_sha256'])
    gate=checked(cfg['smoke_gate'],cfg['smoke_gate_sha256'])
    assert done['status']=='passed' and done['exit_code']==0 and done['head']==HEAD
    assert gate['status']=='passed' and gate['formal_allowed'] is True and gate['head']==HEAD
    v=checked(Path(cfg['smoke_gate']).parent/'stage1-verification.json',gate['verification_sha256'])
    assert v['status']=='passed' and v['step']==4 and v['world_size']==1 and v['head']==HEAD
    assert v['training_contract']['max_steps']==12520 and v['training_contract']['seed']==42
    assert v['dataset_mixture']['exclusion']['sha256']==EXCLUSION
    if cfg['arm'].endswith('-mix'):
        d=checked(cfg['stage1_completion'],cfg['stage1_completion_sha256'])
        v=checked(cfg['stage1_verification'],cfg['stage1_verification_sha256'])
        assert d['status']=='passed' and d['exit_code']==0 and d['head']==HEAD
        assert v['status']=='passed' and v['step']==12520 and v['world_size']==4 and v['head']==HEAD
        cp=Path(cfg['campaign_root'])/'s1-arm-e-mix/0.6b/s42/cosine/checkpoint-12520'
        assert v['checkpoint']==str(cp)
        assert v['training_contract']['max_steps']==12520 and v['training_contract']['seed']==42
        assert v['dataset_mixture']['exclusion']['sha256']==EXCLUSION
        assert cfg['prior_files'] and any(n.endswith('.safetensors') for n in cfg['prior_files'])
        for name,entry in cfg['prior_files'].items():
            assert Path(name).name==name and (cp/name).stat().st_size==entry['bytes']
            assert sha(cp/name)==entry['sha256']
        assert json.loads((cp/'checkpoint_complete.json').read_text())['global_step']==12520
    assert not (Path(cfg['campaign_root'])/cfg['arm']/'0.6b/s42/cosine').exists(),'fresh formal output required'

def validate_launch(cfg,setup):
    assert subprocess.check_output(['git','-C',cfg['repo'],'rev-parse','HEAD'],text=True).strip()==HEAD
    assert not subprocess.check_output(['git','-C',cfg['repo'],'status','--porcelain'],text=True).strip()
    assert sha(Path(cfg['repo'])/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for name,digest in cfg['sources'].items():assert sha(setup/name)==digest
    validate_evidence(cfg,setup)
