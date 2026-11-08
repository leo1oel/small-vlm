"""Frozen scientific and completed-training identity for SMA-62 closeout."""
import hashlib
import json
import subprocess
from pathlib import Path

HEAD='419d042f66a2e0538ebfd07ad592edc47855dee6'
ID='2026-11-05-route-priced-keep'
ARMS=['x-route-priced-l009','x-route-priced-l015','x-route-priced-l024','x-route-priced-l015-held']
STEPS=[1000,2500,5000,10000]
FILES={'checkpoint_complete.json','config.json','generation_config.json','model.safetensors','processor_config.json','tokenizer.json','tokenizer_config.json','trainer_state.json','chat_template.jinja'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def shape(c):
    assert c['head']==HEAD and c['experiment']==ID and c['approval_id']==6692692084
    assert c['kind']=='posttrain-eval' and c['seed']==42 and c['arm'] in ARMS
    assert c['profile'] in ['final','milestones'] and c['self_distill_path']=='single'
    assert (c['gpus'],c['cpus'],c['memory_mib'])==(1,8,128000)
    assert c['timeout_seconds']==43200
    assert [i['step'] for i in c['checkpoints']]==([22667] if c['profile']=='final' else STEPS)
    for i in c['checkpoints']:
        label=c['arm']+'-s42'+('' if i['step']==22667 else '-'+str(i['step']))
        assert Path(i['eval_dir'])==Path(c['root'])/'runs'/ID/'eval'/label
    if c['profile']=='final':assert Path(c['probe_output'])==Path(c['root'])/'runs'/ID/'probe'/(c['arm']+'-s42.json')
def validate_identity(c,s):
    shape(c);s=Path(s);repo=Path(c['repo'])
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
    assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
    assert sha(repo/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for n,h in c['sources'].items():assert sha(s/n)==h
    for n,h in c['code_sources'].items():assert sha(repo/n)==h
    for p,h in c['dependencies'].items():assert sha(p)==h
    done=json.loads(Path(c['formal_completion']).read_text())
    assert done['status']=='passed' and done['exit_code']==0 and done['head']==HEAD and done['passed_arms']==[c['arm']] and not done['failed_arms']
    trained=json.loads(Path(c['training_complete']).read_text())
    assert trained['status']=='passed' and trained['global_step']==22667 and trained['train_gpus']==4 and trained['head']==HEAD and trained['arm']==c['arm']
    inv=json.loads(Path(c['checkpoint_inventory']).read_text())
    assert inv['status']=='passed' and inv['optimizer_return'] is False and [r['step'] for r in inv['checkpoints']]==STEPS+[22667]
    for i in c['checkpoints']:
        manifest=s/i['manifest'];assert sha(manifest)==i['manifest_sha256'];m=json.loads(manifest.read_text())
        source=Path(c['root'])/'runs'/ID/c['arm']/'0.6b/s42/cosine'/('checkpoint-'+str(i['step']))
        assert m['checkpoint']==str(source) and {r['name'] for r in m['files']}==FILES
        row=next(r for r in inv['checkpoints'] if r['step']==i['step'])
        assert row['path']==str(source) and row['completion_sha256']==sha(source/'checkpoint_complete.json')
        complete=json.loads((source/'checkpoint_complete.json').read_text());assert complete['global_step']==i['step'] and complete['world_size']==4
        cfg=json.loads((source/'config.json').read_text());assert cfg['image_depth_router'] and cfg['image_depth_router_gating']=='soft'
        assert cfg['image_depth_router_penalty_weight']==dict(zip(ARMS,[.09,.15,.24,.15]))[c['arm']]
        assert cfg['image_depth_router_schedule_steps']==22667 and cfg['image_depth_router_temperature_end']==.05
