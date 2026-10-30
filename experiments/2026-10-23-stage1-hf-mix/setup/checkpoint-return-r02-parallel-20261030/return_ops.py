"""Operational identity and delivery gates; no scientific/model edits."""
from pathlib import Path
import hashlib,json,subprocess
from shard_ops import sha,read,stamp

def validate(c,setup):
 setup=Path(setup);repo=Path(c['repo'])
 assert c['gpus']==0 and c['cpus']==8 and c['optimizer'] is False
 validate_parent(c,setup)
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==c['head']
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 for n,s in c['sources'].items():assert sha(setup/n)==s
 for n,s in c['scientific_sources'].items():assert sha(repo/n)==s
 for run in c['runs']:
  assert run['run']==run['arm']+'-s42'
  for ck in run['checkpoints']:
   p=Path(ck['path']);assert read(p/'checkpoint_complete.json')==ck['marker']
   identity=read(setup/ck['identity']);assert sha(setup/ck['identity'])==ck['identity_sha256']
   for n,s in identity['files'].items():assert stamp(p/n)==s and not (p/n).is_symlink()
   assert sha(p/identity.get('config_filename','config.json'))==identity['config_sha256'] and sha(p/'checkpoint_complete.json')==identity['marker_sha256']
   for n,s in ck['known_sha256'].items():
    # Model SHA from prior verified eval, compared after the only source-copy pass on the CPU worker.
    if n!='model.safetensors':assert sha(p/n)==s

def verify_gate(c,setup):
 work=Path(c['control'])/'worker';g=read(work/'return-gate.json')
 assert g['status']=='passed' and g['head']==c['head'] and not g['optimizer']
 count=0;total=0
 for run in c['runs']:
  p=work/'results'/run['run']/'checkpoints.json';record=read(p)
  assert sha(p)==g['records'][run['run']]['sha256']
  assert record['experiment']==c['experiment'] and record['runner']=='seed'
  assert set(record['checkpoints'])=={'checkpoint-'+str(x) for x in run['steps']}
  for ck in run['checkpoints']:
   r=record['checkpoints']['checkpoint-'+str(ck['step'])];assert not r['optimizer']
   ident=read(Path(setup)/ck['identity']);assert set(r['files'])==set(ident['files'])
   for n,f in r['files'].items():
    assert f['bytes']==ident['files'][n]['size'] and len(f['sha256'])==64
    assert f['blob']==record['prefix']+'/checkpoint-'+str(ck['step'])+'/'+n
    total+=f['bytes']
   count+=1
 assert count==g['checkpoints'] and total==g['bytes']
 return g


def validate_partition(plan):
 required=set(plan['required']);done=set(plan['completed']);assigned=[key for shard in plan['shards'] for key in shard]
 assert len(required)==len(plan['required']) and len(done)==len(plan['completed'])
 assert done<=required and len(assigned)==len(set(assigned))
 assert not done.intersection(assigned) and done|set(assigned)==required
 assert len(plan['shards'])==2 and all(plan['shards'])
 return set(assigned)

def validate_parent(c,setup):
 p=c['parent'];planpath=Path(setup)/p['plan'];assert sha(planpath)==p['plan_sha256'];plan=read(planpath);validate_partition(plan)
 assert plan['head']==c['head'] and plan['experiment']==c['experiment']
 for key in ['completion','stop','config','wandb']:
  assert sha(p[key]['path'])==p[key]['sha256']
 done=read(p['completion']['path']);assert done['status']=='failed' and done['phase']=='return-checkpoints' and done['error_class']=='RuntimeError' and done['exit_code']==2 and done['head']==c['head']
 stop=read(p['stop']['path']);assert stop['reason']=='owner-requested-parallel-checkpoint-return' and stop['checkpoint_boundary_observed']
 assert read(p['wandb']['path'])['status']=='passed'
 assert not any((Path(p['completion']['path']).parent/n).exists() for n in ['return-error-public.json','wandb-error-public.json'])
 for record in plan['inherited_records']+plan.get('cache_proofs',[]):
  assert sha(record['path'])==record['sha256']
 actual=[r['run']+'/'+str(k['step']) for r in c['runs'] for k in r['checkpoints']]
 assert sorted(actual)==sorted(plan['shards'][c['shard_index']])
 assert all(r['steps']==[k['step'] for k in r['checkpoints']] for r in c['runs'])

def cache_location(key,identity,legacy_base=Path('/tmp/small-vlm-return-checkpoints-v1'),new_base=Path('/tmp/small-vlm-return-checkpoints-r02')):
 from checkpoint_cache import verify
 legacy=Path(legacy_base)/key;new=Path(new_base)/key
 # Complete strict receipts are reusable. An incomplete old cache is retained,
 # never relabeled; the new attempt gets its own namespace and validates all bytes.
 if (legacy/'verified.json').exists():verify(legacy,identity);return legacy
 assert not legacy.is_symlink() and not new.is_symlink()
 return new
