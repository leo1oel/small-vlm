"""Operational identity and delivery gates; no scientific/model edits."""
from pathlib import Path
import hashlib,json,subprocess
from shard_ops import sha,read,stamp

def validate(c,setup):
 setup=Path(setup);repo=Path(c['repo'])
 assert c['gpus']==0 and c['cpus']==8 and c['optimizer'] is False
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
