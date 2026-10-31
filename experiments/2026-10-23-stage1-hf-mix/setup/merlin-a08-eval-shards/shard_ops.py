"""Operational partitioning and recovery integrity; no model/scorer changes."""
import hashlib,json,math,os
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def stamp(p):
 s=Path(p).stat();return {k:getattr(s,'st_'+k) for k in ['ino','size','mtime_ns','ctime_ns','mode']}
def partition(names,retained,n=4):
 assert len(names)==len(set(names)) and n>=1
 assert set(retained)<=set(names) and all(isinstance(v,str) and v.strip() for v in retained.values())
 missing=[x for x in names if x not in retained]
 shards=[missing[i::n] for i in range(n)]
 assert set().union(*map(set,shards))==set(missing)
 assert sum(map(len,shards))==len(missing)
 return shards

def validate(c,setup,fresh=True):
 assert c['gpus']==1 and c['cpus']==8 and c['workers']==4 and c['timeout_seconds']==8900
 assert c['head']=={80:'ca9812f3ee6eee3ea9064af6a94aa1f26fdf62ce',82:'0c06930c2717cca10d9494822fbb57f97b1bcb8c'}[c['pr']]
 for n,d in c['sources'].items():assert sha(setup/n)==d,'adapter changed'
 assert sha(setup/'input-manifest.json')==c['input_manifest_sha256']
 assert sha(setup/c['checkpoint_manifest'])==c['checkpoint_manifest_sha256']
 cp=Path(c['checkpoint']['path'])
 for n,s in c['checkpoint']['files'].items():assert stamp(cp/n)==s,'checkpoint identity changed'
 assert sha(cp/'config.json')==c['checkpoint']['config_sha256']
 assert sha(c['retained_path'])==c['retained_sha256'] and sha(c['retained_provenance_path'])==c['retained_provenance_sha256']
 assert sha(c['checklist'])==c['checklist_sha256']
 names=[json.loads(l)['img_path'] for l in Path(c['checklist']).read_text().splitlines() if l.strip()]
 old=read(c['retained_path']);prov=read(c['retained_provenance_path'])
 expected={'checkpoint':str(cp.resolve()),'files':{p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in sorted([*cp.glob('*.safetensors'),*cp.glob('*.json')],key=lambda p:p.name)},'settings':{'max_new_tokens':2048,'disabled_reader_layers':[]}}
 assert prov==expected and c['partitions']==partition(names,old,c['workers'])
 assert c['anchor'] in old and c['anchor'] not in sum(c['partitions'],[])
 assert len(names)==300 and len(old)==c['retained_count']
 terminal=read(setup/'native-terminal.json');assert any(x['job_id']==c['original_job'] and x['status']==7 and x['trial_status']=='killed' for x in terminal['jobs'])
 assert sha(c['score_verification'])==c['score_verification_sha256']
 for f in read(c['score_verification'])['files']:assert Path(f['path']).stat().st_size==f['bytes'] and sha(f['path'])==f['sha256']
 if fresh:assert not Path(c['output']).exists(),'existing recovery output; reconcile first'
 return names,old

def merge(names,old,shards,parts,anchor):
 assert parts==partition(names,old,len(parts));merged=dict(old)
 for outputs,owned in zip(shards,parts):
  assert set(outputs)==set(owned)|{anchor},'wrong shard coverage'
  assert outputs[anchor]==old[anchor],'frozen/local/concurrent equivalence failed'
  for k in owned:
   assert k not in merged and isinstance(outputs[k],str) and outputs[k].strip()
   merged[k]=outputs[k]
 assert set(merged)==set(names)
 return {n:merged[n] for n in names}
