"""Merge disjoint, verified parent/shard records into fetch-compatible delivery records."""
from pathlib import Path
import json,datetime,re
from shard_ops import read,write,sha
from return_ops import validate,verify_gate,validate_partition

def merge_records(original,records,setup):
 expected={(r['run'],k['step']):(r,k) for r in original['runs'] for k in r['checkpoints']};found={};out={}
 for record in records:
  run=record['run'];assert record['experiment']==original['experiment'] and record['runner']=='seed' and record['container']=='data'
  base='yiming/small-vlm/runs/seed/'+original['experiment']+'/'+run
  assert record['prefix']==base
  for name,entry in record['checkpoints'].items():
   assert re.fullmatch(r'checkpoint-[0-9]+',name)
   key=(run,int(name.split('-')[1]));assert key in expected and key not in found,'wrong coverage or overlapping shard records'
   r,ck=expected[key];assert record['source']==r['source'] and not entry['optimizer'];ident=read(Path(setup)/ck['identity']);assert set(entry['files'])==set(ident['files'])
   for n,f in entry['files'].items():
    assert f['blob']==base+'/'+name+'/'+n and f['bytes']==ident['files'][n]['size'] and re.fullmatch(r'[0-9a-f]{64}',f['sha256'])
    if n in ck['known_sha256']:assert f['sha256']==ck['known_sha256'][n]
   if run not in out:out[run]={k:v for k,v in record.items() if k!='checkpoints'};out[run]['checkpoints']={}
   out[run]['checkpoints'][name]=entry;found[key]=entry
 assert set(found)==set(expected),'delivery not complete'
 return out,sum(sum(f['bytes'] for f in e['files'].values()) for e in found.values())

def aggregate(setup):
 setup=Path(setup);configs=[read(p) for p in sorted((setup/'configs').glob('return-r02-s*.json'))];assert len(configs)==2
 records=[];proof=[]
 for c in configs:
  validate(c,setup);w=Path(c['control'])/'worker';done=read(w/'completion.json');assert done['status']=='passed' and done['head']==c['head'];gate=verify_gate(c,setup)
  proof.append({'control':c['control'],'completion_sha256':sha(w/'completion.json'),'gate_sha256':sha(w/'return-gate.json')})
  records.extend(read(x['path']) for x in gate['records'].values())
 c=configs[0];plan=read(setup/c['parent']['plan']);validate_partition(plan);records.extend(read(x['path']) for x in plan['inherited_records']);original=read(c['parent']['config']['path']);oldsetup=Path(c['parent']['config']['path']).parent.parent
 merged,total=merge_records(original,records,oldsetup);out=setup/'aggregate';out.mkdir(exist_ok=False);paths={}
 for name,record in merged.items():
  p=out/'results'/name/'checkpoints.json';write(p,record);paths[name]={'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
 gate={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','head':c['head'],'optimizer':False,'checkpoints':len(plan['required']),'bytes':total,'records':paths,'inherited_records':plan['inherited_records'],'shards':proof,'scientific_acceptance':False};write(out/'delivery-gate.json',gate);return gate
if __name__=='__main__':
 import sys
 print(json.dumps(aggregate(sys.argv[1])))
