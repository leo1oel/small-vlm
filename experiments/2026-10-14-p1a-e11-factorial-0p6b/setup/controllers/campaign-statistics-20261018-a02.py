import datetime,gzip,hashlib,json,sys
from pathlib import Path
T=Path('/Users/bytedance/Desktop/code/pr-50');ID='2026-10-14-p1a-e11-factorial-0p6b';E=T/'experiments'/ID;D=E/'results/campaign-statistics-20261018-a02';sha=lambda b:hashlib.sha256(b).hexdigest()
INPUT=Path('/tmp/small-vlm-pr50-statistics-raw-inputs-20261018-a02');assert not INPUT.exists();INPUT.mkdir();
for arm in ['n-dist','n-none','x-dist','x-none','x-sig']:
 for seed in (42,43):
  name=f'{arm}-s{seed}';src=E/'results'/name;dst=INPUT/name;dst.mkdir();m=json.loads((src/'collected.json').read_text())
  for n,f in m['files'].items():
   q=src/n
   if not q.exists():
    assert n=='capeval-captions.json.gz';continue
   b=gzip.decompress(q.read_bytes()) if n.endswith('.gz') else q.read_bytes();assert len(b)==f['bytes'] and sha(b)==f['sha256'];r=dst/(n[:-3] if n.endswith('.gz') else n);r.parent.mkdir(parents=True,exist_ok=True);r.write_bytes(b)
assert not D.exists();sys.path.insert(0,str(T/'devtools'));import eval_stats as s
assert s.DRAWS==10000 and s.SEED==20261014
pairs=[('visual-prior','n-none','n-dist'),('interface-dist','n-dist','x-dist'),('interface-none','n-none','x-none'),('teacher-fidelity','x-dist','x-sig')]
D.mkdir();(D/'invoked.json').write_text(json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stats_source_sha256':sha((T/'devtools/eval_stats.py').read_bytes()),'draws':s.DRAWS,'bootstrap_seed':s.SEED,'matched_training_seeds':[42,43],'gpu_calls':0,'judge_calls':0},indent=2)+'\n')
for label,a,b in pairs:
 da=[INPUT/f'{a}-s{x}' for x in (42,43)];db=[INPUT/f'{b}-s{x}' for x in (42,43)]
 v=s.decide(da,db);s.write_json(D/(label+'.json'),v);print(json.dumps({'comparison':label,'metrics':v['metrics']}),flush=True)
(D/'completion.json').write_text(json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed','comparisons':4,'gpu_calls':0,'judge_calls':0,'files':{p.name:sha(p.read_bytes()) for p in D.glob('*.json')}},indent=2)+'\n')
