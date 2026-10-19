
import json,pathlib,subprocess,re,datetime,hashlib,concurrent.futures
ROOT=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed');EXP='2026-10-14-p1a-e11-factorial-0p6b'
JOBS=[('x-dist',43,'0b5d21e3cd5c1494'),('x-none',43,'8bd64fd6ed448c7a'),('x-sig',43,'fcf0d30ed9c71610')]
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def one(t):
 a,s,jid=t;out={'at':now(),'arm':a,'seed':s,'job':jid}
 r=subprocess.run(['/usr/local/bin/mlx','job','get','--output','json',jid],capture_output=True,text=True,timeout=45)
 if r.returncode:out['query_error']='mlx_exit_'+str(r.returncode);return out
 j=json.JSONDecoder().raw_decode(r.stdout.lstrip())[0]['job_run'];m=j.get('meta') or {}
 if isinstance(m,str):m=json.loads(m)
 out['native']={k:j.get(k,m.get(k)) for k in ('status','arnold_trial_status','arnold_trial_id')}
 attempt='identity-smoke-x-dist-s42-a03' if (a,s)==('x-dist',42) else f'{a}-s{s}-a03'
 w=ROOT/'setup'/EXP/'a03'/attempt/'worker';run=ROOT/'runs'/EXP/a/'0.6b'/f's{s}'/'cosine'
 p=w/'data-stage.json';out['data_verified']=False
 if p.exists():
  d=json.loads(p.read_text());out['data_verified']=d.get('status');out['data_count']=d.get('file_count')
 p=w/'completion.json';out['completion']=None
 if p.exists():
  d=json.loads(p.read_text());out['completion']={k:d.get(k) for k in ('status','phase','exit_code','child_exit_code','error_class')};out['completion_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
 p=w/'training.log';out['progress']=None
 if p.exists():
  with p.open('rb') as f:f.seek(max(0,p.stat().st_size-262144));tail=f.read().decode(errors='replace')
  steps=re.findall(r'(\d+)\s*/\s*22667',tail)
  if steps:out['progress']=int(steps[-1])
 out['checkpoints']=[]
 for step in (1000,2500,5000,10000,22667):
  p=run/f'checkpoint-{step}'/'checkpoint_complete.json'
  if p.exists():
   d=json.loads(p.read_text());out['checkpoints'].append({k:d.get(k) for k in ('global_step','world_size')})
 return out
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:rows=list(ex.map(one,JOBS))
print(json.dumps({'jobs':rows}))
