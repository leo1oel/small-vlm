import pathlib,json,subprocess,concurrent.futures,datetime,hashlib
C=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-10-14-p1a-n2-cross-wiring/a01')
JOBS=[('smoke-gpu-n2a-s42-a01', '1d3e284a4f4b501a'), ('smoke-gpu-n2a-s43-a01', '49783aab23c802cd'), ('smoke-gpu-n2b-s42-a01', '1f5185eaa4a964a4'), ('smoke-gpu-n2b-s43-a01', '65196d7fa1de6c7e')]
def one(pair):
 a,jid=pair;d={'attempt':a,'job_id':jid,'at':datetime.datetime.now(datetime.timezone.utc).isoformat()};w=C/a/'worker';r=json.loads((w.parent/'submission.json').read_text());assert r['job_id']==jid and r['status']=='submitted'
 p=subprocess.run(['/usr/local/bin/mlx','job','get','--output','json',jid],text=True,capture_output=True,timeout=45)
 if p.returncode:d['query_error']='mlx_exit_'+str(p.returncode);return d
 j=json.JSONDecoder().raw_decode(p.stdout.lstrip())[0]['job_run'];m=j.get('meta') or {};m=json.loads(m) if isinstance(m,str) else m;d['native']={k:j.get(k,m.get(k)) for k in ('status','arnold_trial_status','arnold_trial_id')}
 for n in ('start.json','inputs.json','training-validation.json','launch-smoke-gpu-evaluation.json','completion.json'):
  p=w/n;d[n]={'exists':p.exists()}
  if p.exists():
   b=p.read_bytes();v=json.loads(b);d[n].update(sha256=hashlib.sha256(b).hexdigest(),data={k:v[k] for k in ('status','phase','exit_code','child_exit_code','error_class','step','part','judge_pending','formal_allowed','steps','schedule_horizon','outputs','files') if k in v})
 return d
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:rows=list(ex.map(one,JOBS))
print(json.dumps({'smokes':rows}))
