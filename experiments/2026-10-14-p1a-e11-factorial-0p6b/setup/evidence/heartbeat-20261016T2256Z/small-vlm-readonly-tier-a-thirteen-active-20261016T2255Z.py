import pathlib,json,subprocess,concurrent.futures,datetime,hashlib
C=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-10-14-p1a-e11-factorial-0p6b/a03/tier-a-a01')
JOBS=[('x-dist-s42-22667-captions-a01', '536a725c5ea5de57'), ('n-dist-s42-22667-captions-a01', 'a39178fbdc60c392'), ('n-dist-s43-22667-captions-a01', '7431a1e520225885'), ('n-none-s42-22667-captions-a01', 'e93c727a64085b7f'), ('n-none-s42-1000-milestone-a01', '3ec49eda9e783ee1'), ('n-none-s42-5000-milestone-a01', 'e13a0274f2401965'), ('n-none-s42-10000-milestone-a01', 'c63b3236b690f57b'), ('n-none-s43-22667-scores-a01', '76603fbc1af848b6'), ('n-none-s43-22667-captions-a01', 'dfcd6e1f6e7adbac'), ('n-none-s43-1000-milestone-a01', '00c1484f8063f362'), ('n-none-s43-2500-milestone-a01', 'aa4ac6ba7bea1f5d'), ('n-none-s43-5000-milestone-a01', '9af392a33029aab8'), ('n-none-s43-10000-milestone-a01', 'e6eb65124dec4754')]
def one(pair):
 a,jid=pair;d={'attempt':a,'job_id':jid,'at':datetime.datetime.now(datetime.timezone.utc).isoformat()};w=C/a/'worker';r=json.loads((w.parent/'submission.json').read_text());assert r['job_id']==jid and r['status']=='submitted'
 p=subprocess.run(['/usr/local/bin/mlx','job','get','--output','json',jid],text=True,capture_output=True,timeout=45)
 if p.returncode:d['query_error']='mlx_exit_'+str(p.returncode);return d
 j=json.JSONDecoder().raw_decode(p.stdout.lstrip())[0]['job_run'];m=j.get('meta') or {};m=json.loads(m) if isinstance(m,str) else m;d['native']={k:j.get(k,m.get(k)) for k in ('status','arnold_trial_status','arnold_trial_id')}
 for n in ('start.json','inputs.json','outputs.json','completion.json'):
  p=w/n;d[n]={'exists':p.exists()}
  if p.exists():
   b=p.read_bytes();v=json.loads(b);d[n].update(sha256=hashlib.sha256(b).hexdigest(),data={k:v[k] for k in ('status','phase','exit_code','child_exit_code','error_class','step','part','benchmark_files','output','files') if k in v})
 return d
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:rows=list(ex.map(one,JOBS))
print(json.dumps({'evaluations':rows}))
