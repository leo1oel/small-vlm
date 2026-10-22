import pathlib,json,subprocess,concurrent.futures,datetime,hashlib
C=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-10-14-p1a-e11-factorial-0p6b/a03/tier-a-a01')
JOBS=[('x-dist-s42-22667-captions-a01', '536a725c5ea5de57'), ('n-dist-s42-22667-captions-a01', 'a39178fbdc60c392'), ('n-dist-s43-22667-captions-a01', '7431a1e520225885'), ('n-none-s42-22667-captions-a01', 'e93c727a64085b7f'), ('n-none-s43-22667-captions-a01', 'dfcd6e1f6e7adbac'), ('x-sig-s42-22667-scores-a01', '96647b6847f987d8'), ('x-sig-s42-22667-captions-a01', 'fce963d089f07b9e'), ('x-sig-s42-1000-milestone-a01', '67cf13dfd2be287d'), ('x-sig-s42-2500-milestone-a01', 'a4d51bb7e38047da'), ('x-sig-s42-5000-milestone-a01', 'f415073766947a70'), ('x-sig-s42-10000-milestone-a01', 'ab17d9f2a6da6797'), ('x-none-s42-22667-scores-a01', 'd6100561ce4be264'), ('x-none-s42-22667-captions-a01', '8ef76a172fe38aa0'), ('x-none-s42-1000-milestone-a01', '65ff361578b04995'), ('x-none-s42-2500-milestone-a01', '3b44a0d8b6fad6da'), ('x-none-s42-5000-milestone-a01', '20a5b2e0a67b544b'), ('x-none-s42-10000-milestone-a01', '804d6ec93f4f97d2')]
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
