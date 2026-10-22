import pathlib,json,subprocess,concurrent.futures,datetime,hashlib
C=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-10-14-p1a-e11-factorial-0p6b/a03/tier-a-a01')
JOBS=[('n-dist-s42-22667-captions-a01', 'a39178fbdc60c392'), ('n-dist-s43-22667-captions-a01', '7431a1e520225885'), ('n-none-s42-22667-captions-a01', 'e93c727a64085b7f'), ('n-none-s43-22667-captions-a01', 'dfcd6e1f6e7adbac'), ('x-sig-s42-22667-captions-a01', 'fce963d089f07b9e'), ('x-none-s42-22667-captions-a01', '8ef76a172fe38aa0'), ('x-sig-s43-22667-captions-a01', '5504c9b1e16d0e74'), ('x-dist-s43-22667-captions-a01', 'fdcb9fd54bb4becb'), ('x-none-s43-22667-scores-a01', 'd19ded62d1739c4f'), ('x-none-s43-22667-captions-a01', '6701cc54fd1e3a0d'), ('x-none-s43-1000-milestone-a01', 'd2bd0376c2ce094c'), ('x-none-s43-2500-milestone-a01', '2d911328d6dee828'), ('x-none-s43-5000-milestone-a01', '2c8b695b6c822bf8'), ('x-none-s43-10000-milestone-a01', '4b7b463fbd7008e3')]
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
