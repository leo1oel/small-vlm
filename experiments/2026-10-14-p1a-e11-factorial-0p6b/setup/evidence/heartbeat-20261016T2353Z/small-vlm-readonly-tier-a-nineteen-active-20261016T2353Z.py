import pathlib,json,subprocess,concurrent.futures,datetime,hashlib
C=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup/2026-10-14-p1a-e11-factorial-0p6b/a03/tier-a-a01')
JOBS=[('x-dist-s42-22667-captions-a01', '536a725c5ea5de57'), ('n-dist-s42-22667-captions-a01', 'a39178fbdc60c392'), ('n-dist-s43-22667-captions-a01', '7431a1e520225885'), ('n-none-s42-22667-captions-a01', 'e93c727a64085b7f'), ('n-none-s43-22667-captions-a01', 'dfcd6e1f6e7adbac'), ('x-sig-s42-22667-captions-a01', 'fce963d089f07b9e'), ('x-none-s42-22667-captions-a01', '8ef76a172fe38aa0'), ('x-sig-s43-22667-scores-a01', 'a2720d8f619cdb0c'), ('x-sig-s43-22667-captions-a01', '5504c9b1e16d0e74'), ('x-sig-s43-1000-milestone-a01', '03291bc8cb63c4cb'), ('x-sig-s43-2500-milestone-a01', 'dc3814416f5f7823'), ('x-sig-s43-5000-milestone-a01', '73b015bcd578cfe2'), ('x-sig-s43-10000-milestone-a01', 'f94013d778118ea5'), ('x-dist-s43-22667-scores-a01', 'b4956ffea00b54d0'), ('x-dist-s43-22667-captions-a01', 'fdcb9fd54bb4becb'), ('x-dist-s43-1000-milestone-a01', '91c9b6b960930be2'), ('x-dist-s43-2500-milestone-a01', 'c203a189ced8a22b'), ('x-dist-s43-5000-milestone-a01', 'ff24422ce2668cc8'), ('x-dist-s43-10000-milestone-a01', 'f8b4fe9095f1e4ef')]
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
