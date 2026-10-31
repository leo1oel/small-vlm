"""One bounded completion-first observation; aggregate only already completed shards."""
from pathlib import Path
import subprocess,json,hashlib,base64,gzip,datetime
D=Path('/tmp/small-vlm-relaunch-20261028');C=D/'closeout-20261030'
program=r'''from pathlib import Path
import sys,json,hashlib,base64,gzip,subprocess,datetime,time
R=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed/setup');rows=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p):
 for attempt in range(5):
  try:return json.loads(Path(p).read_text())
  except (FileNotFoundError,json.JSONDecodeError):
   if attempt==4:raise
   time.sleep(.2)
for pr,e in [(80,'2026-10-23-stage1-hf-mix'),(82,'2026-10-24-route-selfdistill')]:
 setup=R/e/'checkpoint-return-r02-parallel-20261030';plan=json.loads((setup/'partition-plan.json').read_text());row={'pr':pr,'experiment':e,'inherited_checkpoints':len(plan['completed']),'shards':[],'files':[]};all_passed=True;paths=[]
 for i in range(2):
  config=setup/f'configs/return-r02-s{i}.json';c=json.loads(config.read_text());control=Path(c['control']);w=control/'worker';s={'index':i,'expected_checkpoints':len(plan['shards'][i]),'control':str(control)}
  for n in ['submission.json','worker/completion.json','worker/return-progress.json','worker/error-public.json','worker/return-error-public.json','worker/return-gate.json','worker/start.json']:
   p=control/n
   if p.exists():s[n]=readj(p);paths.append((p,f'evidence/shard-s{i}/'+n))
  if 'worker/completion.json' not in s:
   all_passed=False
   if 'submission.json' in s:
    r=subprocess.run(['/usr/local/bin/mlx','job','get','--output','json',s['submission.json']['job_id']],capture_output=True,text=True,timeout=60)
    if r.returncode==0:
     v=json.JSONDecoder().raw_decode(r.stdout.lstrip())[0]['job_run'];m=v.get('meta') or {};m=json.loads(m) if isinstance(m,str) else m;s['native']={k:v.get(k,m.get(k)) for k in ['status','arnold_trial_status','arnold_trial_id']}
    else:s['native_error']={'exit_code':r.returncode}
  else:
   all_passed=all_passed and s['worker/completion.json']['status']=='passed'
   for p in w.glob('*.json'):
    item=(p,f'evidence/shard-s{i}/worker/'+p.name)
    if item not in paths:paths.append(item)
   p=w/'phases.jsonl'
   if p.exists():paths.append((p,f'evidence/shard-s{i}/worker/phases.jsonl'))
  row['shards'].append(s)
 if all_passed:
  sys.path.insert(0,str(setup));from aggregate import aggregate,merge_records;from return_ops import validate,verify_gate
  gatepath=setup/'aggregate/delivery-gate.json'
  if not gatepath.exists():aggregate(setup)
  gate=json.loads(gatepath.read_text());assert gate['status']=='passed'
  c=json.loads((setup/'configs/return-r02-s0.json').read_text());original=json.loads(Path(c['parent']['config']['path']).read_text());original_setup=Path(c['parent']['config']['path']).parent.parent
  for i in range(2):
   ci=json.loads((setup/f'configs/return-r02-s{i}.json').read_text());validate(ci,setup);verify_gate(ci,setup)
  records=[]
  for name,ref in gate['records'].items():
   p=Path(ref['path']);assert sha(p)==ref['sha256'];records.append(json.loads(p.read_text()));paths.append((p,'canonical/'+name+'/checkpoints.json'))
  _,total=merge_records(original,records,original_setup);assert total==gate['bytes'] and gate['checkpoints']==len(plan['required']);row['verified_delivery']=gate;paths.append((gatepath,'evidence/delivery-gate.json'))
 for p,rel in paths:
  try:b=p.read_bytes()
  except FileNotFoundError:
   if p.name=='return-progress.json':continue
   raise
  row['files'].append({'relative':rel,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'data':base64.b64encode(gzip.compress(b,mtime=0)).decode()} )
 rows.append(row)
b=json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'rows':rows}).encode();z=gzip.compress(b,mtime=0);print(json.dumps({'sha256':hashlib.sha256(z).hexdigest(),'data':base64.b64encode(z).decode()}))
'''
r=subprocess.run(['ssh','63662','python3','-'],input=program,text=True,capture_output=True,timeout=300);assert r.returncode==0,r.stderr[-1000:];v=json.loads(r.stdout);z=base64.b64decode(v['data']);assert hashlib.sha256(z).hexdigest()==v['sha256'];d=json.loads(gzip.decompress(z))
for row in d['rows']:
 exp=Path(f'/Users/bytedance/Desktop/code/pr-{row["pr"]}/experiments')/row['experiment'];pkg=exp/'setup/checkpoint-return-r02-parallel-20261030'
 for f in row['files']:
  b=gzip.decompress(base64.b64decode(f.pop('data')));assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];p=(exp/'results'/f['relative'].removeprefix('canonical/')) if f['relative'].startswith('canonical/') else pkg/f['relative'];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 print(json.dumps({k:v for k,v in row.items() if k!='files'}))
path=C/('parallel-observation-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json');path.write_text(json.dumps(d,indent=2)+'\n');print(path)
