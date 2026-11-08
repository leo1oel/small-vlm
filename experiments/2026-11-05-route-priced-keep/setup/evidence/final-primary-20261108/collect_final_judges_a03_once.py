"""Read-only public collection of already completed judges; no scheduler or API calls."""
from pathlib import Path
import base64,datetime,gzip,hashlib,json,subprocess
D=Path(__file__).parent;O=D/'closeout-observations/20261108T095618Z';A=D/'collected-judges-a03'
if A.exists():raise SystemExit('existing collection: inspect receipt; do not replay')
obs={x['job_id']:x for x in json.loads((O/'summary.json').read_text())};requests=[]
for row in json.loads((D/'final-judge-a03-submissions.json').read_text()):
 cp=D/'final-judge-package-a03/configs'/(row['stem']+'.json');b=cp.read_bytes();assert hashlib.sha256(b).hexdigest()==row['receipt']['config_sha256']
 c=json.loads(b);o=obs[row['receipt']['job_id']];assert o['completion']['status']=='passed' and o['completion']['exit_code']==0
 names=['start.json','phases.jsonl','completion.json','judge-validation.json','runtime.json','judge-cache.json']
 requests.append(dict(job_id=o['job_id'],config=c,expected={n:o['files'][n] for n in names}))
assert len(requests)==4
remote=r'''
import base64,gzip,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);R=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed');seen=set()
def emit(name,p,identity):
 p=Path(p);assert p.is_relative_to(R) and 'private' not in str(p).lower() and name not in seen;seen.add(name)
 before=p.stat();assert before.st_size<50*1024*1024;b=p.read_bytes();after=p.stat()
 assert all(getattr(before,k)==getattr(after,k) for k in ['st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_mode'])
 sha=hashlib.sha256(b).hexdigest();assert sha==identity['sha256'] and len(b)==identity['bytes']
 z=gzip.compress(b,compresslevel=1,mtime=0)
 print(json.dumps(dict(name=name,source=str(p),bytes=len(b),sha256=sha,transport_bytes=len(z),transport_sha256=hashlib.sha256(z).hexdigest(),data=base64.b64encode(z).decode())),flush=True)
 return json.loads(b) if p.suffix=='.json' else None
for q in x:
 c=q['config'];W=Path(c['control'])/'worker';E=Path(c['eval_dir']);done=None;v=None
 for n,identity in q['expected'].items():
  value=emit('evidence/'+q['job_id']+'/'+n,W/n,identity)
  if n=='completion.json':done=value
  if n=='judge-validation.json':v=value
 assert done['status']=='passed' and done['exit_code']==0 and done['head']==c['head']
 assert v['status']=='passed' and v['head']==c['head'] and v['arm']==c['arm'] and v['samples']==300 and v['passes']==3
 assert hashlib.sha256(Path(c['captions']).read_bytes()).hexdigest()==v['captions_sha256']
 assert len(v['files'])==13
 for f in v['files']:
  p=Path(f['path']);assert p.is_relative_to(E)
  emit('outputs/'+c['arm']+'/'+str(p.relative_to(E)),p,f)
'''
A.mkdir();(A/'request.json').write_text(json.dumps(requests,indent=2)+'\n')
cmd="python3 -u -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(remote.encode()).decode()+"\"))'"
p=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=20','63662',cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
p.stdin.write(json.dumps(requests));p.stdin.close();rows=[]
try:
 for line in p.stdout:
  f=json.loads(line);z=base64.b64decode(f.pop('data'));assert len(z)==f['transport_bytes'] and hashlib.sha256(z).hexdigest()==f['transport_sha256']
  b=gzip.decompress(z);assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256']
  dest=(A/f['name']).resolve();assert dest.is_relative_to(A.resolve());dest.parent.mkdir(parents=True,exist_ok=True)
  with dest.open('xb') as out:out.write(b)
  rows.append(f)
 p.wait(timeout=20);err=p.stderr.read()
finally:
 record=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed' if p.returncode==0 and len(rows)==76 else 'incomplete',exit_code=p.returncode,head='419d042f66a2e0538ebfd07ad592edc47855dee6',files=rows,source_observation=str(O),jobs=[r['job_id'] for r in requests])
 if p.returncode is not None:record['stderr_sha256']=hashlib.sha256(err.encode()).hexdigest()
 (A/'collection.json').write_text(json.dumps(record,indent=2)+'\n')
assert record['status']=='passed'
print(json.dumps(dict(status='passed',jobs=4,files=len(rows),bytes=sum(x['bytes'] for x in rows))))
