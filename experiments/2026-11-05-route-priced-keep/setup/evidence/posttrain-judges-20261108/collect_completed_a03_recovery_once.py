"""Missing-only recovery of collector schema error: milestone geometry has 256 pairs."""
import base64
import datetime
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

D = Path(__file__).parent
A = D / 'collected-posttrain-a03'
O = D / 'closeout-observations/20261108T090708Z'
head = '419d042f66a2e0538ebfd07ad592edc47855dee6'
jobs = {x['job_id']: x for x in json.loads((O/'summary.json').read_text())}
requests = []
for receipt_name, package in [('posttrain-submissions.json','posttrain-package'), ('return-a02-submissions.json','return-package-a02')]:
    for row in json.loads((D/receipt_name).read_text()):
        jid = row['receipt']['job_id']
        observed = jobs[jid]
        if observed['completion'] is None:
            continue
        assert observed['completion']['status'] == 'passed'
        cp = D/package/'configs'/(row['stem']+'.json')
        assert hashlib.sha256(cp.read_bytes()).hexdigest() == row['receipt']['config_sha256']
        c = json.loads(cp.read_text())
        names = ['start.json','phases.jsonl','completion.json']
        names += [n for n in observed['files'] if n.endswith('-validation.json')]
        expected = {n: observed['files'][n] for n in names}
        requests.append(dict(job_id=jid, config=c, expected=expected))
assert len(requests)==10

src = r'''
import base64,gzip,hashlib,json,sys
from pathlib import Path
x=json.load(sys.stdin);head=x['head'];root=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed');run=root/'runs/2026-11-05-route-priced-keep'
sha=lambda b:hashlib.sha256(b).hexdigest()
sent=set();existing={v['name']:v for v in x['existing']}
def emit(name,p,identity=None):
 p=Path(p);assert 'private' not in str(p) and p.is_relative_to(root)
 assert name not in sent;sent.add(name)
 before=p.stat();b=p.read_bytes();after=p.stat()
 keys=['st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_mode']
 assert all(getattr(before,k)==getattr(after,k) for k in keys) and len(b)<50*1024*1024
 if identity:
  assert sha(b)==identity['sha256']
  if 'bytes' in identity:assert len(b)==identity['bytes']
 if name in existing:
  v=existing[name];assert sha(b)==v['sha256'] and len(b)==v['bytes'];print(json.dumps(dict(name=name,reused=True)),flush=True)
  return json.loads(b) if p.suffix=='.json' else None
 z=gzip.compress(b,compresslevel=1,mtime=0)
 print(json.dumps(dict(name=name,source=str(p),bytes=len(b),sha256=sha(b),transport_bytes=len(z),transport_sha256=sha(z),data=base64.b64encode(z).decode())),flush=True)
 return json.loads(b) if p.suffix=='.json' else None
for q in x['requests']:
 c=q['config'];jid=q['job_id'];W=Path(c['control'])/'worker';assert c['head']==head
 d={}
 for n,identity in q['expected'].items():d[n]=emit('evidence/'+jid+'/'+n,W/n,identity)
 done=d['completion.json'];assert done['status']=='passed' and done['exit_code']==0 and done['head']==head
 if c['kind']=='posttrain-eval':
  outer=d['evaluation-validation.json'];assert outer['status']=='passed' and outer['head']==head and outer['arm']==c['arm']
  for cp in outer['checkpoints']:
   p=Path(cp['path']);assert p.parent==W and sha(p.read_bytes())==cp['sha256']
   v=d[p.name];assert v['status']=='passed' and v['step']==cp['step'] and v['self_distill_path']=='single'
   assert v['coco_images']==1000 and v['recap_images']==256 and v['geometry_pairs']==(1000 if v['step']==22667 else 256)
   if v['step']==22667:
    assert v['caption_count']==300 and v['centroid_train']==v['centroid_val']==5000
    assert v['likelihood_items']==dict(pope=9000,sugarcrepe=7511,imagenet100_zeroshot=1000)
   for f in v['files']:
    p=Path(f['path']);rel=p.relative_to(run/'eval');emit('outputs/eval/'+str(rel),p,f)
  if outer['profile']=='final':
   v=d['probe-validation.json'];assert v['status']=='passed' and v['images']==200 and v['layers']==28
   p=Path(v['path']);rel=p.relative_to(run/'probe');emit('outputs/probe/'+str(rel),p,v)
 else:
  assert c['kind']=='checkpoint-return'
  v=d['return-validation.json'];assert v['status']=='passed' and v['head']==head and v['arm']==c['arm']
  assert v['steps']==[1000,2500,5000,10000,22667] and v['optimizer'] is False and v['files']==45
  p=Path(v['record']);assert p.is_relative_to(W/'return-record')
  emit('outputs/return/'+c['run_name']+'/checkpoints.json',p,dict(sha256=v['record_sha256']))
'''
prior=json.loads((A/'collection.json').read_text());assert prior['status']=='incomplete'
for item in prior['files']:
    b=(A/item['name']).read_bytes();assert len(b)==item['bytes'] and hashlib.sha256(b).hexdigest()==item['sha256']
with (A/'collection-recovery.invoked').open('x') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n')
command="python3 -u -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(src.encode()).decode()+"\"))'"
p=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','63662',command],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
p.stdin.write(json.dumps(dict(head=head,requests=requests,existing=prior['files'])));p.stdin.close()
rows=[]
for line in p.stdout:
    item=json.loads(line)
    if item.get('reused'):
        old=next(x for x in prior['files'] if x['name']==item['name']);b=(A/old['name']).read_bytes();assert len(b)==old['bytes'] and hashlib.sha256(b).hexdigest()==old['sha256'];rows.append(old);continue
    z=base64.b64decode(item.pop('data'))
    assert len(z)==item['transport_bytes'] and hashlib.sha256(z).hexdigest()==item['transport_sha256']
    b=gzip.decompress(z);assert len(b)==item['bytes'] and hashlib.sha256(b).hexdigest()==item['sha256']
    dest=(A/item['name']).resolve();assert dest.is_relative_to(A.resolve())
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('xb') as f:f.write(b)
    rows.append(item)
p.wait(timeout=10);err=p.stderr.read()
record=dict(status='passed' if p.returncode==0 else 'incomplete',exit_code=p.returncode,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),head=head,source_observation=str(O),jobs=[q['job_id'] for q in requests],files=rows,stderr_sha256=hashlib.sha256(err.encode()).hexdigest())
record['recovery']='Correct collector-only milestone geometry expectation from 1000 to the prescribed 256; reuse already SHA-verified files without overwriting.'
record['prior_collection_sha256']=hashlib.sha256((A/'collection.json').read_bytes()).hexdigest()
(A/'collection-recovery.json').write_text(json.dumps(record,indent=2)+'\n')
assert p.returncode==0,'Incomplete read-only collection; reconcile partial receipt before reuse'
print(json.dumps(dict(status='passed',jobs=len(requests),files=len(rows),bytes=sum(v['bytes'] for v in rows))))
