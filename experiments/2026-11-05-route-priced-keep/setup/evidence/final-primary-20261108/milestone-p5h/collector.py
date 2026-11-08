"""Read-only collection and independent audit of the newly completed P5h milestones."""
from pathlib import Path
import base64,datetime,gzip,hashlib,json,subprocess,sys
D=Path(__file__).parent;A=D/'collected-milestone-p5h-a05';O=D/'closeout-observations/20261108T102756Z';jid='9085650b3dc37be3'
assert not A.exists();obs=next(x for x in json.loads((O/'summary.json').read_text()) if x['job_id']==jid);assert obs['completion']['status']=='passed'
row=next(x for x in json.loads((D/'posttrain-submissions.json').read_text()) if x['receipt']['job_id']==jid);C=D/'posttrain-package/configs'/(row['stem']+'.json');assert hashlib.sha256(C.read_bytes()).hexdigest()==row['receipt']['config_sha256'];c=json.loads(C.read_text())
names=['start.json','phases.jsonl','completion.json','evaluation-validation.json']+['evaluation-'+str(s)+'-validation.json' for s in (1000,2500,5000,10000)]
request=dict(config=c,expected={n:obs['files'][n] for n in names},job_id=jid)
src=r'''
from pathlib import Path
import base64,gzip,hashlib,json,sys
x=json.load(sys.stdin);c=x['config'];W=Path(c['control'])/'worker';root=Path(c['root']);seen=set()
def emit(name,p,f):
 p=Path(p);assert p.is_relative_to(root) and 'private' not in str(p).lower() and name not in seen;seen.add(name)
 a=p.stat();assert a.st_size<50*1024*1024;b=p.read_bytes();z=p.stat();assert all(getattr(a,k)==getattr(z,k) for k in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_mode'))
 assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];g=gzip.compress(b,compresslevel=1,mtime=0)
 print(json.dumps(dict(name=name,source=str(p),bytes=len(b),sha256=f['sha256'],transport_bytes=len(g),transport_sha256=hashlib.sha256(g).hexdigest(),data=base64.b64encode(g).decode())),flush=True)
 return json.loads(b) if p.suffix=='.json' else None
d={n:emit('evidence/'+n,W/n,f) for n,f in x['expected'].items()}
assert d['completion.json']['status']=='passed' and d['completion.json']['head']==c['head']
v=d['evaluation-validation.json'];assert v['status']=='passed' and len(v['checkpoints'])==4
for cp in v['checkpoints']:
 p=Path(cp['path']);assert p.parent==W and hashlib.sha256(p.read_bytes()).hexdigest()==cp['sha256'];v=d[p.name]
 assert v['status']=='passed' and v['coco_images']==1000 and v['recap_images']==256 and v['geometry_pairs']==256
 for f in v['files']:
  p=Path(f['path']);rel=p.relative_to(root/'runs/2026-11-05-route-priced-keep/eval');emit('outputs/'+str(rel),p,f)
'''
A.mkdir();cmd="python3 -u -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(src.encode()).decode()+"\"))'"
p=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','63662',cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);p.stdin.write(json.dumps(request));p.stdin.close();files=[]
for line in p.stdout:
 f=json.loads(line);z=base64.b64decode(f.pop('data'));assert len(z)==f['transport_bytes'] and hashlib.sha256(z).hexdigest()==f['transport_sha256'];b=gzip.decompress(z);assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'];q=A/f['name'];q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b);files.append(f)
p.wait(timeout=20);err=p.stderr.read();record=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='passed' if p.returncode==0 and len(files)==32 else 'incomplete',files=files,job_id=jid,exit_code=p.returncode,stderr_sha256=hashlib.sha256(err.encode()).hexdigest());(A/'collection.json').write_text(json.dumps(record,indent=2)+'\n');assert record['status']=='passed'
V=A/'cpu-audit';V.mkdir();view=V/'view';run=view/'runs/2026-11-05-route-priced-keep';run.mkdir(parents=True);(run/'eval').symlink_to(A/'outputs',target_is_directory=True)
assert hashlib.sha256((D/'posttrain-package/validate_eval.py').read_bytes()).hexdigest()==c['sources']['validate_eval.py'];c['root']=str(view)
for cp in c['checkpoints']:cp['eval_dir']=str(run/'eval'/Path(cp['eval_dir']).name)
config=V/'config.json';config.write_text(json.dumps(c,indent=2)+'\n');results=[]
for cp in c['checkpoints']:
 step=cp['step'];prior=json.loads((A/'evidence'/f'evaluation-{step}-validation.json').read_text());dest=V/f'{step}-audit.json'
 q=subprocess.run([sys.executable,str(D/'posttrain-package/validate_eval.py'),str(config),str(step),prior['checkpoint'],str(dest)],capture_output=True,text=True);assert q.returncode==0,(q.returncode,hashlib.sha256(q.stderr.encode()).hexdigest());got=json.loads(dest.read_text())
 for key in ['status','head','arm','profile','step','checkpoint','self_distill_path','coco_images','recap_images','geometry_pairs','centroid_train','centroid_val','likelihood_items','caption_count','caption_token_nll','inference_keep']:assert got[key]==prior[key],key
 results.append({k:got[k] for k in ['arm','step','caption_token_nll','inference_keep','coco_images','geometry_pairs']})
(V/'summary.json').write_text(json.dumps(dict(status='passed',results=results,source_collection_sha256=hashlib.sha256((A/'collection.json').read_bytes()).hexdigest()),indent=2)+'\n');print(json.dumps({'status':'passed','files':len(files),'results':results}))
