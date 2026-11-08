import base64,collections,datetime,gzip,hashlib,json,math,statistics,subprocess
from pathlib import Path
D=Path(__file__).parent;A=D/'public-training-metrics-a05';assert not A.exists()
source=D/'pr-95/experiments/2026-11-05-route-priced-keep/setup/evidence/closeout-started-20261108/formal-outcomes/summary.json';rows=json.loads(source.read_text())
request=[dict(arm=r['arm'],path=r['metrics']['source'],bytes=r['metrics']['source_bytes'],completion_sha256=r['files']['completion.json']['sha256']) for r in rows]
src=r'''
import base64,gzip,hashlib,json,sys
from pathlib import Path
for r in json.load(sys.stdin):
 p=Path(r['path']);assert p.name=='train-'+r['arm']+'-metrics.jsonl' and '/2026-11-05-route-priced-keep/a01/jobs/' in str(p) and p.parent.name=='worker'
 c=p.parent/'completion.json';b=c.read_bytes();assert hashlib.sha256(b).hexdigest()==r['completion_sha256']
 d=json.loads(b);assert d['status']=='passed' and d['head']=='419d042f66a2e0538ebfd07ad592edc47855dee6'
 a=p.stat();assert a.st_size==r['bytes'];b=p.read_bytes();z=p.stat();assert all(getattr(a,k)==getattr(z,k) for k in ['st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_mode']);g=gzip.compress(b,compresslevel=6,mtime=0)
 print(json.dumps(dict(arm=r['arm'],source=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),compressed_bytes=len(g),compressed_sha256=hashlib.sha256(g).hexdigest(),data=base64.b64encode(g).decode())),flush=True)
'''
cmd="python3 -u -c 'import base64;exec(base64.b64decode(\""+base64.b64encode(src.encode()).decode()+"\"))'"
A.mkdir();p=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=15','63662',cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);p.stdin.write(json.dumps(request));p.stdin.close();results=[]
for line in p.stdout:
 r=json.loads(line);g=base64.b64decode(r.pop('data'));assert len(g)==r['compressed_bytes'] and hashlib.sha256(g).hexdigest()==r['compressed_sha256'];b=gzip.decompress(g);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
 (A/(r['arm']+'.jsonl.gz')).write_bytes(g);metrics=[json.loads(s) for s in b.splitlines() if s];steps=[int(x['step']) for x in metrics];assert steps==list(range(1,22668))
 for x in metrics:
  for k in ['loss','grad_norm','route_gate','route_keep','peak_memory_allocated_gib']+['route_keep_l%02d'%v for v in range(1,29)]:assert math.isfinite(x[k])
 post=[x for x in metrics if x['step']>680];grad=max(x['grad_norm'] for x in post);above=[int(x['grad_norm']>10) if x['step']>680 else 0 for x in metrics];max500=max(sum(above[max(0,i-499):i+1]) for i in range(len(above)))
 keep=[x['route_keep'] for x in metrics];min50=min(statistics.mean(keep[i-49:i+1]) for i in range(2267,len(keep)));assert grad<=1000 and max500<=30 and min50>=.03
 final=metrics[-1];tail=metrics[-50:];timing=[x['step_time_s'] for x in metrics if x.get('step_time_s') is not None];old=next(x for x in rows if x['arm']==r['arm'])
 r.update(rows=len(metrics),last_step=22667,max_grad_after680=grad,max_count_grad_above10_in500=max500,min_mean_keep50_after2267=min50,guard_status='passed',last50_train_keep=statistics.mean(x['route_keep'] for x in tail),last50_train_keep_per_layer=[statistics.mean(x['route_keep_l%02d'%v] for x in tail) for v in range(1,29)],step_time_s_mean=statistics.mean(timing),step_time_s_median=statistics.median(timing),peak_memory_allocated_gib=max(x['peak_memory_allocated_gib'] for x in metrics),trainer_runtime_s=final['train_runtime'],training_gpu_hours=4*final['train_runtime']/3600,worker_allocation_gpu_hours=4*old['completion']['elapsed_seconds']/3600)
 results.append(r);print(json.dumps({k:r[k] for k in ['arm','rows','compressed_bytes','guard_status','last50_train_keep','training_gpu_hours']}),flush=True)
p.wait(timeout=30);e=p.stderr.read();out=dict(status='passed' if p.returncode==0 and len(results)==4 else 'incomplete',at=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),results=results,transport_exit=p.returncode,stderr_sha256=hashlib.sha256(e.encode()).hexdigest())
(A/'validation.json').write_text(json.dumps(out,indent=2)+'\n');assert out['status']=='passed'
