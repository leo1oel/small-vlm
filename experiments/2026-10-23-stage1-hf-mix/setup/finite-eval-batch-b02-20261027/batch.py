"""Run one closed, finite evaluation queue, then exit. Not a recurring automation."""
import concurrent.futures,datetime,fcntl,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def atomic(p,v):
 p=Path(p);q=p.with_name(p.name+'.tmp-'+str(os.getpid()));write(q,v);os.replace(q,p)
def github(pr):
 base='repos/leo1oel/small-vlm';endpoints={'head':f'{base}/pulls/{pr}','comments':f'{base}/issues/{pr}/comments?per_page=100','reviews':f'{base}/pulls/{pr}/reviews?per_page=100','reviewcomments':f'{base}/pulls/{pr}/comments?per_page=100'}
 def one(kv):
  k,url=kv;r=subprocess.run(['gh','api','--paginate','--slurp',url],capture_output=True,text=True,timeout=40);assert r.returncode==0,'GitHub read failed'
  pages=json.loads(r.stdout);v=pages[0] if k=='head' else [x for page in pages for x in page]
  if k=='head':v={a:v[a] for a in ['state','head','labels']};v={'state':v['state'],'head':v['head']['sha'],'labels':sorted(x['name'] for x in v['labels'])}
  else:v=[{a:x.get(a) for a in ['id','updated_at','state','commit_id','body']} for x in v]
  return k,v
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as p:data=dict(p.map(one,endpoints.items()))
 assert data['head']['state']=='open' and 'exp:approved' in data['head']['labels'],'approval no longer active'
 return {'data':data,'sha256':hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()}
def remote(plan,action,key=None,attestation=None):
 args=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','63662','python3',plan['remote']+'/remote_queue.py',plan['remote']+'/plan.json',action]
 if key:args.append(key)
 r=subprocess.run(args,input=json.dumps(attestation) if attestation else None,capture_output=True,text=True,timeout=600 if action=='observe' else 280)
 assert r.returncode==0,'remote transaction failed; do not replay submissions'
 v=json.loads(r.stdout);assert v.get('status')!='blocked';return v
def ready(plan,status):
 states=status['tasks'];tasks=[]
 if any(x.get('attention') for x in states.values()):return []
 for t in plan['tasks']:
  if t['kind']=='caption' or states.get(t['key'],{}).get('invoked'):continue
  if all(states.get(d,{}).get('passed') for d in t.get('depends_on',[])):tasks.append(t)
 return tasks
def main(path):
 root=Path(path).parent;plan=read(path);assert all(sha(root/n)==h for n,h in plan['sources'].items())
 assert plan['max_seconds']==172800 and plan['gpu_cap']==8 and plan['cpu_judge_cap']==2
 with (root/'batch.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  evidence=root/'evidence';evidence.mkdir(exist_ok=True);start=evidence/'batch-start.json';assert not start.exists(),'batch invocation consumed'
  expected=read(evidence/'launch-github-baseline.json');baseline={str(pr):github(pr) for pr in [80,82]};assert {k:v['sha256'] for k,v in baseline.items()}==expected['fingerprints']
  write(start,{'at':now(),'pid':os.getpid(),'plan_sha256':sha(path),'fixed_task_count':49,'initial_caption_jobs':8,'remaining_gpu_jobs':33,'dependent_cpu_judges':8,'gpu_cap':8,'cpu_judge_cap':2,'deadline_seconds':172800,'recurring_automation':False,'auto_retry':False,'github':baseline})
  began=time.monotonic();index=0
  try:
   while True:
    assert not (root/'STOP').exists(),'operator STOP'
    assert time.monotonic()-began<plan['max_seconds'],'finite batch deadline'
    status=remote(plan,'observe');index+=1;atomic(evidence/'latest.json',status)
    if any(x.get('attention') for x in status['tasks'].values()):raise RuntimeError('job failure or uncertain outcome requires diagnosis')
    if len(status['tasks'])==49 and all(x.get('passed') for x in status['tasks'].values()):
     write(evidence/'batch-completion.json',{'at':now(),'status':'passed','scope':'fixed GPU measures and three-pass CPU judging only','scientific_acceptance':False,'statistics_and_checkpoint_returns_pending':True});break
    for task in ready(plan,status):
     cap='gpu_active' if task['gpus'] else 'cpu_judge_active';limit=8 if task['gpus'] else 2
     if status[cap]>=limit:continue
     live={str(pr):github(pr) for pr in [80,82]};assert all(live[k]['sha256']==baseline[k]['sha256'] for k in baseline),'new PR state requires review before next launch'
     att={'at':now(),'status':'unchanged-approved','fingerprints':{k:v['sha256'] for k,v in live.items()},'heads':{k:v['data']['head']['head'] for k,v in live.items()}}
     write(evidence/(task['key']+'-dispatch-invoked.json'),{'at':now(),'task':task,'github':att})
     status=remote(plan,'dispatch',task['key'],att);s=status['tasks'][task['key']];assert s.get('submission')
     write(evidence/(task['key']+'-submission.json'),s['submission']);atomic(evidence/'latest.json',status)
    # This wait serves only this immutable finite batch; no new work discovery,
    # periodic user notifications, restart, cron, or Codex automation is installed.
    time.sleep(60)
  except BaseException as e:
   write(evidence/'batch-blocked.json',{'at':now(),'status':'blocked','error_class':type(e).__name__,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)],'action':'Preserve running jobs and outputs; review public receipts before any restart.'});raise
if __name__=='__main__':
 os.umask(0o077)
 try:main(sys.argv[1])
 except BaseException:raise SystemExit(2)
