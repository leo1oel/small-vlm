"""Finite CPU-only drain gate. Releases one existing logical slot; never submits Merlin jobs."""
import datetime,hashlib,json,os,pathlib,subprocess,sys,time,traceback
os.umask(0o077);sys.dont_write_bytecode=True
ROOT=pathlib.Path(__file__).resolve().parent
CVLA=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/context-for-vla')
POOL=CVLA/'logs/resident-pool-20261018';QUEUE=CVLA/'logs/core-pacer-20261017/queue.d/small-vlm-one8-20261019.json'
sys.path[:0]=[str(CVLA/'scripts/resident_pool'),str(CVLA/'scripts')]
from common import save
from wandb_sync_pilot import SharedDirectoryLock

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def create(p,v):
 with pathlib.Path(p).open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def native(job):
 p=subprocess.run(['/usr/local/bin/mlx','job','get','--output','json',job],capture_output=True,text=True,timeout=45)
 if p.returncode:raise RuntimeError('native state unavailable')
 j=json.JSONDecoder().raw_decode(p.stdout.lstrip())[0]['job_run'];m=j.get('meta',{})
 if isinstance(m,str):m=json.loads(m)
 return dict(at=now(),job_id=job,**{k:m.get(k,j.get(k)) for k in ['status','arnold_trial_status','arnold_trial_id']})
def verify_probe(item):
 w=pathlib.Path(item['control'])/'worker';v=read(w/'centroid-verification.json');c=read(w/'completion.json');out=pathlib.Path(item['output'])
 assert c['status']=='passed' and c['exit_code']==0 and c['phase']=='completed'
 assert v['status']=='passed' and v['n_train']==v['n_val']==5000
 assert sha(out/'centroid_correct.json')==v['correct_sha256'] and sha(out/'centroid_probe.json')==v['probe_sha256']
 return dict(item,completion_sha256=sha(w/'completion.json'),proof_sha256=sha(w/'centroid-verification.json'))
def main():
 create(ROOT/'handoff-invoked.json',dict(at=now(),pid=os.getpid(),timeout_seconds=21600))
 plan=read(ROOT/'plan.json')
 for rel,digest in plan['pins'].items():assert sha(ROOT/rel)==digest
 withdrawal=read(ROOT/'withdrawal.json');assert len(withdrawal['jobs'])==33
 for r in withdrawal['jobs']:assert r['status'] in [5,7] and r['pre_science'] is True
 reused=[verify_probe(i) for i in plan['completed_reuse']];drained={};errors={}
 deadline=time.monotonic()+21600
 while len(drained)<len(plan['draining']):
  if (ROOT/'STOP').exists():raise RuntimeError('stop requested')
  if time.monotonic()>deadline:raise TimeoutError('drain deadline')
  for item in plan['draining']:
   if item['name'] in drained:continue
   c=pathlib.Path(item['control'])/'worker/completion.json'
   if not c.exists():continue
   proof=verify_probe(item)
   sub=read(pathlib.Path(item['control'])/'submission.json')
   try:state=native(sub['job_id'])
   except RuntimeError:
    errors[item['name']]=errors.get(item['name'],0)+1
    if errors[item['name']]>=2:raise
    continue
   if state['status'] in [4,5,7]:
    assert state['status']==4 and state['arnold_trial_status']=='finished','unexpected terminal native status'
    drained[item['name']]=dict(proof,native=state)
  save(ROOT/'handoff-progress.json',dict(at=now(),phase='waiting-for-two-original-probes',completed=len(drained),remaining=[i['name'] for i in plan['draining'] if i['name'] not in drained]))
  if len(drained)<2:time.sleep(60)
 # Release only a committed held logical task, once, under the pool's own lock.
 while True:
  if (ROOT/'STOP').exists():raise RuntimeError('stop requested')
  try:lock=SharedDirectoryLock(CVLA/'runs/submit.lock.d');lock.__enter__();break
  except RuntimeError:
   if time.monotonic()>deadline:raise TimeoutError('queue lock deadline')
   time.sleep(15)
 try:
  entry=read(QUEUE);assert len(entry)==1 and entry[0]['hold'] is True
  task=read(POOL/'tasks'/(plan['task_id']+'.json'));assert task['state']=='queued' and task['gpu']==8
  receipt=dict(at=now(),all_standalones_terminal=True,approved_heads=plan['approved_heads'],withdrawn=withdrawal['jobs'],reused=reused,drained=list(drained.values()),gpu_cap=8,new_native_jobs=0)
  create(ROOT/'handoff-passed.json',receipt)
  entry[0]['hold']=False;entry[0]['handoff_evidence']=str(ROOT/'handoff-passed.json');save(QUEUE,entry)
  save(ROOT/'handoff-completion.json',dict(at=now(),status='passed',phase='logical-task-released',task_id=plan['task_id'],native_submit=False))
 finally:lock.__exit__(None,None,None)

if __name__=='__main__':
 try:main()
 except BaseException as e:
  save(ROOT/'handoff-error-public.json',dict(at=now(),error_class=type(e).__name__,frames=[{'file':pathlib.Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]))
  save(ROOT/'handoff-completion.json',dict(at=now(),status='failed',phase='held-for-review',native_submit=False));raise SystemExit(2)
