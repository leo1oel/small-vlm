"""One native eight-GPU allocation, serial approved batches, no native submission or retry."""
import datetime,hashlib,json,os,pathlib,re,signal,socket,subprocess,time,traceback
os.umask(0o077)
ROOT=pathlib.Path(__file__).resolve().parent
active=None
stopping=False
WORKER='small-vlm-dedicated-resident8-a01'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def create(p,x):
 with pathlib.Path(p).open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def status(state,**extra):
 p=ROOT/'resident-heartbeat.json';tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(dict(at=now(),state=state,worker=WORKER,**extra),indent=2)+'\n');tmp.replace(p)
def handle(*_):
 global stopping
 stopping=True
 if active and active.poll() is None:active.terminate()
def validate_queue(q):
 assert q['gpu_cap']==8 and q['automatic_retries']==0
 seen=set()
 for e in q['entries']:
  assert re.fullmatch('[a-z0-9-]+',e['id']) and e['id'] not in seen;seen.add(e['id'])
  assert e['gpus']==8 and e['approval_recorded'] is True
  for key in ('script','plan'):
   p=(ROOT/e[key]).resolve();assert p.is_relative_to(ROOT.resolve())
   assert sha(p)==e[key+'_sha256']
  plan=read(ROOT/e['plan']);assert plan['approved_heads']==e['approved_heads'] and plan['gpu_cap']==8
 return q['entries']
def execute():
 global active
 until=time.monotonic()+180
 while not (ROOT/'submission.json').exists() and time.monotonic()<until:time.sleep(1)
 sub=read(ROOT/'submission.json');assert sub['gpus']==8 and sub['native_jobs']==1
 assert sha(ROOT/'resident.py')==sub['resident_sha256']
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name','--format=csv,noheader'],text=True)
 pairs=[line.split(',',1) for line in raw.strip().splitlines()]
 assert len(pairs)==8 and len({p[0].strip() for p in pairs})==8 and all('H100' in p[1] for p in pairs)
 assert len(os.sched_getaffinity(0))>=64
 create(ROOT/'resident-start.json',dict(at=now(),worker=WORKER,job_id=sub['job_id'],host=socket.gethostname(),physical_host=os.environ.get('ARNOLD_HOST'),gpu_cap=8,device_uuids=[p[0].strip() for p in pairs]))
 (ROOT/'tasks').mkdir(exist_ok=True)
 deadline=time.monotonic()+14*24*3600
 while time.monotonic()<deadline:
  if stopping or (ROOT/'STOP').exists():raise RuntimeError('resident stopped')
  entries=validate_queue(read(ROOT/'queue.json'));pending=[]
  for e in entries:
   d=ROOT/'tasks'/e['id']
   if (d/'completion.json').exists():
    assert read(d/'completion.json')['status']=='passed','failed task requires review'
   elif d.exists():raise RuntimeError('ambiguous prior task claim; no retry')
   else:pending.append(e)
  if not pending:
   if (ROOT/'DRAIN').exists():return
   status('idle-awaiting-approved-work',completed=len(entries));time.sleep(30);continue
  e=pending[0];d=ROOT/'tasks'/e['id'];d.mkdir()
  create(d/'claim.json',dict(at=now(),entry=e,job_id=sub['job_id']))
  env=dict(os.environ,SMALL_VLM_RESIDENT_WORKER=WORKER)
  with (d/'controller.private.log').open('x') as log:
   active=subprocess.Popen(['/usr/bin/python3',str(ROOT/e['script'])],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
   try:
    while active.poll() is None:
     status('busy',task=e['id'],job_id=sub['job_id'])
     if stopping or (ROOT/'STOP').exists():raise RuntimeError('resident stopped')
     if time.monotonic()>=deadline:raise TimeoutError('resident lifetime')
     time.sleep(15)
   finally:
    if active.poll() is None:
     active.terminate()
     try:active.wait(90)
     except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait(15)
  rc=active.returncode;active=None
  create(d/'completion.json',dict(at=now(),exit_code=rc,status='passed' if rc==0 else 'failed',automatic_retries=0))
  assert rc==0,'approved batch failed; review public evidence'
 raise TimeoutError('resident lifetime')
if __name__=='__main__':
 signal.signal(signal.SIGTERM,handle);signal.signal(signal.SIGINT,handle)
 create(ROOT/'resident-invoked.json',dict(at=now(),pid=os.getpid()))
 try:
  execute();create(ROOT/'resident-completion.json',dict(at=now(),status='passed',phase='drained'))
 except BaseException as e:
  handle();create(ROOT/'resident-error-public.json',dict(at=now(),error_class=type(e).__name__,frames=[{'file':pathlib.Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]))
  create(ROOT/'resident-completion.json',dict(at=now(),status='failed',phase='stopped-for-review',automatic_retries=0))
  raise SystemExit(2)
