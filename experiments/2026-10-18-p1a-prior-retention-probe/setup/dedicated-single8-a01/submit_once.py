"""Single authorized native allocation; consumed once, including ambiguous outcomes."""
import datetime, hashlib, json, pathlib, re, subprocess
BASE=pathlib.Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
D=BASE/'small-vlm-seed/setup/dedicated-resident8-a01'
OLD=BASE/'small-vlm-seed/setup/resident-pr72-pr73-one8-a01'
POOL=BASE/'context-for-vla/logs/resident-pool-20261018'
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def create(p,x):
 with p.open('x') as f: json.dump(x,f,indent=2);f.write('\n')
assert not (D/'submit-invoked.json').exists() and not (D/'submission.json').exists()
plan=read(D/'plan.json')
assert sha(D/'plan.json')=='d403a50af90b100a8ad0528aa8b4a18546b7a2b27361558b0911489a116bdc49'
assert sha(D/'launch.yaml')=='7e44bd862d14614d45f9ad42129f3b3b12a5389800081b3159d3a39e09d4b1f6'
for rel,h in plan['pins'].items(): assert sha(D/rel)==h
assert read(D/'deployment.json')['status']=='passed'
for pr,head in plan['approved_heads'].items():
 clone=BASE/f'small-vlm-launch-pr{pr}-approved-a01'
 assert subprocess.check_output(['git','-C',str(clone),'rev-parse','HEAD'],text=True).strip()==head
 assert subprocess.run(['git','-C',str(clone),'diff','--quiet']).returncode==0
assert read(D/'loan-withdrawal.json')['batch_never_invoked']
assert (OLD/'STOP').exists() and not (OLD/'batch-invoked.json').exists()
assert read(POOL/'tasks/small-vlm-one8-20261019-a01--00.json')['state']=='withdrawn'
active=[]
for offset in range(0,2000,100):
 r=subprocess.run(['/usr/local/bin/mlx','job','list','-l','100','-o',str(offset),'--status','RUNNING|STARTED|WAITING|PENDING|QUEUED|LAUNCHING|CREATED|REVIEWING'],capture_output=True,text=True,timeout=45)
 assert r.returncode==0 and 'job_id' in r.stdout,'active list unavailable'
 rows=[line for line in r.stdout.splitlines() if re.match(r'^[0-9a-f]{16}\s',line)]
 for row in rows:
  assert not re.search(r'small[_-]vlm',row,re.I),'existing small-vlm native allocation'
  active.append(row.split()[0])
 if len(rows)<100:break
else:raise RuntimeError('active pagination incomplete')
create(D/'pre-submit.json',dict(at=now(),status='passed',active_other_jobs=len(active),active_small_vlm_jobs=0,approved_heads=plan['approved_heads'],loan_withdrawn=True))
create(D/'submit-invoked.json',dict(at=now(),command=['mlx','job','submitv2','--path',str(D/'launch.yaml')],manifest_sha256=sha(D/'launch.yaml')))
try:
 r=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(D/'launch.yaml')],capture_output=True,text=True,timeout=120)
 ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',r.stdout+'\n'+r.stderr))
 if r.returncode!=0 or len(ids)!=1:
  create(D/'submit-outcome-unknown.json',dict(at=now(),exit_code=r.returncode,id_count=len(ids),stdout_sha256=hashlib.sha256(r.stdout.encode()).hexdigest(),stderr_sha256=hashlib.sha256(r.stderr.encode()).hexdigest(),retry_allowed=False))
  raise RuntimeError('submission not confirmed; no retry')
 job_id=ids.pop()
 receipt=dict(at=now(),name='small_vlm_resident8_20261019_a01',job_id=job_id,gpus=8,native_jobs=1,resident_sha256=sha(D/'resident.py'),manifest_sha256=sha(D/'launch.yaml'),plan_sha256=sha(D/'plan.json'),approved_heads=plan['approved_heads'],exit_code=0)
 create(D/'submission.json',receipt)
 print(json.dumps(receipt))
except subprocess.TimeoutExpired:
 create(D/'submit-outcome-unknown.json',dict(at=now(),error_class='TimeoutExpired',retry_allowed=False))
 raise SystemExit('submission timed out; no retry')
