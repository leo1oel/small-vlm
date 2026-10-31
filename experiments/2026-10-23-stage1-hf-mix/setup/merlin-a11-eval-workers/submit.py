"""Submit one previously unconsumed recovery allocation, under an eight-GPU ledger."""
import datetime,fcntl,hashlib,json,os,re,subprocess,sys
from pathlib import Path
from shard_ops import read,write,sha
from unit_ops import validate

def atomic(p,v):
 p=Path(p);q=p.with_name(p.name+'.tmp-'+str(os.getpid()));write(q,v);os.replace(q,p)
def submit(config):
 config=Path(config);setup=config.parent.parent;c=read(config)
 assert subprocess.check_output(['git','-C',c['repo'],'rev-parse','HEAD'],text=True).strip()==c['head']
 assert not subprocess.check_output(['git','-C',c['repo'],'status','--porcelain'],text=True).strip()
 validate(c,setup)
 manifest=setup/'manifests'/(config.stem+'.yaml');m=read(manifest);roles=m['jobDefVersion']['resource']['arnoldConfig']['roles']
 assert len(roles)==1 and roles[0]['num']==roles[0]['gpu']==1 and roles[0]['cpu']==8 and roles[0]['memory']==128000 and roles[0]['gpuv']=='H100-SXM-80GB'
 expected='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 9000s /usr/bin/python3 '+str(setup/'worker.py')+' '+str(config)+'\n'
 assert m['jobRunParams']['entrypointFullScript']==expected
 assert not (setup/'STOP').exists() and not (setup.parents[1]/'STOP').exists()
 ledger=Path(c['budget_ledger']);ledger.parent.mkdir(parents=True,exist_ok=True)
 with ledger.with_suffix('.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
  state=read(ledger) if ledger.exists() else {'gpu_cap':8,'reservations':{}}
  assert state['gpu_cap']==8 and sum(x.get('state') not in ['native-terminal','worker-terminal'] for x in state['reservations'].values())<8,'all eight GPU slots reserved'
  control=Path(c['control']);assert str(control) not in state['reservations'];control.mkdir(parents=True,exist_ok=False)
  invoked=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),config_sha256=sha(config),manifest_sha256=sha(manifest),original_job=c['original_job'],state='outcome-unknown',gpus=1)
  write(control/'submit-invoked.json',invoked);state['reservations'][str(control)]=invoked;atomic(ledger,state)
  try:r=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)],capture_output=True,text=True,timeout=180)
  except BaseException as e:
   write(control/'submission-unknown.json',{'error_class':type(e).__name__,'action':'Reconcile; do not replay.'});raise RuntimeError('unknown submission outcome') from None
  raw=r.stdout+r.stderr;ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',raw))
  if len(ids)!=1:
   write(control/'submission-unknown.json',{'cli_exit_code':r.returncode,'candidate_ids':sorted(ids),'output_sha256':hashlib.sha256(raw.encode()).hexdigest()});raise RuntimeError('unknown submission outcome')
  result=dict(invoked,job_id=ids.pop(),cli_exit_code=r.returncode,head=c['head'],pr=c['pr'],arm=c['arm'],kind='eval-unit',step=c['step'],part=c['part'],components=c['components'],state='submitted' if r.returncode==0 else 'outcome-unknown')
  write(control/'submission.json',result);state['reservations'][str(control)]=result;atomic(ledger,state)
  print(json.dumps(result),flush=True)
  assert r.returncode==0,'nonzero submission; reconcile exact job before further submissions'
  return result
if __name__=='__main__':submit(sys.argv[1])
