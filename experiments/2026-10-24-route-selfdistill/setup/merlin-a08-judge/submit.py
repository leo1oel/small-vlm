"""Submit one gated three-pass CPU judge, never retry an uncertain invocation."""
import datetime,hashlib,json,os,re,subprocess,sys
from pathlib import Path
from shard_ops import read,write,sha
from judge_ops import validate
def submit(config):
 config=Path(config);setup=config.parent.parent;c=read(config)
 assert subprocess.check_output(['git','-C',c['repo'],'rev-parse','HEAD'],text=True).strip()==c['head']
 assert not subprocess.check_output(['git','-C',c['repo'],'status','--porcelain'],text=True).strip()
 validate(c,setup)
 manifest=setup/'manifests'/(config.stem+'.yaml');m=read(manifest);roles=m['jobDefVersion']['resource']['arnoldConfig']['roles']
 assert len(roles)==1 and roles[0]['num']==1 and roles[0]['gpu']==0 and roles[0]['cpu']==2 and roles[0]['memory']==16000
 assert m['jobRunParams']['entrypointFullScript']=='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 18000s /usr/bin/python3 '+str(setup/'worker.py')+' '+str(config)+'\n'
 assert not any(p.exists() for p in [setup/'STOP',setup.parents[1]/'STOP'])
 control=Path(c['control']);control.mkdir(parents=True,exist_ok=False)
 invoked=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),config_sha256=sha(config),manifest_sha256=sha(manifest),state='outcome-unknown',gpus=0)
 write(control/'submit-invoked.json',invoked)
 try:r=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(manifest)],capture_output=True,text=True,timeout=180)
 except BaseException as e:
  write(control/'submission-unknown.json',{'error_class':type(e).__name__,'action':'Reconcile; do not replay.'});raise RuntimeError('unknown submission outcome') from None
 raw=r.stdout+r.stderr;ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',raw))
 if len(ids)!=1:
  write(control/'submission-unknown.json',dict(cli_exit_code=r.returncode,candidate_ids=sorted(ids),output_sha256=hashlib.sha256(raw.encode()).hexdigest()));raise RuntimeError('unknown submission outcome')
 result=dict(invoked,job_id=ids.pop(),cli_exit_code=r.returncode,head=c['head'],pr=c['pr'],arm=c['arm'],kind='judge',passes=3,state='submitted' if r.returncode==0 else 'outcome-unknown')
 write(control/'submission.json',result);print(json.dumps(result),flush=True)
 assert r.returncode==0,'unknown submission outcome'
 return result
if __name__=='__main__':submit(sys.argv[1])
