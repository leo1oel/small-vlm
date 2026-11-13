"""One-shot submission for the prescribed completed new-arm SMA-68 evaluations."""
import datetime,json,re,subprocess,sys
from pathlib import Path
from contract_eval import sha,validate_identity

def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2);f.write('\n');f.flush()
def validate(p):
 p=Path(p);s=p.parent.parent;c=json.loads(p.read_text());validate_identity(c,s)
 assert Path(c['control'])==s/'jobs'/p.stem and not Path(c['control']).exists() and Path(c['eval_dir']).is_dir()
 manifest=s/'manifests'/(p.stem+'.yaml');m=json.loads(manifest.read_text());roles=m['jobDefVersion']['resource']['arnoldConfig']['roles']
 assert len(roles)==1 and (roles[0]['num'],roles[0]['gpu'],roles[0]['cpu'],roles[0]['memory'],roles[0]['gpuv'])==(1,1,8,128000,'H100-SXM-80GB')
 assert m['jobRunParams']['entrypointFullScript']=='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s '+str(c['timeout_seconds'])+'s /usr/bin/python3 '+str(s/'worker.py')+' '+str(p)+'\n'
 from hdfs_inputs import mapping
 mapping(mount='cpu')
 return c,manifest

def submit(p):
 c,m=validate(p);control=Path(c['control']);control.mkdir(parents=True,exist_ok=False)
 write(control/'submit-invoked.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),config_sha256=sha(p),manifest_sha256=sha(m)))
 try:q=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(m)],capture_output=True,text=True,timeout=180)
 except BaseException as e:
  write(control/'submission-unknown.json',dict(error_class=type(e).__name__));raise RuntimeError('reconcile; do not replay') from None
 raw=q.stdout+q.stderr;ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',raw))
 if len(ids)!=1:
  import hashlib
  write(control/'submission-unknown.json',dict(exit_code=q.returncode,candidate_ids=sorted(ids),output_sha256=hashlib.sha256(raw.encode()).hexdigest()));raise RuntimeError('reconcile; do not replay')
 r=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=ids.pop(),cli_exit_code=q.returncode,config_sha256=sha(p),manifest_sha256=sha(m),head=c['head'],arm=c['arm'],kind=c['kind'],gpus=1,cpus=8)
 write(control/'submission.json',r);print(json.dumps(r),flush=True);return r
if __name__=='__main__':submit(sys.argv[1])
