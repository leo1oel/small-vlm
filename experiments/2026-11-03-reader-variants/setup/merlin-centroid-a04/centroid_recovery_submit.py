"""One-shot submission, never replay a consumed config even to validate it."""
import datetime,json,re,subprocess,sys
from pathlib import Path
from closeout_ops import read,sha,create,caption_dependency
from centroid_recovery_ops import validate
def submit(config):
 config=Path(config);setup=config.parent.parent;c=read(config);validate(c,setup,fresh=True)
 mpath=setup/'manifests'/(config.stem+'.yaml');m=read(mpath);roles=m['jobDefVersion']['resource']['arnoldConfig']['roles'];assert len(roles)==1
 r=roles[0];assert (r['num'],r['gpu'],r['cpu'],r['memory'])==(1,c['gpus'],c['cpus'],c['memory_mib'])
 assert not c['gpus'] or r['gpuv']=='H100-SXM-80GB'
 command='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s '+str(c['timeout_seconds']+100)+'s /usr/bin/python3 '+str(setup/'centroid_recovery_worker.py')+' '+str(config)+'\n'
 assert m['jobRunParams']['entrypointFullScript']==command
 bindings=caption_dependency(c) if c['kind']=='judge' else None
 control=Path(c['control']);control.mkdir(parents=True,exist_ok=False)
 create(control/'submit-invoked.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),config_sha256=sha(config),manifest_sha256=sha(mpath)))
 try:res=subprocess.run(['/usr/local/bin/mlx','job','submitv2','--path',str(mpath)],capture_output=True,text=True,timeout=180)
 except BaseException as e:
  create(control/'submission-unknown.json',dict(error_class=type(e).__name__,action='Reconcile native state. Never retry blindly.'));raise RuntimeError('submission outcome unknown') from None
 ids=set(re.findall(r'/development/instance/jobs/([0-9a-f]{16})',res.stdout+res.stderr))
 if len(ids)!=1:
  create(control/'submission-unknown.json',dict(cli_exit_code=res.returncode,candidate_ids=sorted(ids)));raise RuntimeError('submission outcome unknown')
 receipt=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),job_id=ids.pop(),cli_exit_code=res.returncode,config_sha256=sha(config),manifest_sha256=sha(mpath),head=c['head'],kind=c['kind'],arm=c['arm'],step=c['step'],gpus=c['gpus'],cpus=c['cpus'],caption_bindings=bindings)
 create(control/'submission.json',receipt);print(json.dumps(receipt),flush=True)
if __name__=='__main__':submit(sys.argv[1])
