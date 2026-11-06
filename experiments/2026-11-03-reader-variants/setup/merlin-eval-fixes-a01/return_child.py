"""CPU checkpoint delivery with full local SHA and Azure SHA readback."""
import datetime,os,resource,sys,time,traceback
from pathlib import Path
from closeout_ops import read,sha,create,atomic,append
from fixed_ops import validate
resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.umask(0o077);sys.dont_write_bytecode=True
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def main(config):
 config=Path(config);c=read(config);setup=config.parent.parent;work=Path(c['control'])/'worker';validate(c,setup)
 sys.path.insert(0,str(Path(c['repo'])/'devtools'))
 import checkpoint_return as cr,op_secrets
 from worker_preflight import DirLock
 from checkpoint_stage import stage
 from ranged_copy import stamp
 os.environ.pop('AZURE_SAS_TOKEN',None)
 assert op_secrets.load_secrets(['AZURE_SAS_TOKEN'])==['AZURE_SAS_TOKEN']
 container=cr.container_from_env();run=c['arm']+'-s42';prefix=cr.blob_prefix('seed',c['experiment'],run)
 record=dict(runner='seed',experiment=c['experiment'],run=run,container=cr.CONTAINER,prefix=prefix,source=str(Path(read(setup/c['checkpoint_manifests'][0])['checkpoint']).parent),checkpoints={})
 total=0;started=time.monotonic()
 for name in c['checkpoint_manifests']:
  manifest=setup/name;m=read(manifest);local=Path('/tmp/small-vlm-checkpoints')/sha(manifest)
  atomic(work/'return-progress.json',dict(at=now(),phase='checkpoint-stage',step=m['step'],verified_bytes=total))
  with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):cache=stage(manifest,local,lambda d:append(work/'checkpoint-progress.jsonl',dict(at=now(),**d)))
  create(work/('cache-'+str(m['step'])+'.json'),cache);files={}
  for f in cache['files']:
   n=f['name'];assert not cr.is_state(n)
   atomic(work/'return-progress.json',dict(at=now(),phase='azure-upload-readback',step=m['step'],file=n,verified_bytes=total))
   info=cr.upload_file(container,local/n,prefix+'/checkpoint-'+str(m['step'])+'/'+n)
   assert info['bytes']==f['bytes'] and info['sha256']==f['sha256'] and stamp(local/n)==f['local_stat']
   files[n]=info;total+=info['bytes'];create(work/'uploaded-files'/('checkpoint-'+str(m['step']))/(n+'.json'),info)
  stage(manifest,local)
  record['checkpoints']['checkpoint-'+str(m['step'])]={'optimizer':False,'files':files}
  atomic(Path(c['output'])/'checkpoints.json',record)
 validate(c,setup)
 create(work/'return-gate.json',dict(at=now(),status='passed',head=c['head'],arm=c['arm'],checkpoints=5,optimizer=False,bytes=total,record=str(Path(c['output'])/'checkpoints.json'),record_sha256=sha(Path(c['output'])/'checkpoints.json'),elapsed_seconds=time.monotonic()-started,verification='approved upload_file: full SHA readback or metadata bound to an existing full verified readback'))
if __name__=='__main__':
 try:main(sys.argv[1])
 except BaseException as e:
  c=read(sys.argv[1]);create(Path(c['control'])/'worker/return-error-public.json',dict(error_class=type(e).__name__,http_status=getattr(e,'status_code',None),frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)]));raise SystemExit(2)
