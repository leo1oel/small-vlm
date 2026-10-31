"""CPU delivery: verified local checkpoint cache, approved Azure uploader, public receipts."""
import datetime,json,os,sys,socket,time,resource,contextlib,traceback
from pathlib import Path
resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.umask(0o077);sys.dont_write_bytecode=True
from shard_ops import sha,read,write
from return_ops import validate
from checkpoint_cache import stage,verify,fullstamp

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,value):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
 with t.open('w') as f:json.dump(value,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def main(config):
 config=Path(config);setup=config.parent.parent;c=read(config);work=Path(c['control'])/'worker';start=time.monotonic();validate(c,setup)
 sys.path.insert(0,str(Path(c['repo'])/'devtools'))
 import checkpoint_return as cr,op_secrets
 from worker_preflight import DirLock
 os.environ.pop('AZURE_SAS_TOKEN',None)
 assert op_secrets.load_secrets(['AZURE_SAS_TOKEN'])==['AZURE_SAS_TOKEN'],'fresh Azure credential unavailable'
 container=cr.container_from_env();records={};count=0;total=0
 def progress(phase,**extra):
  atomic(work/'return-progress.json',dict(at=now(),phase=phase,verified_checkpoints=count,verified_bytes=total,elapsed_seconds=time.monotonic()-start,**extra))
 for run in c['runs']:
  record=dict(runner='seed',experiment=c['experiment'],run=run['run'],container=cr.CONTAINER,prefix=cr.blob_prefix('seed',c['experiment'],run['run']),source=run['source'],checkpoints={})
  record_path=work/'results'/run['run']/'checkpoints.json'
  for ck in run['checkpoints']:
   identity=setup/ck['identity'];local=Path('/tmp/small-vlm-return-checkpoints-v1')/ck['identity_sha256'];progress('local-stage',arm=run['arm'],step=ck['step'])
   with (work/'checkpoint-staging.log').open('a') as public, contextlib.redirect_stdout(public), DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):cache=stage(local,identity,workers=8)
   for f in cache['files']:
    if f['relative'] in ck['known_sha256']:assert f['sha256']==ck['known_sha256'][f['relative']]
   write(work/('cache-'+run['arm']+'-'+str(ck['step'])+'.json'),cache)
   rows={}
   for f in cache['files']:
    n=f['relative'];assert not cr.is_state(n);progress('azure-upload-readback',arm=run['arm'],step=ck['step'],file=n)
    info=cr.upload_file(container,local/n,record['prefix']+'/checkpoint-'+str(ck['step'])+'/'+n)
    assert info['bytes']==f['bytes'] and info['sha256']==f['sha256']
    assert fullstamp(local/n)==f['local_stat']
    rows[n]=info
    # A durable per-file public receipt preserves verified progress across a failed job.
    atomic(work/'uploaded-files'/run['run']/('checkpoint-'+str(ck['step']))/(n+'.json'),info)
   verify(local,identity)
   record['checkpoints']['checkpoint-'+str(ck['step'])]={'optimizer':False,'files':rows}
   atomic(record_path,record);count+=1;total+=sum(f['bytes'] for f in rows.values());progress('checkpoint-verified',arm=run['arm'],step=ck['step'])
  records[run['run']]={'path':str(record_path),'bytes':record_path.stat().st_size,'sha256':sha(record_path)}
 validate(c,setup)
 write(work/'return-gate.json',dict(at=now(),status='passed',head=c['head'],optimizer=False,checkpoints=count,bytes=total,records=records,readback='approved checkpoint_return.upload_file: full SHA256 and bytes, or existing full-readback verified metadata',scientific_acceptance=False))
 progress('completed')
if __name__=='__main__':
 try:main(sys.argv[1])
 except BaseException as e:
  c=read(sys.argv[1]);write(Path(c['control'])/'worker/return-error-public.json',{'error_class':type(e).__name__,'http_status':getattr(e,'status_code',None),'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]});raise SystemExit(2)
