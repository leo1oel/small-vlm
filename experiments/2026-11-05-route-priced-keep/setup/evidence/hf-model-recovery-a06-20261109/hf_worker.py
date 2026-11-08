"""Finite CPU delivery of immutable small-vlm artifacts to dedicated private HF repos."""
import concurrent.futures, datetime, fcntl, hashlib, importlib.util, io, json, logging, os
from pathlib import Path
from contextlib import nullcontext
import resource, shutil, socket, stat, subprocess, sys, tarfile, time, traceback, threading

PREFIX = 'delivery-20261108-a01'
NAS_SOURCE_STREAMS = 4
TARGETS = {'model':'funnyhappy2/small-vlm-checkpoints','dataset':'funnyhappy2/small-vlm-results'}
RESERVE = 70_000_000_000
SAFETY = 20_000_000_000

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(b): return hashlib.sha256(b).hexdigest()
def file_sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def identity(p):
 s=Path(p).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode]
def write(p,v):
 p=Path(p);tmp=p.with_name(p.name+'.tmp')
 with tmp.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
 os.replace(tmp,p)
def quota_gate(q,remaining,initial_used=0,uploaded=0):
 used=max(q['conservative_used_private_bytes'],initial_used+uploaded)
 assert q['private_limit_bytes']-used >= remaining+RESERVE+SAFETY,'capacity reserve not met'
 return {'limit':q['private_limit_bytes'],'used_conservative':used,'remaining_payload_bytes':remaining,'reserved_other_project':RESERVE,'safety_bytes':SAFETY}
def safe_target(repo,kind):
 assert kind in TARGETS and repo==TARGETS[kind]
 return repo
def clean_relative(s):
 p=Path(s);assert not p.is_absolute() and '..' not in p.parts and str(p) not in ['','.']
 assert '.private.' not in s and not p.name.endswith('.private.log')
 return s
def local_disk(p,required):
 result=subprocess.run(['findmnt','-n','-o','FSTYPE','--target',str(p)],capture_output=True,text=True,check=True)
 fs=result.stdout.strip();assert fs in ('overlay','ext4','xfs','btrfs'),'not a verified local disk'
 usage=shutil.disk_usage(p);assert usage.free>=required
 return dict(path=str(p),filesystem=fs,total_bytes=usage.total,free_bytes=usage.free,required_free_bytes=required)
def assert_source_identity(expected,actual):
 # st_dev is the device id in this kernel/mount namespace, not a global NAS id.
 # Keep inode, size, mtime, ctime and mode pinned across hosts. The complete
 # six-field identity is captured and checked before/after copying on this worker.
 assert expected[1:]==actual[1:],'source metadata changed beyond mount-local device id'

def source_preflight(plan,control):
 rows=[]
 for batch in plan['batches']:
  for x in batch['files']:
   if x.get('source_stat') is None:continue
   actual=identity(x['source']);expected=x['source_stat']
   rows.append(dict(source=x['source'],expected_submission_host=expected,actual_worker=actual,differences=[i for i in range(6) if expected[i]!=actual[i]]))
 write(control/'source-identity-preflight.json',dict(at=now(),worker=socket.gethostname(),fields=['device','inode','bytes','mtime_ns','ctime_ns','mode'],rows=rows))
 assert len(rows)==sum(x.get('source_stat') is not None for batch in plan['batches'] for x in batch['files'])
 for row in rows:assert_source_identity(row['expected_submission_host'],row['actual_worker'])
 return dict(files=len(rows),device_differences=sum(0 in row['differences'] for row in rows),other_differences=0)

def stage_batch(root,batch,emit,reuse_only=False):
 from ranged_copy import copy_files
 key=digest(json.dumps(batch,sort_keys=True).encode());dest=root/key;mark=dest/'complete.json'
 if mark.exists():
  saved=json.loads(mark.read_text());assert saved['identity']==key
  assert len(saved['files'])==len(batch)
  for old,new in zip(sorted(saved['files'],key=lambda x:x['relative']),sorted(batch,key=lambda x:x['relative'])):
   assert all(old[k]==new[k] for k in ['relative','source','bytes','sha256'])
   assert identity(dest/old['relative'])==old['stat']
   assert identity(old['source'])==old['source_stat']
  emit('cache-reused',files=len(batch),bytes=sum(x['bytes'] for x in batch));return dest
 assert not reuse_only,'upload requires the already verified local cache; never recopy NAS payload'
 assert not dest.exists(),'incomplete cache preserved; reconcile before any recovery'
 dest.mkdir();before={x['relative']:identity(x['source']) for x in batch}
 for x in batch:
  if x.get('source_stat') is not None:assert_source_identity(x['source_stat'],before[x['relative']])
 local_disk(dest,sum(x['bytes'] for x in batch)+100_000_000_000)
 files=copy_files(dest,batch,workers=NAS_SOURCE_STREAMS,hash_workers=2,progress=lambda x:emit('copy',**x,free_bytes=shutil.disk_usage(dest).free))
 for x in files:
  assert identity(x['source'])==before[x['relative']]
  x['source_stat']=before[x['relative']]
 write(mark,dict(identity=key,files=files,at=now()));return dest

def prestage_missing_batches(plan,cache,control,emit):
 """One bounded NAS phase followed by local-only uploads; accepted batches excluded."""
 payload=sum(x['bytes'] for b in plan['batches'] for x in b['files'])
 disk=local_disk(cache,payload+100_000_000_000)
 emit('nas-staging-start',batches=len(plan['batches']),bytes=payload,**disk)
 entries=[]
 for batch in plan['batches']:
  dest=stage_batch(cache,batch['files'],emit)
  entries.append(dict(batch=batch['id'],path=str(dest),files=len(batch['files']),bytes=sum(x['bytes'] for x in batch['files']),complete_sha256=file_sha(dest/'complete.json')))
 assert sum(x['bytes'] for x in entries)==payload
 receipt=dict(status='passed',at=now(),worker=socket.gethostname(),plan_sha256=digest(json.dumps(plan,sort_keys=True).encode()),batches=entries,files=sum(x['files'] for x in entries),bytes=payload,full_sha256_verified=True,strict_identity_reuse=True,nas_source_payload_reads_finished=True,subsequent_source_access='stat only',free_bytes=shutil.disk_usage(cache).free,nas_streams=NAS_SOURCE_STREAMS)
 write(control/'nas-staging-complete.json',receipt)
 emit('nas-staging-complete',batches=len(entries),bytes=payload,files=receipt['files'],free_bytes=receipt['free_bytes'],source_payload_reads_finished=True)
 return {x['batch']:Path(x['path']) for x in entries}

def restore_archive(p,manifest):
 expected={x['path']:x for x in manifest['files']};seen=set()
 with tarfile.open(p,'r:gz') as a:
  for m in a:
   assert m.isfile() and not m.issym() and not m.islnk();clean_relative(m.name)
   assert m.name in expected and m.name not in seen;seen.add(m.name);x=expected[m.name]
   h=hashlib.sha256();n=0
   with a.extractfile(m) as f:
    for b in iter(lambda:f.read(8<<20),b''):n+=len(b);h.update(b)
   assert n==x['bytes'] and h.hexdigest()==x['sha256']
 assert seen==set(expected);return {'members':len(seen),'bytes':sum(x['bytes'] for x in expected.values()),'restore_sha256_verified':True}

def verify_remote(client,token,repo,kind,revision,entry,control=None,emit=lambda *a,**k:None):
 from huggingface_hub import hf_hub_url
 from remote_readback import readback
 saved=None
 if control is not None:
  directory=Path(control)/'readbacks';directory.mkdir(exist_ok=True)
  saved=directory/(digest((repo+'\n'+kind+'\n'+revision+'\n'+entry['path']).encode())+'.json')
  if saved.exists():
   old=json.loads(saved.read_text())
   assert all(old[k]==entry[k] for k in ['path','bytes','sha256']) and old['revision']==revision and old['full_remote_readback'] is True
   return old
 url=hf_hub_url(repo,entry['path'],revision=revision,repo_type=kind)
 result=readback(client,token,url,entry,revision,emit)
 if saved is not None:write(saved,result)
 return result

def verify_committed_batch(api,client,token,batch,control,emit):
 repo=TARGETS[batch['kind']];revision=batch['committed_revision']
 info=api.repo_info(repo,repo_type=batch['kind'],revision=revision)
 assert info.private and info.sha==revision
 entries=[dict(path=PREFIX+'/'+x['relative'],bytes=x['bytes'],sha256=x['sha256']) for x in batch['files']]
 emit('reconcile-committed-readback',batch=batch['id'],revision=revision,files=len(entries),nas_bytes_copied=0)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  verified=list(pool.map(lambda e:verify_remote(client,token,repo,batch['kind'],revision,e,control,emit),entries))
 assert api.repo_info(repo,repo_type=batch['kind'],revision=revision).private
 return dict(repo=repo,kind=batch['kind'],revision=revision,private=True,files=verified)

def deliver_batch(api,client,token,repo,kind,entries,control,emit,upload_context=None):
 from huggingface_hub import CommitOperationAdd
 safe_target(repo,kind);info=api.repo_info(repo,repo_type=kind);assert info.private
 paths=[x['path'] for x in entries]
 assert len(paths)==len(set(paths))
 assert all(clean_relative(p).startswith(PREFIX+'/') for p in paths)
 existing={x.path:x for x in api.get_paths_info(repo,paths,repo_type=kind,revision=info.sha)}
 operations=[];previous=[]
 for e in entries:
  p=Path(e['local']);assert p.stat().st_size==e['bytes'] and file_sha(p)==e['sha256']
  if e['path'] in existing:
   assert existing[e['path']].size==e['bytes']
   previous.append(verify_remote(client,token,repo,kind,info.sha,e,control,emit))
  else:operations.append(CommitOperationAdd(path_in_repo=e['path'],path_or_fileobj=p))
 before={e['local']:identity(e['local']) for e in entries}
 attempt=control/('commit-'+digest('\n'.join(paths).encode())[:20]+'.json')
 assert not attempt.exists(),'existing upload attempt must be reconciled'
 write(attempt,dict(at=now(),repo=repo,kind=kind,parent=info.sha,paths=paths,phase='upload-started'))
 if operations:
  stop=threading.Event();started=time.monotonic()
  with (upload_context(operations) if upload_context else nullcontext(None)) as transport:
   def upload_progress():
    if transport is not None:transport.progress()
    else:emit('uploading',repo=repo,files=len(operations),planned_bytes=sum(e['bytes'] for e in entries),transmitted_bytes=None,mib_s=None,elapsed_s=round(time.monotonic()-started,1))
   def ticker():
    while not stop.wait(30):upload_progress()
   upload_progress();monitor=threading.Thread(target=ticker,daemon=True);monitor.start()
   try:result=api.create_commit(repo,repo_type=kind,operations=operations,commit_message='Deliver immutable small-vlm artifacts',num_threads=2,parent_commit=info.sha)
   finally:stop.set();monitor.join()
   revision=result.oid
 else:revision=info.sha
 assert all(identity(p)==v for p,v in before.items())
 current=api.repo_info(repo,repo_type=kind,revision=revision);assert current.private and current.sha==revision
 emit('remote-verifying',repo=repo,revision=revision,files=len(entries),bytes=sum(e['bytes'] for e in entries))
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  verified=list(pool.map(lambda e:verify_remote(client,token,repo,kind,revision,e,control,emit),entries))
 write(attempt.with_name(attempt.stem+'-verified.json'),dict(status='passed',repo=repo,kind=kind,revision=revision,private=True,files=verified,at=now()))
 return dict(repo=repo,kind=kind,revision=revision,private=True,files=verified)

def main():
 os.umask(0o077);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 root=Path(__file__).resolve().parent;cfgfile=Path(sys.argv[1]);assert file_sha(cfgfile)==sys.argv[2]
 cfg=json.loads(cfgfile.read_text());control=Path(cfg['control'])
 for name,sha in cfg['sources'].items():assert file_sha(root/name)==sha,(name,'deployment mismatch')
 control.mkdir(parents=True,exist_ok=True)
 from model_recovery import validate,prior_is_terminal,verify_live_tree
 accepted,plan=validate(root,cfg);prior_is_terminal(root,cfg)
 event_lock=threading.Lock()
 def emit(phase,**kwargs):
  v=dict(at=now(),phase=phase,**kwargs)
  with event_lock:
   with (control/'phases.jsonl').open('a') as f:f.write(json.dumps(v,allow_nan=False)+'\n')
 if '--bootstrapped' not in sys.argv:
  with (control/'start.json').open('x') as f:json.dump(dict(at=now(),host=socket.gethostname(),gpus=0,kind='hf-delivery',config_sha256=sys.argv[2]),f)
  local=Path('/tmp/small-vlm-hf-delivery-a06');local.mkdir(exist_ok=True)
  write(control/'worker-disk.json',local_disk(local,cfg['payload_bytes']+100_000_000_000))
  lock=(local/'runtime.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
  venv=local/'runtime';marker=local/'runtime-complete.json'
  if marker.exists():assert json.loads(marker.read_text())['requirements_sha256']==file_sha(root/'requirements.txt')
  else:
   assert not venv.exists(),'incomplete runtime preserved'
   uvsrc=root/'uv';assert file_sha(uvsrc)==cfg['uv_sha256'];uv=local/'uv';shutil.copyfile(uvsrc,uv);uv.chmod(0o700);assert file_sha(uv)==cfg['uv_sha256']
   emit('runtime-start')
   env=dict(os.environ,UV_CACHE_DIR=str(local/'uv-cache'),UV_LINK_MODE='copy')
   for args in [[str(uv),'venv','--python','/usr/bin/python3',str(venv)],[str(uv),'pip','install','--python',str(venv/'bin/python'),'--no-deps','-r',str(root/'requirements.txt')]]:
    q=subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env,timeout=600);assert q.returncode==0,('runtime-command',q.returncode)
   write(marker,dict(requirements_sha256=file_sha(root/'requirements.txt')))
  lock.close();emit('runtime-passed')
  env=dict(os.environ,HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_PROGRESS_BARS='1',HF_HUB_VERBOSITY='error',HF_HOME=str(local/'hf-home'),PYTHONDONTWRITEBYTECODE='1',TQDM_DISABLE='1')
  env.pop('HF_TOKEN',None);env.pop('HUGGING_FACE_HUB_TOKEN',None)
  os.execve(str(venv/'bin/python'),[str(venv/'bin/python'),str(root/'hf_worker.py'),str(cfgfile),sys.argv[2],'--bootstrapped'],env)
 import huggingface_hub, httpx
 from huggingface_hub.utils._runtime import is_xet_available
 assert huggingface_hub.__version__=='1.30.0' and not is_xet_available()
 logging.disable(logging.CRITICAL)
 plan=json.loads((root/'PLAN.json').read_text());preflight=source_preflight(plan,control);emit('source-identity-preflight-passed',**preflight)
 from hf_auth import api_for_owner,quota
 assert Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/thinkmorph/secrets.env').stat().st_mode & 0o777 == 0o600
 api,token=api_for_owner();q0=quota(token);initial=q0['conservative_used_private_bytes'];uploaded_new=0
 remaining_new=sum(x['bytes'] for b in plan['batches'] for x in b['files'])
 assert remaining_new==cfg['new_payload_bytes'];write(control/'quota-start.json',quota_gate(q0,remaining_new))
 write(control/'reconciliation-live.json',verify_live_tree(api,accepted,plan))
 results=accepted['results'].copy();verified_total=accepted['uploaded_and_full_readback_bytes']
 assert len(results)==49 and verified_total==169616895212
 write(control/'progress.json',dict(at=now(),batches_completed=49,batches_total=65,uploaded_and_full_readback_bytes=verified_total,remaining_bytes=remaining_new,uploaded_this_attempt_bytes=0,results=results))
 from bounded_lfs import BoundedLFS
 local=Path('/tmp/small-vlm-hf-delivery-a06');cache=local/'cache';cache.mkdir(exist_ok=True)
 lock=(local/'delivery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 with (control/'upload-owner.json').open('x') as f:json.dump(dict(at=now(),host=socket.gethostname(),config_sha256=sys.argv[2]),f)
 target_receipts=[]
 for kind,repo in TARGETS.items():
  info=api.repo_info(repo,repo_type=kind);assert info.private
  target_receipts.append(dict(repo=repo,kind=kind,private=True,revision=info.sha))
 write(control/'targets-private.json',target_receipts)
 staged=prestage_missing_batches(plan,cache,control,emit)
 client=httpx.Client(follow_redirects=True,timeout=httpx.Timeout(600,connect=30),limits=httpx.Limits(max_connections=2,max_keepalive_connections=2))
 for batch in plan['batches']:
  quota_gate(quota(token),remaining_new,initial,uploaded_new)
  emit('batch-start',batch=batch['id'],new_payload_bytes_remaining=remaining_new,free_bytes=shutil.disk_usage(local).free)
  files=batch['files'];n=sum(x['bytes'] for x in files)
  dest=stage_batch(cache,files,emit,reuse_only=True)
  assert dest==staged[batch['id']]
  entries=[dict(path=PREFIX+'/'+x['relative'],local=str(dest/x['relative']),bytes=x['bytes'],sha256=x['sha256']) for x in files]
  def upload_context(operations):
   return BoundedLFS(dest,files,entries,emit,expected_paths=[operation.path_in_repo for operation in operations])
  out=deliver_batch(api,client,token,TARGETS[batch['kind']],batch['kind'],entries,control,emit,upload_context=upload_context)
  uploaded_new+=n;remaining_new-=n
  results.append(dict(batch=batch['id'],**out));verified_total+=n
  write(control/'progress.json',dict(at=now(),batches_completed=len(results),batches_total=65,uploaded_and_full_readback_bytes=verified_total,remaining_bytes=231014461779-verified_total,uploaded_this_attempt_bytes=uploaded_new,results=results))
  emit('batch-verified',batch=batch['id'],bytes=n,revision=out['revision'])
 client.close();assert remaining_new==0 and len(results)==65 and verified_total==231014461779
 write(control/'completion.json',dict(status='passed',at=now(),gpus=0,scope=plan['scope'],results=results,full_byte_sha_readback=True,private=True,uploaded_bytes=verified_total,uploaded_this_attempt_bytes=uploaded_new,previous_accepted_models_sha256=file_sha(root/'previous-accepted-models.json'),previous_dataset_delivery_manifest_sha256=file_sha(root/'previous-dataset-delivery.json'),resume_state_fully_delivered=False,originals_preserved=True))

if __name__=='__main__':
 try:main()
 except BaseException as e:
  from model_recovery import public_error
  result=public_error(e);result['at']=now()
  try:
   cfg=json.loads(Path(sys.argv[1]).read_text());write(Path(cfg['control'])/'completion.json',result)
  except BaseException:pass
  print(json.dumps(result));sys.exit(2)
