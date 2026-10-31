"""Worker-local cache: verify full bytes once, retain and check immutable file stamps."""
import datetime,hashlib,json,os,pathlib,shutil,signal,socket,subprocess,sys,time
from ranged_copy import copy_files
os.umask(0o077)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def stamp(p):
 s=pathlib.Path(p).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode]
def create(p,x):
 with pathlib.Path(p).open('x') as f:json.dump(x,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
def destination(root,relative):
 p=root/relative
 assert not pathlib.Path(relative).is_absolute() and '..' not in pathlib.Path(relative).parts
 assert p.resolve().is_relative_to(root.resolve())
 return p

def verify_models(root,manifest):
 ready=read(root/'models-verified.json');index=root/'models-files.json'
 assert ready['status']=='passed' and ready['host']==socket.gethostname()
 assert ready['manifest_sha256']==sha(manifest) and ready['files_sha256']==sha(index)
 rows=read(index);expected={x['relative']:x for x in read(manifest)['files']}
 assert len(rows)==len(expected) and {x['relative'] for x in rows}==set(expected)
 for row in rows:
  p=destination(root,row['relative']);e=expected[row['relative']]
  assert p.is_file() and not p.is_symlink() and stamp(p)==row['stat'],'local cache modified'
  assert row['sha256']==e['sha256'] and row['bytes']==e['bytes']
 return ready

def stage_models(root,manifest):
 if (root/'models-verified.json').exists():return verify_models(root,manifest)
 assert not root.exists(),'partial model cache retained; manual review required'
 files=read(manifest)['files'];assert len({f['relative'] for f in files})==len(files)
 root.parent.mkdir(exist_ok=True,parents=True)
 mount=read_json_command(['findmnt','--json','--target',str(root.parent),'--output','TARGET,SOURCE,FSTYPE'])['filesystems'][0]
 assert mount['fstype'].lower() not in ['tmpfs','ramfs','nfs','nfs4','cifs','smb3','fuse','fuse.blobfuse'] and ':' not in mount['source']
 assert shutil.disk_usage(root.parent).free>sum(x['bytes'] for x in files)+(32<<30)
 root.mkdir();started=time.monotonic()
 def progress(event):
  print(json.dumps(dict(at=now(),phase='model-cache-copy',free_bytes=shutil.disk_usage(root).free,**event)),flush=True)
 saved=copy_files(root,files,workers=8,chunk_bytes=128<<20,hash_workers=2,progress=progress)
 saved.sort(key=lambda x:x['relative']);create(root/'models-files.json',saved)
 ready=dict(at=now(),status='passed',host=socket.gethostname(),manifest_sha256=sha(manifest),files_sha256=sha(root/'models-files.json'),file_count=len(saved),bytes=sum(x['bytes'] for x in saved),seconds=time.monotonic()-started,filesystem=mount)
 create(root/'models-verified.json',ready);return verify_models(root,manifest)
def read_json_command(cmd):return json.loads(subprocess.check_output(cmd,text=True))
def dataset_stamps(data):
 return [{'path':r['path'],'stat':stamp(data/r['path'])} for r in read(data/'.local-files.json')]
def verify_all(root,manifest,setup):
 ready=verify_models(root,manifest);data=pathlib.Path(os.environ['VLM_RECAP_WDS']);receipt=read(root/'shared-inputs-verified.json')
 assert receipt['status']=='passed' and receipt['host']==socket.gethostname()
 assert receipt['models_receipt_sha256']==sha(root/'models-verified.json')
 assert receipt['dataset_complete_sha256']==sha(data/'.local-complete.json') and receipt['dataset_files_sha256']==sha(data/'.local-files.json')
 assert receipt['dataset_stats_sha256']==sha(root/'dataset-stats.json')
 assert dataset_stamps(data)==read(root/'dataset-stats.json'),'local corpus file identity changed'
 subprocess.run(['/usr/bin/python3',str(setup/'stage_local_dataset_a01.py'),'verify'],check=True,timeout=120)
 return receipt

def main():
 mode=sys.argv[1];batch=pathlib.Path(sys.argv[2]);cfg=read(batch/'cache-config.json');root=pathlib.Path(cfg['local_root']);manifest=batch/'input-manifest.json';setup=pathlib.Path(cfg['source_setup']);work=pathlib.Path(os.environ['VLM_WORKER_DIR'])
 assert sha(setup/'stage_local_dataset_a01.py')==cfg['dataset_script_sha256']
 if mode=='stage':
  assert not (root/'shared-inputs-verified.json').exists(),'shared preparation already consumed'
  data=pathlib.Path(os.environ['VLM_RECAP_WDS']);data.parent.mkdir(parents=True,exist_ok=True)
  if not (data/'.local-complete.json').exists():
   assert not data.exists(),'partial prior corpus copy requires review'
   assert shutil.disk_usage(data.parent).free>575135408302+sum(x['bytes'] for x in read(manifest)['files'])+(32<<30)
  child=None
  def interrupted(*_):
   if child and child.poll() is None:child.terminate()
   raise SystemExit(143)
  signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
  with (work/'dataset-stage.log').open('x') as log:
   child=subprocess.Popen(['/usr/bin/python3',str(setup/'stage_local_dataset_a01.py'),'stage'],stdout=log,stderr=subprocess.STDOUT)
   try:
    stage_models(root,manifest)
    assert child.wait(timeout=7200)==0,'dataset preparation failed'
   finally:
    if child.poll() is None:
     child.terminate()
     try:child.wait(30)
     except subprocess.TimeoutExpired:child.kill();child.wait(10)
  create(root/'dataset-stats.json',dataset_stamps(data))
  create(root/'shared-inputs-verified.json',dict(at=now(),status='passed',host=socket.gethostname(),models_receipt_sha256=sha(root/'models-verified.json'),dataset_complete_sha256=sha(data/'.local-complete.json'),dataset_files_sha256=sha(data/'.local-files.json'),dataset_stats_sha256=sha(root/'dataset-stats.json'),full_byte_validation_once=True))
 elif mode!='verify':raise ValueError('stage or verify required')
 receipt=verify_all(root,manifest,setup)
 create(work/'shared-inputs-verification.json',dict(at=now(),status='passed',mode=mode,receipt=receipt,local_root=str(root),manifest_sha256=sha(manifest),shared_receipt_sha256=sha(root/'shared-inputs-verified.json')))
 print(json.dumps({'at':now(),'status':'passed','phase':'shared-inputs-'+mode}),flush=True)
if __name__=='__main__':main()
