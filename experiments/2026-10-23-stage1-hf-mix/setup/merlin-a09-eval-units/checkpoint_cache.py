"""Copy a frozen checkpoint once, hashing source bytes while streaming and rechecking local bytes."""
import concurrent.futures,hashlib,json,os,shutil,socket,subprocess,time
from pathlib import Path
from shard_ops import sha,read,write,stamp

def fullstamp(p):
 s=Path(p).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode]
def copy_one(source,dest,expected,after_copy=None):
 source=Path(source);dest=Path(dest);assert stamp(source)==expected and source.is_file() and not source.is_symlink()
 before=fullstamp(source);temp=dest.with_name(dest.name+'.partial');h=hashlib.sha256();count=0
 with source.open('rb') as src,temp.open('xb') as out:
  assert fullstamp(source)==before
  while True:
   b=src.read(8<<20)
   if not b:break
   h.update(b);out.write(b);count+=len(b)
  out.flush();os.fsync(out.fileno())
 assert fullstamp(source)==before and count==expected['size'],'source changed'
 if after_copy:after_copy(temp)
 digest=h.hexdigest();assert temp.stat().st_size==count and sha(temp)==digest,'local bytes differ from streamed source SHA'
 assert fullstamp(source)==before
 os.link(temp,dest);temp.unlink()
 return dict(relative=dest.name,bytes=count,sha256=digest,source_stat=before,local_stat=fullstamp(dest))
def verify(root,identity):
 r=read(root/'verified.json');assert r['identity_sha256']==sha(identity) and r['host']==socket.gethostname() and r['status']=='passed'
 c=read(identity)
 for f in r['files']:
  assert fullstamp(root/f['relative'])==f['local_stat'] and stamp(Path(c['path'])/f['relative'])==c['files'][f['relative']]
 assert {f['relative'] for f in r['files']}==set(c['files'])
 return r
def stage(root,identity,workers=8):
 root=Path(root);identity=Path(identity);assert 1<=workers<=8
 if (root/'verified.json').exists():return verify(root,identity)
 assert not root.exists(),'incomplete cache retained; review required';c=read(identity);source=Path(c['path']);assert all(Path(n).name==n for n in c['files'])
 root.parent.mkdir(parents=True,exist_ok=True)
 fs=json.loads(subprocess.check_output(['findmnt','--json','--target',str(root.parent),'--output','TARGET,SOURCE,FSTYPE'],text=True))['filesystems'][0]
 assert fs['fstype'] in ['overlay','ext4','xfs','btrfs','zfs'] and ':' not in fs['source'],'not confirmed local disk'
 size=sum(s['size'] for s in c['files'].values());assert shutil.disk_usage(root.parent).free>size+(32<<30)
 root.mkdir();start=time.monotonic();done=0;rows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
  futures=[pool.submit(copy_one,source/n,root/n,v) for n,v in c['files'].items()]
  for future in concurrent.futures.as_completed(futures):
   f=future.result();rows.append(f);done+=f['bytes'];elapsed=time.monotonic()-start
   print(json.dumps(dict(phase='checkpoint-stream-copy',verified_bytes=done,total_bytes=size,seconds=elapsed,mib_s=done/(1<<20)/max(elapsed,1e-3),free_bytes=shutil.disk_usage(root).free,read_workers=workers)),flush=True)
 assert sha(root/'config.json')==c['config_sha256'] and sha(root/'checkpoint_complete.json')==c['marker_sha256']
 for n,v in c['files'].items():assert stamp(source/n)==v
 receipt=dict(status='passed',host=socket.gethostname(),identity_sha256=sha(identity),files=sorted(rows,key=lambda f:f['relative']),bytes=size,seconds=time.monotonic()-start,filesystem=fs,source_hash_computed_during_only_source_read=True,local_full_sha_rechecked=True)
 write(root/'verified.json',receipt);return verify(root,identity)
if __name__=='__main__':
 import sys
 r=stage(Path(sys.argv[1]),Path(sys.argv[2]));write(Path(sys.argv[3]),r)
