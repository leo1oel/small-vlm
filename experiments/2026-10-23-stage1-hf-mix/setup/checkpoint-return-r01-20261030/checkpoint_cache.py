"""Bounded ranged source reads; source-order SHA and complete local SHA before publish.

One file at a time shares at most eight range readers. Returned buffers are consumed
in source order, so SHA256 covers the original complete byte stream without a second
NAS pass. Partials remain untrusted and are never automatically reused.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,shutil,socket,subprocess,threading,time
from pathlib import Path
from shard_ops import sha,read,write,stamp

CHUNK_BYTES=64<<20

def fullstamp(p):
 s=Path(p).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode]

def read_range(source,offset,length):
 with Path(source).open('rb',buffering=0) as f:
  f.seek(offset);parts=[];left=length
  while left:
   b=f.read(min(left,8<<20))
   if not b:raise IOError('short source range')
   parts.append(b);left-=len(b)
 return b''.join(parts)

def copy_one(source,dest,expected,after_copy=None,workers=8,chunk_bytes=CHUNK_BYTES,progress=None):
 assert 1<=workers<=8 and 0<chunk_bytes<=CHUNK_BYTES
 source=Path(source);dest=Path(dest)
 assert source.is_file() and not source.is_symlink() and stamp(source)==expected
 assert not dest.exists() and not dest.is_symlink(),'destination already exists'
 before=fullstamp(source);temp=dest.with_name(dest.name+'.partial');digest=hashlib.sha256();count=0
 offsets=iter(range(0,expected['size'],chunk_bytes));pending=deque()
 with temp.open('xb') as out,ThreadPoolExecutor(max_workers=workers) as pool:
  def next_range():
   try:offset=next(offsets)
   except StopIteration:return False
   length=min(chunk_bytes,expected['size']-offset)
   pending.append((offset,length,pool.submit(read_range,source,offset,length)));return True
  for _ in range(workers):next_range()
  while pending:
   offset,length,future=pending.popleft();b=future.result()
   assert offset==count and len(b)==length and fullstamp(source)==before,'source range identity changed'
   digest.update(b);assert out.write(b)==len(b);count+=len(b)
   if progress:progress(len(b))
   del b;next_range()
  out.flush();os.fsync(out.fileno())
 assert count==expected['size'] and fullstamp(source)==before,'source changed'
 if after_copy:after_copy(temp)
 source_sha=digest.hexdigest()
 assert temp.stat().st_size==count and sha(temp)==source_sha,'local bytes differ from complete streamed source SHA'
 assert fullstamp(source)==before
 temp.chmod(0o444);os.link(temp,dest);temp.unlink()
 return dict(relative=dest.name,bytes=count,sha256=source_sha,source_stat=before,local_stat=fullstamp(dest))

def verify(root,identity):
 root=Path(root);identity=Path(identity)
 assert not root.is_symlink()
 r=read(root/'verified.json');assert r['identity_sha256']==sha(identity) and r['host']==socket.gethostname() and r['status']=='passed'
 c=read(identity)
 assert {f['relative'] for f in r['files']}==set(c['files'])
 for f in r['files']:
  assert not (root/f['relative']).is_symlink() and not (Path(c['path'])/f['relative']).is_symlink()
  assert fullstamp(root/f['relative'])==f['local_stat'] and fullstamp(Path(c['path'])/f['relative'])==f['source_stat']
  assert stamp(Path(c['path'])/f['relative'])==c['files'][f['relative']]
 return r

def stage(root,identity,workers=8):
 root=Path(root);identity=Path(identity);assert 1<=workers<=8
 if (root/'verified.json').exists():return verify(root,identity)
 assert not root.exists(),'incomplete cache retained; review required'
 c=read(identity);source=Path(c['path']);assert all(Path(n).name==n for n in c['files'])
 root.parent.mkdir(parents=True,exist_ok=True)
 fs=json.loads(subprocess.check_output(['findmnt','--json','--target',str(root.parent),'--output','TARGET,SOURCE,FSTYPE'],text=True))['filesystems'][0]
 assert fs['fstype'] in ['overlay','ext4','xfs','btrfs','zfs'] and ':' not in fs['source'],'not confirmed local disk'
 size=sum(s['size'] for s in c['files'].values());assert shutil.disk_usage(root.parent).free>size+(32<<30)
 root.mkdir();start=time.monotonic();counts={'copied':0,'verified':0};rows=[];stop=threading.Event()
 def emit():
  elapsed=max(.001,time.monotonic()-start)
  print(json.dumps(dict(phase='checkpoint-ranged-copy',copied_bytes=counts['copied'],verified_bytes=counts['verified'],total_bytes=size,elapsed_s=round(elapsed,2),mib_s=round(counts['copied']/(1<<20)/elapsed,2),free_bytes=shutil.disk_usage(root).free,read_workers=workers,chunk_bytes=CHUNK_BYTES)),flush=True)
 def tick():
  while not stop.wait(30):emit()
 def progress(n):counts['copied']+=n
 ticker=threading.Thread(target=tick,daemon=True);ticker.start();emit()
 try:
  for n,v in sorted(c['files'].items(),key=lambda kv:-kv[1]['size']):
   f=copy_one(source/n,root/n,v,workers=workers,progress=progress);rows.append(f);counts['verified']+=f['bytes'];emit()
  assert counts['copied']==counts['verified']==size
  assert sha(root/c.get('config_filename','config.json'))==c['config_sha256'] and sha(root/'checkpoint_complete.json')==c['marker_sha256']
  for n,v in c['files'].items():assert stamp(source/n)==v
  receipt=dict(status='passed',host=socket.gethostname(),identity_sha256=sha(identity),files=sorted(rows,key=lambda f:f['relative']),bytes=size,seconds=time.monotonic()-start,filesystem=fs,source_hash_computed_during_only_source_read=True,local_full_sha_rechecked=True,read_workers=workers,chunk_bytes=CHUNK_BYTES)
  write(root/'verified.json',receipt);return verify(root,identity)
 finally:stop.set();ticker.join()

if __name__=='__main__':
 import sys
 write(Path(sys.argv[3]),stage(Path(sys.argv[1]),Path(sys.argv[2])))
