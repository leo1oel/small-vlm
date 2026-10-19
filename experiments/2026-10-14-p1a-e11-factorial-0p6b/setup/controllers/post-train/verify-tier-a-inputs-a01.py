"""Bounded read-only benchmark validation, with durable progress and public manifest."""
from pathlib import Path
import hashlib
import json
import os
import time

ROOT=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed')
OUT=ROOT/'setup/2026-10-14-p1a-e11-factorial-0p6b/a03/tier-a-input-verification-a01'
b=ROOT/'benchmarks'
os.umask(0o077)
OUT.mkdir()
files={};began=time.time()
def write(n,v):
 with (OUT/n).open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
def add(p,expected=None):
 assert time.time()-began<1200,'benchmark verification deadline'
 assert not (ROOT/'setup/STOP').exists() and not (OUT/'STOP').exists()
 s=p.stat();raw=p.read_bytes();after=p.stat();h=hashlib.sha256(raw).hexdigest()
 assert (s.st_size,s.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
 if expected:assert h==expected
 files[str(p.relative_to(b))]={'sha256':h,'bytes':len(raw)}
 if len(files)%100==0:print(json.dumps({'verified_files':len(files),'seconds':time.time()-began}),flush=True)
write('start.json',{'started_epoch':began,'timeout_seconds':1200,'prior_read_only_attempt':{'command':'ssh 63662 python3 - via stdin; benchmark hashes captured only on completion','error_class':'TimeoutExpired','seconds':240,'gpu_jobs_submitted':0,'training_retries':0},'no_uploads':True})
try:
 for d,count,expected in [('evalset-recap256',256,'057687a010d1a0621c33b7b9896088be1d89f6321d459daafacdc92c6ad3d3c8'),('paper-heldout-20261002-coco-val1000',1000,'d3acf996ed2605af17bb7eedef5ef2c61d4fee320694c7a0b36cdbdde6344b67')]:
  p=b/d/'manifest.json';add(p,expected);m=json.loads(p.read_text());assert len(m['samples'])==count
  hashes=json.loads((b/d/'sha256sums.json').read_text()) if count==256 else None
  if hashes:add(b/d/'sha256sums.json')
  for s in m['samples']:add(b/d/s['image'],hashes[s['image']] if hashes else s['image_sha256'])
 p=b/'CAPEval/data/checklist.jsonl';add(p,'dba184d9bf7957abac8d342951231a093d3a913ca3fc2a88bf462c2a3f8fb547')
 rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()];assert len(rows)==300 and len({r['img_path'] for r in rows})==300
 for r in rows:
  name=Path(r['img_path']).name;assert name==r['img_path'];add(b/'CAPEval/data/image'/name)
 manifest={'status':'verified','files':files,'counts':{'coco1000':1000,'recap256':256,'capeval':300},'checks':'COCO original image_sha256; ReCap original sha256sums; CAPEval fixed original checklist and observed image hashes'}
 write('eval-inputs-a01.json',manifest)
 write('completion.json',{'status':'passed','files':len(files),'bytes':sum(v['bytes'] for v in files.values()),'seconds':time.time()-began,'manifest_sha256':hashlib.sha256((OUT/'eval-inputs-a01.json').read_bytes()).hexdigest()})
 print(json.dumps({'status':'passed','files':len(files)}),flush=True)
except BaseException as e:
 write('completion.json',{'status':'failed','error_class':type(e).__name__,'seconds':time.time()-began,'verified_files':len(files),'stop_blind_retries':True})
 raise SystemExit(type(e).__name__) from None
