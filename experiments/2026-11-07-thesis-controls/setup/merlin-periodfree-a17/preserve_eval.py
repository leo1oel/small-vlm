"""Copy accepted public metrics, replace only ImageNet rows, and preserve originals."""
import gzip,hashlib,json,math,os,shutil
from pathlib import Path

IMAGENET='likelihood/imagenet100_zeroshot'
REPLACED={IMAGENET+suffix for suffix in ('.json','.json.gz','.jsonl','.jsonl.gz')}

def stamp(p):
 s=Path(p).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()
def public_name(name):
 p=Path(name)
 assert not p.is_absolute() and '..' not in p.parts
 assert all(not x.startswith('.') for x in p.parts) and 'private' not in p.name.lower()
def paths(source):
 source=Path(source);assert source.is_dir() and not source.is_symlink()
 result=[]
 for p in sorted(source.rglob('*')):
  assert not p.is_symlink(),'symlink in accepted evaluation directory'
  if p.is_file():
   name=p.relative_to(source).as_posix();public_name(name);result.append(name)
 return result
def make_manifest(source):
 source=Path(source);files=[]
 for name in paths(source):
  p=source/name;before=stamp(p);assert before[2]<=128*(1<<20),'unexpected large metric file'
  digest=sha(p);assert before==stamp(p),'source changed while manifesting'
  files.append(dict(name=name,bytes=before[2],sha256=digest,identity=before))
 assert sum(r['bytes'] for r in files)<=2*(1<<30)
 result=dict(source=str(source),files=files);validate_manifest(result);return result
def validate_manifest(m):
 source=Path(m['source']);rows={r['name']:r for r in m['files']}
 assert len(rows)==len(m['files']) and set(rows)==set(paths(source))
 assert 'tier_a.json' in rows and 'coco1000.json' in rows
 assert len(set(rows)&{IMAGENET+'.json',IMAGENET+'.json.gz'})==1
 assert len(set(rows)&{IMAGENET+'.jsonl',IMAGENET+'.jsonl.gz'})==1
 for name,r in rows.items():
  public_name(name);s=stamp(source/name)
  assert s[1:]==r['identity'][1:] and s[2]==r['bytes'],'source identity changed'
def checked_bytes(m,name):
 r=next(x for x in m['files'] if x['name']==name);p=Path(m['source'])/name;before=stamp(p)
 assert before[1:]==r['identity'][1:]
 b=p.read_bytes();assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256'] and before==stamp(p)
 return gzip.decompress(b) if name.endswith('.gz') else b
def original_imagenet(m):
 summary=next(r['name'] for r in m['files'] if r['name'] in (IMAGENET+'.json',IMAGENET+'.json.gz'))
 rows=next(r['name'] for r in m['files'] if r['name'] in (IMAGENET+'.jsonl',IMAGENET+'.jsonl.gz'))
 return json.loads(checked_bytes(m,summary)),[json.loads(line) for line in checked_bytes(m,rows).splitlines() if line.strip()]
def copy_other_metrics(m,destination):
 validate_manifest(m);destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
 (destination/'likelihood').mkdir()
 copied=0
 for r in m['files']:
  if r['name'] in REPLACED:continue
  source=Path(m['source'])/r['name'];before=stamp(source);assert before[1:]==r['identity'][1:]
  target=destination/r['name'];target.parent.mkdir(parents=True,exist_ok=True);temp=target.with_name(target.name+'.copy-partial')
  with source.open('rb') as src,temp.open('xb') as dst:shutil.copyfileobj(src,dst,1<<20)
  assert before==stamp(source) and temp.stat().st_size==r['bytes'] and sha(temp)==r['sha256'],'copy identity/SHA mismatch'
  os.replace(temp,target);copied+=1
 assert not any((destination/n).exists() for n in REPLACED)
 return copied
def finite(v):
 if isinstance(v,float):assert math.isfinite(v)
 elif isinstance(v,dict):
  for x in v.values():finite(x)
 elif isinstance(v,list):
  for x in v:finite(x)
def validate_result(m,destination,checkpoint,path):
 destination=Path(destination);validate_manifest(m);old,oldrows=original_imagenet(m)
 summary=json.loads((destination/(IMAGENET+'.json')).read_text());rows=[json.loads(x) for x in (destination/(IMAGENET+'.jsonl')).read_text().splitlines() if x.strip()]
 finite(summary);finite(rows)
 assert summary['scorer']['checkpoint']==str(Path(checkpoint).resolve()) and summary['scorer']['self_distill_path']==path and summary['limit']==0
 for field in ('config_sha256','dtype','plain_caption_terminal','plain_caption_read_token'):
  assert summary['scorer'][field]==old['scorer'][field],'scoring protocol changed'
 assert old['n_items']==summary['n_items']==len(oldrows)==len(rows)==1000
 assert len({r['key'] for r in oldrows})==len({r['key'] for r in rows})==1000
 assert {(r['key'],r['label']) for r in oldrows}=={(r['key'],r['label']) for r in rows}
 assert summary['selection_sha256']==old['selection_sha256']
 for field in ('correct','correct_no_period'):assert all(r[field] in (0,1,False,True) for r in rows)
 top1=sum(r['correct'] for r in rows)/1000;no_period=sum(r['correct_no_period'] for r in rows)/1000
 assert math.isclose(summary['summary']['top1']['value'],top1,rel_tol=0,abs_tol=1e-12)
 assert math.isclose(summary['summary']['top1_no_period']['value'],no_period,rel_tol=0,abs_tol=1e-12)
 others={r['name'] for r in m['files'] if r['name'] not in REPLACED}
 assert set(paths(destination))==others|{IMAGENET+'.json',IMAGENET+'.jsonl'}
 for r in m['files']:
  if r['name'] not in REPLACED:assert (destination/r['name']).stat().st_size==r['bytes'] and sha(destination/r['name'])==r['sha256']
 reference=old['summary']['top1']['value'];delta=top1-reference
 return dict(status='passed',images=1000,top1=top1,top1_no_period=no_period,reference_top1=reference,delta=delta,tolerance=.002,anchor_status='passed' if abs(delta)<=.002+1e-12 else 'miss-report-required',anchor_miss_policy='Report miss; within-merlin rescored rows stand',other_metric_files_verified=len(others),originals_preserved=True)
