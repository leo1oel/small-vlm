"""Complete public-record audit with the full SHA receipts produced by staging."""
import hashlib,json,sys
from pathlib import Path
D=Path(__file__).parent;A=D/'collected-posttrain-a03';V=A/'cpu-audit'
sys.path.insert(0,str(D/'return-package-a02'))
from upload_from_cache import verify_return
record=json.loads((A/'collection-recovery.json').read_text());assert record['status']=='passed'
for x in record['files']:
 b=(A/x['name']).read_bytes();assert len(b)==x['bytes'] and hashlib.sha256(b).hexdigest()==x['sha256']
extra=json.loads((A/'return-source-cache-receipts/collection.json').read_text());assert extra['status']=='passed'
for x in extra['files']:
 b=(A/'return-source-cache-receipts'/(x['arm']+'.json')).read_bytes();assert len(b)==x['bytes'] and hashlib.sha256(b).hexdigest()==x['sha256']
results=[]
for p in sorted(V.glob('*-audit.json')):
 got=json.loads(p.read_text());assert got['status']=='passed'
 for x in got['files']:
  b=Path(x['path']).read_bytes();assert len(b)==x['bytes'] and hashlib.sha256(b).hexdigest()==x['sha256']
 results.append({k:got[k] for k in ['arm','step','caption_token_nll','inference_keep','coco_images','geometry_pairs']})
assert len(results)==12
returns=[]
for row in json.loads((D/'return-a02-submissions.json').read_text()):
 c=json.loads((D/'return-package-a02/configs'/(row['stem']+'.json')).read_text());cache=json.loads((A/'return-source-cache-receipts'/(c['arm']+'.json')).read_text())
 for x in c['checkpoints']:
  p=D/'return-package-a02'/x['manifest'];assert hashlib.sha256(p.read_bytes()).hexdigest()==x['manifest_sha256'];m=json.loads(p.read_text());r=cache[str(x['step'])]
  assert r['manifest_sha256']==x['manifest_sha256'] and r['status']=='passed' and r['full_sha256_verified'] and r['source']==m['checkpoint']
  byname={f['name']:f for f in m['files']}
  for f in r['files']:assert f['bytes']==byname[f['name']]['bytes'] and f['source_stat'][1:]==byname[f['name']]['identity']
 returned=json.loads((A/'outputs/return'/c['run_name']/'checkpoints.json').read_text());verify_return(returned,cache,c)
 returns.append(dict(arm=c['arm'],checkpoints=len(returned['checkpoints']),files=sum(len(v['files']) for v in returned['checkpoints'].values()),bytes=sum(f['bytes'] for v in returned['checkpoints'].values() for f in v['files'].values()),optimizer=False))
report=dict(status='passed',head=record['head'],evals=results,returns=returns,source_collection_sha256=hashlib.sha256((A/'collection-recovery.json').read_bytes()).hexdigest(),cache_receipts_sha256=hashlib.sha256((A/'return-source-cache-receipts/collection.json').read_bytes()).hexdigest(),validation='Original pinned evaluation predicates re-executed on SHA-verified public outputs. Return file byte counts, full SHA, blob paths and no-optimizer identity match source staging receipts bound to original manifests. No Azure upload repeated.',observation_correction='Milestone geometry is 256 pairs. Return source manifests contain file identity, while the staged-checkpoints receipts contain the required full SHA; the audit now reads both.',scientific_acceptance=False)
with (V/'summary.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps(report))
