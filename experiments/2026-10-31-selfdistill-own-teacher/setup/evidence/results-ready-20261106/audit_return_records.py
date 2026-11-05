"""Read-only audit of delivered records against frozen manifests and accepted public receipts."""
import datetime,hashlib,json,re
from pathlib import Path
D=Path(__file__).parent;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();out=[]
for pkg in json.loads((D/'closeout-packages.json').read_text()):
 for rel in pkg['configs']:
  cp=Path(pkg['local'])/rel;c=json.loads(cp.read_text())
  if c['kind']!='return':continue
  tag=Path(rel).stem;src=D/'collected'/str(pkg['pr'])/tag
  if not (src/'transfer.json').exists():continue
  tx=json.loads((src/'transfer.json').read_text())
  if not tx['accepted']:continue
  gate=json.loads((src/'worker/return-gate.json').read_text());record=json.loads((src/'outputs/checkpoints.json').read_text());assert gate['status']=='passed' and gate['head']==c['head'] and gate['optimizer'] is False
  assert sha(src/'outputs/checkpoints.json')==gate['record_sha256'] and set(record['checkpoints'])=={f'checkpoint-{s}' for s in [1000,2500,5000,10000,22667]}
  assert record['runner']=='seed' and record['experiment']==c['experiment'] and record['run']==c['arm']+'-s42'
  total=0;files=0;steps=[]
  for name in c['checkpoint_manifests']:
   mp=Path(pkg['local'])/name;m=json.loads(mp.read_text());cache=json.loads((src/'worker'/f'cache-{m["step"]}.json').read_text());r=record['checkpoints'][f'checkpoint-{m["step"]}'];assert r['optimizer'] is False
   assert cache['status']=='passed' and cache['full_sha256_verified'] and cache['manifest_sha256']==sha(mp) and cache['source']==m['checkpoint']
   expected={f['name']:f for f in m['files']};verified={f['name']:f for f in cache['files']};assert set(r['files'])==set(expected)==set(verified)
   for n,f in r['files'].items():
    assert not re.match(r'^(optimizer.*\.(pt|bin)|scheduler\.pt|rng_state.*\.pth|energon_state.*\.pt|training_args\.bin)$',n)
    assert f['bytes']==expected[n]['bytes']==verified[n]['bytes'] and f['sha256']==verified[n]['sha256'] and len(f['sha256'])==64
    assert f['blob']==record['prefix']+f'/checkpoint-{m["step"]}/'+n
    if 'sha256' in expected[n]:assert expected[n]['sha256']==f['sha256']
    total+=f['bytes'];files+=1
   steps.append(m['step'])
  assert total==gate['bytes'] and len(steps)==gate['checkpoints']==5
  out.append(dict(pr=pkg['pr'],arm=c['arm'],head=c['head'],steps=sorted(steps),files=files,bytes=total,optimizer=False,record_sha256=gate['record_sha256'],record_source=gate['record'],manifest_binding='all names, byte counts and SHA values agree with full worker verification',azure_verification=gate['verification'],status='passed'))
p=D/'delivery-audit.json';p.write_text(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),arms=out),indent=2)+'\n')
for r in out:print(json.dumps({k:r[k] for k in ['pr','arm','steps','files','bytes','status']}))
