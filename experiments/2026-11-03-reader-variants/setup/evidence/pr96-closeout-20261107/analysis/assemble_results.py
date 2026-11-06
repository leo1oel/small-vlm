"""Merge only verified new components into a separate, immutable-input result tree."""
import hashlib,json,sys
from pathlib import Path
N=Path(__file__).parent;OLD=Path('/tmp/small-vlm-sma59-61-closeout-20261106/a01')
packages=json.loads((N/'packages.json').read_text())+[json.loads((N/'judge-package-pr93.json').read_text())]
def sha(b):return hashlib.sha256(b).hexdigest()
def copy(src,dest):
 b=src.read_bytes();dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():assert dest.read_bytes()==b,'conflicting accepted result: '+str(dest)
 else:dest.write_bytes(b)
 return dict(bytes=len(b),sha256=sha(b))
requested={int(x) for x in sys.argv[1:]} if sys.argv[1:] else {93,94}
assert requested <= {93,94}
for pr in sorted(requested):
 root=N/'assembled'/str(pr);root.mkdir(parents=True,exist_ok=True);manifest={}
 previous=OLD/'assembled'/str(pr);original=json.loads((previous/'accepted-components.json').read_text())
 for tag,c in original.items():
  entry=dict(c);entry['historical_accepted']=True;entry['files']=[]
  for f in c['files']:
   src=previous/f['path'];b=src.read_bytes();assert len(b)==f['bytes'] and sha(b)==f['sha256'];v=copy(src,root/f['path']);entry['files'].append(dict(path=f['path'],source=str(src),**v))
  manifest['accepted-before-pr96:'+tag]=entry
 for p in sorted((N/'collected'/str(pr)).glob('*/transfer.json')):
  rec=json.loads(p.read_text())
  if not rec['accepted']:continue
  tag=rec['tag'];matches=[Path(x['local'])/'configs'/(tag+'.json') for x in packages if x['pr']==pr and (Path(x['local'])/'configs'/(tag+'.json')).exists()];assert len(matches)==1
  config=json.loads(matches[0].read_text());assert rec['completion']['head']==config['head'] and rec['completion']['status']=='passed'
  for f in rec['files']:
   b=(p.parent/f['stored']).read_bytes();assert len(b)==f['bytes'] and sha(b)==f['sha256']
  out=p.parent/'outputs';kind=config['kind'];arm=config['arm'];step=config['step'];run=arm+'-s42';dest=root/(run if step==22667 else run+'-'+str(step));choices=[]
  if kind in ['nongeo-scores','nongeo-milestone']:
   choices=[(out/name,dest/name) for name in ['coco1000.json','recap256.jsonl','recap256.header.json','centroid_probe.json']]
   if kind=='nongeo-scores':choices += [(q,dest/'likelihood'/q.name) for q in sorted((out/'likelihood').glob('*')) if q.suffix in ['.json','.jsonl']]
  elif kind=='geometry':choices=[(out/'geometry.json',dest/'geometry.json')]
  elif kind=='likelihood':choices=[(q,dest/'likelihood'/q.name) for q in sorted((out/'likelihood').glob('*')) if q.suffix in ['.json','.jsonl']]
  elif kind=='captions':choices=[(q,dest/q.name) for q in sorted(out.glob('capeval-*.json'))]
  elif kind=='return':choices=[(out/'checkpoints.json',dest/'checkpoints.json')]
  elif kind=='judge':choices=[(out/f'pass-{i}'/name,dest/'judge'/f'pass-{i}'/name) for i in [1,2,3] for name in ['verdicts.jsonl','judge_metadata.json','judge_errors.json','metrics.json','results_summary.json']]
  elif kind=='probe':choices=[(out/'probe.json',root/'probe/x-dist-static-pr96.json')]
  else:raise AssertionError('unsupported component '+kind)
  assert choices
  files=[]
  for src,target in choices:
   assert src.is_file();files.append(dict(path=str(target.relative_to(root)),source=str(src),**copy(src,target)))
  manifest['pr96-closeout:'+tag]=dict(transfer=str(p),transfer_sha256=sha(p.read_bytes()),kind=kind,arm=arm,step=step,evaluation_commit=config['head'],training_commit=config['training_head'],files=files)
 if pr==94 and (N/'cpu-compare/validation.json').exists():
  v=json.loads((N/'cpu-compare/validation.json').read_text());assert v['status']=='passed' and v['head']=='e43555874fc57e25b12b074a8ce7b6cbd74dfad7'
  b=(N/'cpu-compare/compare.json').read_bytes();assert sha(b)==v['output_sha256'] and len(b)==v['output_bytes'];copy(N/'cpu-compare/compare.json',root/'probe/compare-pr96.json');copy(N/'cpu-compare/validation.json',root/'probe/compare-pr96-validation.json')
 (root/'accepted-components.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(dict(pr=pr,previous_components=len(original),new_components=len(manifest)-len(original))))
