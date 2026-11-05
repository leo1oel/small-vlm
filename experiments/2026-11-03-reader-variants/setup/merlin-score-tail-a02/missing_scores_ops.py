"""Missing-only tail contracts; the approved science and accepted prefix stay fixed."""
from pathlib import Path
from closeout_ops import read,sha,finite,validate as validate_base
KINDS=['likelihood','geometry']
def validate(c,setup,fresh=False):
 assert c['kind'] in KINDS and c['step']==22667 and c['gpus']==1
 validate_base(dict(c,kind='scores'),setup,fresh=fresh)
 assert sha(c['original_config'])==c['original_config_sha256'];old=read(c['original_config'])
 assert all(c[k]==old[k] for k in ['pr','head','arm','step','scientific_base','repo','shared_root','shared_receipt_sha256','shared_mount','code_sources','checkpoint_manifests'])
 assert c['control']!=old['control'] and c['output']!=old['output']
 assert sha(c['prefix_gate'])==c['prefix_gate_sha256'];gate=read(c['prefix_gate'])
 assert gate['status']=='passed' and gate['kind']=='score-prefix' and gate['head']==c['head'] and gate['arm']==c['arm']
 assert gate['original_config_sha256']==c['original_config_sha256']
 completion=Path(old['control'])/'worker/completion.json';done=read(completion)
 assert sha(completion)==gate['original_completion_sha256'] and done['status']=='failed' and done['child_exit_code']==1 and done['phase']=='scores'
 assert {Path(f['path']).name for f in gate['files']}=={'coco1000.json','recap256.jsonl','recap256.header.json','timings-scores.tsv'}
 for f in gate['files']:assert Path(f['path']).stat().st_size==f['bytes'] and sha(f['path'])==f['sha256']
 assert c['likelihood_benchmarks']==str(Path(c['shared_root'])/'benchmarks')
 assert all(f['absent_from_local_cache_manifest'] for f in gate['diagnosis']['missing_inputs'])
 return True

def evaluation_gate(c,cp):
 out=Path(c['output']);details={}
 if c['kind']=='likelihood':
  for name,expected in [('pope',9000),('sugarcrepe',7511),('imagenet100_zeroshot',1000)]:
   summary=read(out/'likelihood'/(name+'.json'));finite(summary);rows=[__import__('json').loads(l) for l in (out/'likelihood'/(name+'.jsonl')).read_text().splitlines() if l.strip()];finite(rows)
   assert len(rows)==len({r['key'] for r in rows})==expected
   assert summary['scorer']['checkpoint']==str(Path(cp).resolve()) and summary['scorer']['dtype']=='bf16' and summary['limit']==0
   if name in ['pope','sugarcrepe']:
    setname='pope-statements' if name=='pope' else name;manifest=read(Path(c['likelihood_benchmarks'])/setname/'manifest.json');assert {r['key'] for r in rows}=={r['key'] for r in manifest['samples']}
   details[name]={'rows':len(rows),'summary':summary['summary']}
 else:
  geometry=read(out/'geometry.json');centroid=read(out/'centroid_probe.json');finite(geometry);finite(centroid)
  assert geometry['checkpoint']==centroid['checkpoint']==str(Path(cp).resolve())
  assert geometry['summary']['n_pairs']==1000 and centroid['n_train']==5000 and centroid['n_val']==5000
  details.update(geometry_pairs=1000,centroid_train=5000,centroid_val=5000)
 files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file() and p.suffix in ['.json','.jsonl','.tsv','.txt'] and '.private.' not in p.name]
 return dict(status='passed',head=c['head'],arm=c['arm'],kind=c['kind'],step=22667,files=files,prefix_gate_sha256=c['prefix_gate_sha256'],missing_only=True,**details)
