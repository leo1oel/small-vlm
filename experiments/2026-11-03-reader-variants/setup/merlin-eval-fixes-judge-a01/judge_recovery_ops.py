"""First-time judges: complete official inputs and exact caption dependency."""
from pathlib import Path
from closeout_ops import read,sha,caption_dependency
from fixed_ops import validate as validate_base
OFFICIAL='4097b9c8f246609b426f14791caf9f74e7e44657'
def manifest_gate(m):
 assert m['official_commit']==OFFICIAL and len(m['files'])==347
 assert m['bytes']==sum(f['bytes'] for f in m['files'])==125181180
 names={f['relative'] for f in m['files']}
 assert len(names)==347
 for n in ['capeval/score/prepare.py','capeval/score/evaluate.py','capeval/score/io.py','capeval/metrics/aggregate.py','capeval/metrics/report.py','data/gt_caption.jsonl','data/checklist.jsonl']:assert 'benchmarks/CAPEval/'+n in names
def validate(c,setup,fresh=False):
 assert c['kind']=='judge' and c['gpus']==0
 validate_base(c,setup,fresh=fresh)
 assert not Path(c['unused_legacy_control']).exists(),'legacy judge unexpectedly invoked; reconcile'
 m=Path(setup)/'benchmark-manifest.json';assert sha(m)==c['benchmark_manifest_sha256'];manifest_gate(read(m))
 caption_dependency(c)
 return True
