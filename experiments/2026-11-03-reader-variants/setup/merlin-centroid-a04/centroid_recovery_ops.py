"""Run only the independent centroid component after unsupported geometry."""
from pathlib import Path
from closeout_ops import read,sha,finite,validate as validate_base

def validate(c,setup,fresh=False):
 setup=Path(setup);assert c['kind']=='centroid' and c['pr']==93
 base=dict(c,kind='milestone');validate_base(base,setup,fresh=fresh)
 assert sha(c['original_config'])==c['original_config_sha256']
 old=read(c['original_config']);assert old['kind'] in ['geometry','milestone']
 for k in ['head','arm','step','scientific_base','code_sources','repo','shared_root','shared_receipt_sha256','checkpoint_manifests','eval_workers','seed','gpus','cpus','memory_mib']:
  assert c[k]==old[k]
 assert c['control']!=old['control'] and c['output']!=old['output']
 w=Path(old['control'])/'worker';assert sha(w/'completion.json')==c['original_completion_sha256']
 done=read(w/'completion.json');assert done['status']=='failed' and done['head']==c['head']
 assert sha(Path(old['control'])/'STOP')==c['original_stop_sha256']
 assert not (Path(old['output'])/'centroid_probe.json').exists()
 if old['kind']=='geometry':
  assert sha(w/'geometry-error-public.json')==c['geometry_error_sha256']
  error=read(w/'geometry-error-public.json');assert any(x.get('worker_error_class')=='ValueError' and any(f['file']=='reader_handoff_audit.py' and f['line']==48 for f in x.get('worker_frames',[])) for x in error['exceptions'])
 else:
  assert sha(w/'score-prefix-gate.json')==c['prefix_gate_sha256'];g=read(w/'score-prefix-gate.json')
  assert g['status']=='passed' and g['step']==c['step'] and g['accepted_scope']=='COCO-1000 and ReCap-256 only'
 return True

def evaluation_gate(c,cp):
 p=Path(c['output'])/'centroid_probe.json';d=read(p);finite(d)
 assert d['n_train']==5000 and d['n_val']==5000
 assert d['checkpoint']==str(Path(cp).resolve()) and d['limit']==0 and d['classes']=='every tenth of the sorted 1000 ImageNet-1k synsets'
 assert len(d['accuracy_by_layer'])==29
 return dict(status='passed',head=c['head'],arm=c['arm'],step=c['step'],kind='centroid',accepted_scope='independent ImageNet-100 centroid only; geometry remains missing',centroid_train=5000,centroid_val=5000,files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))])
