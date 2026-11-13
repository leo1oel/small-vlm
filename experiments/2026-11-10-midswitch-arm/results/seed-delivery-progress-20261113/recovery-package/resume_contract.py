"""Bind one bounded continuation to terminal failure and immutable completed scores."""
import hashlib,json
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify_files(root,rows):
 root=Path(root);seen=set()
 for row in rows:
  relative=Path(row['relative']);assert not relative.is_absolute() and '..' not in relative.parts and str(relative) not in seen;seen.add(str(relative))
  p=root/relative;assert p.is_file() and not p.is_symlink() and p.stat().st_size==row['bytes'] and sha(p)==row['sha256']
 return True

def validate_resume(c,setup):
 assert c['arm']=='n-midswitch' and c['self_distill_path']=='single' and c['resume_existing_scores'] is True
 e=json.loads((Path(setup)/'resume-evidence.json').read_text());assert e['status']=='passed' and e['eval_dir']==c['eval_dir']
 assert e['checkpoint']==str(Path('/tmp/small-vlm-checkpoints')/c['checkpoint_manifest_sha256'])
 assert e['remaining_measurements']==['centroid','captions'] and e['centroid_input_files']==5000 and e['centroid_HDFS_metadata_identity_verified']
 source=Path(e['source_control'])/'worker/completion.json';assert sha(source)==e['source_completion_sha256'];done=json.loads(source.read_text());assert done['status']=='failed' and done['phase']=='tier-a-scores' and done['head']==c['head']
 expected={'coco1000.json','recap256.jsonl','recap256.header.json','geometry.json'}|{'likelihood/'+task+ext for task in ['pope','sugarcrepe','imagenet100_zeroshot'] for ext in ['.json','.jsonl']}
 assert {r['relative'] for r in e['files']}==expected and len(e['files'])==10
 verify_files(c['eval_dir'],e['files'])
 manifest=json.loads((Path(setup)/'centroid-train-inputs.json').read_text());files=manifest['files'];assert len(files)==5000 and sum(r['bytes'] for r in files)==595993668
 from collections import Counter
 classes=Counter(Path(r['relative']).parent.name for r in files);assert len(classes)==100 and set(classes.values())=={50}
 return e
