"""Fixed SMA-65 comparison with the actual accepted/released job families."""
import hashlib,json,re,subprocess
from pathlib import Path,PurePosixPath
HEAD='16c9545e2cf2d8aaddb06c108df1efe47bf97608';ID='2026-11-07-twopass-reader'
LABELS=['n-twopass-s42-twopass','n-twopass-sep-s42-twopass','n-selfdistill-own-s42-twopass','n-dist-s42','x-dist-s42','n-reader-sep-s42']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def controls(root):
 s=Path(root)/'setup'/ID;out={}
 for label in LABELS:
  if label.startswith('n-twopass'):
   arm=label.removesuffix('-s42-twopass')
   out[label]=[(s/'a08-eval/jobs'/('eval-'+arm+'-final-22667-a02')/'worker','evaluation-validation.json'),(s/'a08-judge/jobs'/('judge-'+label+'-a02')/'worker','judge-validation.json')]
  elif label.startswith('n-selfdistill'):
   out[label]=[(s/'a02-comparator/jobs'/('comparator-'+label+'-a02')/'worker','evaluation-validation.json'),(s/'a03-final-judge/jobs'/('judge-'+label+'-a01')/'worker','judge-validation.json')]
  else:out[label]=[(s/'a04-comparator-acceptance',label+'-posthoc-audit.json')]
 return out

def dependency_paths(root):
 paths=[];s=Path(root)/'setup'/ID
 for label,values in controls(root).items():
  for w,n in values:
   if n.endswith('-posthoc-audit.json'):
    original=s/'a02-comparator/jobs'/('comparator-'+label+'-a02')
    paths.extend([w/n,original/'worker/completion.json',original/'submission.json'])
   else:paths.extend([w/'completion.json',w/n,w.parent/'submission.json'])
 paths.extend(s/'a04-comparator-acceptance'/n for n in ['collection.json','audit-summary.json','schema-validation.json'])
 return paths

def validate_dependencies(c):
 pins=json.loads(Path(__file__).with_name('accepted-comparator-audits.json').read_text())
 expected={str(p) for p in dependency_paths(c['root'])};assert set(c['dependencies'])==expected
 for p,h in c['dependencies'].items():assert sha(p)==h
 s=Path(c['root'])/'setup'/ID;A=s/'a04-comparator-acceptance'
 for n in ['collection.json','audit-summary.json','schema-validation.json']:
  assert sha(A/n)==pins['audit_files'][n]
 reports={}
 for label,values in controls(c['root']).items():
  reports[label]=[]
  for w,name in values:
   v=json.loads((w/name).read_text())
   if name.endswith('-posthoc-audit.json'):
    original=s/'a02-comparator/jobs'/('comparator-'+label+'-a02')
    assert sha(w/name)==pins['audit_files'][name]
    assert sha(original/'worker/completion.json')==pins['original_completions'][label]
    done=json.loads((original/'worker/completion.json').read_text());sub=json.loads((original/'submission.json').read_text())
    assert done['status']=='failed' and done['exit_code']==2
    assert sub['job_id']==pins['native_jobs'][label]
    assert v['arm']==label and v['reused_judge_passes']==3 and v['pending_judge_passes']==0
    assert v['caption_anchor']['status']=='passed' and v['caption_anchor']['tolerance_nats_per_image']==0.0001
    assert v['anchor_miss_policy']=='Report miss; within-merlin contrasts stand'
   else:
    done=json.loads((w/'completion.json').read_text());sub=json.loads((w.parent/'submission.json').read_text())
    assert done['status']=='passed' and done['exit_code']==0
   assert v['status']=='passed' and done['head']==v['head']==sub['head']==HEAD
   assert re.fullmatch('[0-9a-f]{16}',sub['job_id'])
   if name=='judge-validation.json':assert v['samples']==300 and v['passes']==3
   else:
    assert v['self_distill_path']==('two_pass' if label.endswith('-twopass') else 'single')
    assert v['coco_images']==1000 and v['recap_images']==256
    assert v['likelihood_items']=={'pope':9000,'sugarcrepe':7511,'imagenet100_zeroshot':1000}
   reports[label].append(v)
 return reports
def validate_manifest(c,m):
 assert m['labels']==LABELS
 assert c['judge_protocol']=={'passes':1,'selected_pass':1,'owner_comment':6759855315}
 assert not any('/judge/pass-' in f['name'] and '/judge/pass-1/' not in f['name'] for f in m['files'])
 assert {PurePosixPath(f['name']).parts[0] for f in m['files'] if '/judge/pass-1/verdicts.jsonl' in f['name']}==set(LABELS)
 assert m['labels']==LABELS and len({f['name'] for f in m['files']})==len(m['files'])
 assert {PurePosixPath(f['name']).parts[0] for f in m['files']}==set(LABELS)
 assert sum(f['bytes'] for f in m['files'])<12*(1<<30)
 for f in m['files']:
  n=PurePosixPath(f['name']);assert not n.is_absolute() and '..' not in n.parts and n.parts[0] in LABELS and len(n.parts)>1
  assert all(not part.startswith('.') and 'private' not in part.lower() for part in n.parts)
  assert Path(f['source'])==Path(c['eval_root'])/n and 0<=f['bytes']<128*1024*1024
  assert re.fullmatch('[0-9a-f]{64}',f['sha256']) and len(f['source_stat'])==6 and f['source_stat'][2]==f['bytes']
def validate(c,s):
 s=Path(s);r=Path(c['repo'])
 prior=json.loads((s/'prior-native-terminal.json').read_text());p=Path(c['root'])/'setup/native-terminal-reconciliations'/(prior['job_id']+'.json')
 assert sha(p)==sha(s/'prior-native-terminal.json')
 assert prior['job_id']=='c9bcc92db62fcc4c' and prior['native']['status']==5 and prior['native']['arnold_trial_status']=='failed'
 old=Path(prior['control']);assert sha(old/'submission.json')==prior['submission_sha256'] and not (old/'worker').exists()
 assert c['head']==HEAD and c['experiment']==ID and c['approval_id']==6709766084 and c['kind']=='compare' and c['arm']=='compare'
 assert c['labels']==LABELS and (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'])==(0,8,64000,28800)
 assert Path(c['eval_root'])==Path(c['root'])/'runs'/ID/'eval' and Path(c['output'])==Path(c['root'])/'runs'/ID/'comparisons'
 assert subprocess.check_output(['git','-C',str(r),'rev-parse','HEAD'],text=True).strip()==HEAD and not subprocess.check_output(['git','-C',str(r),'status','--porcelain'],text=True).strip()
 assert sha(r/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(r/n)==h
 validate_dependencies(c)
 manifest=s/c['input_manifest'];assert sha(manifest)==c['input_manifest_sha256'];m=json.loads(manifest.read_text())
 validate_manifest(c,m)
 return m
