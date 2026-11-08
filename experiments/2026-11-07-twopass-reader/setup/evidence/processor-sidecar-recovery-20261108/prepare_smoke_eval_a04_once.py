"""Prepare only the diagnosed missing-file smoke-evaluation recovery; never submits."""
import ast,copy,hashlib,json,shutil,sys,tempfile
from pathlib import Path
D=Path(__file__).parent;old=D/'smoke-eval-package-a03';S=D/'smoke-eval-package-a04';S.mkdir()
ROOT='/mnt/bn/tiktok-mm-5/aiic/users/liushuai/small-vlm-seed';ID='2026-11-07-twopass-reader';remote=ROOT+'/setup/'+ID+'/a04-smoke-eval'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
for p in old.iterdir():
 if p.is_file():shutil.copy2(p,S/p.name)
(S/'README.md').write_text('''# SMA-65 a04: restore omitted processor sidecar in the evaluation cache

The a02/a03 checkpoint manifests omitted the original `preprocessor_config.json`.
Both source checkpoint-4s retain this exact 341-byte file; its full SHA and
parameters match the embedded RawImageProcessor configuration. The approved
processor loader requires that sidecar to rebuild the repo-local class.

This package adds the original file to each fresh manifest and validates the
processor pair before submission and after staging. It preserves all prior
manifests, caches and failed receipts. No checkpoint is edited or synthesized.
The scientific head, weights, settings, LIMIT=20, two-pass MATH scoring,
decoding and gate tolerances are unchanged. One fresh one-H100 evaluation-only
job per arm runs missing scores/captions; the original four-step training is
not repeated. No formal release is authorized by this package. A CPU smoke
judge and firstmate's response to the prior smoke failure remain required.

Private logs are never read; only public exception classes/frames are emitted.
''')
(S/'processor_contract.py').write_text('''"""Validate the original RawImageProcessor sidecar; no Torch/model import."""
import hashlib,json
from pathlib import Path
REQUIRED={'checkpoint_complete.json','config.json','generation_config.json','model.safetensors','processor_config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','trainer_state.json','chat_template.jinja'}
def validate(manifest,root):
 files={f['name']:f for f in manifest['files']};assert len(files)==len(manifest['files']) and set(files)==REQUIRED,'checkpoint file set mismatch'
 values={}
 for n in ['processor_config.json','preprocessor_config.json']:
  b=(Path(root)/n).read_bytes();f=files[n]
  assert len(b)==f['bytes'] and hashlib.sha256(b).hexdigest()==f['sha256'],'processor sidecar identity mismatch'
  values[n]=json.loads(b)
 raw=values['preprocessor_config.json'];embedded=values['processor_config.json']
 assert raw['image_processor_type']=='RawImageProcessor' and embedded['processor_class']=='VLMProcessor'
 assert raw==embedded['image_processor'],'processor parameters differ'
 return dict(status='passed',files={n:files[n]['sha256'] for n in values},original_parameters_equal=True)
''')
source=json.loads((D/'checkpoint-processor-diagnosis-a04/source-files.json').read_text())
for arm in ['n-twopass','n-twopass-sep']:
 m=json.loads((old/'checkpoints'/(arm+'-4.json')).read_text());prior=copy.deepcopy(m)
 row=next(x for x in source if x['arm']==arm and x['name']=='preprocessor_config.json')
 assert row['exists'] and row['bytes']==341
 m['files'].append(dict(name=row['name'],bytes=row['bytes'],sha256=row['sha256'],identity=row['identity'][1:]))
 assert m['files'][:-1]==prior['files']
 write(S/'checkpoints'/(arm+'-4.json'),m)
# Minimal contract addition; original scientific constraints remain verbatim.
p=S/'contract_eval.py';s=p.read_text();assert s.count("(ID+'-smoke-a03')")==1;s=s.replace("(ID+'-smoke-a03')","(ID+'-smoke-a04')")
s+='''\n assert sha(c['recovery_completion'])==c['dependencies'][c['recovery_completion']]
 recovery=json.loads(Path(c['recovery_completion']).read_text());assert recovery['status']=='failed' and recovery['head']==HEAD and recovery['phase']=='tier-a-scores' and recovery['arm']==c['arm']
 errors=[json.loads(l) for l in Path(c['recovery_exceptions']).read_text().splitlines()]
 assert errors and errors[-1]['error_class']=='RuntimeError' and 'ValueError' in errors[-1]['nested_error_classes']
 assert errors[-1]['frames'][-1]['file']=='image_processing_auto.py'
 from processor_contract import validate
 validate(m,cp)
''';p.write_text(s)
p=S/'worker.py';s=p.read_text();needle="append(W/'phases.jsonl',dict(at=now(),phase=phase,event='exit',exit_code=0))";assert s.count(needle)==1;s=s.replace(needle,needle+"\n  from processor_contract import validate as validate_processor\n  write(W/'processor-validation.json',validate_processor(json.loads(cp_manifest.read_text()),cp))");p.write_text(s)
# CPU fixtures test the precise failure and corruption rejection.
sys.path.insert(0,str(S));from processor_contract import validate
checks=[]
for arm in ['n-twopass','n-twopass-sep']:
 m=json.loads((S/'checkpoints'/(arm+'-4.json')).read_text());root=D/'checkpoint-processor-diagnosis-a04'/arm
 assert validate(m,root)['status']=='passed';checks.append(arm+':original-sidecar-passes')
 bad=copy.deepcopy(m);bad['files']=[f for f in bad['files'] if f['name']!='preprocessor_config.json']
 try:validate(bad,root)
 except AssertionError:checks.append(arm+':omission-rejected')
 else:raise AssertionError('omission accepted')
 with tempfile.TemporaryDirectory() as td:
  t=Path(td)
  for n in ['preprocessor_config.json','processor_config.json']:shutil.copy2(root/n,t/n)
  (t/'preprocessor_config.json').write_bytes(b'{}')
  try:validate(m,t)
  except AssertionError:checks.append(arm+':corruption-rejected')
  else:raise AssertionError('corruption accepted')
 bad=copy.deepcopy(m);bad['files'].append(copy.deepcopy(m['files'][0]))
 try:validate(bad,root)
 except AssertionError:checks.append(arm+':duplicate-rejected')
 else:raise AssertionError('duplicate accepted')
for p in S.glob('*.py'):ast.parse(p.read_text())
write(S/'validation.json',dict(status='passed',cpu_fixtures=checks,fixture_count=len(checks),scheduler_calls=0,model_imports=0,scientific_changes=False))
obs=D/'closeout-observations/20261108T092608Z';jids={'n-twopass':'51d13410f3d15eca','n-twopass-sep':'e29bb90b66d454aa'}
for arm,jid in jids.items():
 c=json.loads((old/'configs'/('smoke-eval-'+arm+'-a03.json')).read_text());stem='smoke-eval-'+arm+'-a04'
 c['control']=remote+'/jobs/'+stem;c['eval_dir']=ROOT+'/runs/'+ID+'-smoke-a04/eval/'+arm
 prior_control=json.loads((old/'configs'/('smoke-eval-'+arm+'-a03.json')).read_text())['control']
 c['recovery_completion']=prior_control+'/worker/completion.json';c['recovery_exceptions']=prior_control+'/worker/scoring-exceptions.jsonl'
 c['dependencies'][c['recovery_completion']]=sha(obs/jid/'completion.json');c['dependencies'][c['recovery_exceptions']]=sha(obs/jid/'scoring-exceptions.jsonl')
 c['checkpoint_manifest_sha256']=sha(S/c['checkpoint_manifest'])
 for n in ['src/vlm/models/processing_vlm.py','src/vlm/models/image_processing_raw.py']:c['code_sources'][n]=sha(D/'approved'/n)
 c['sources']={p.name:sha(p) for p in S.iterdir() if p.is_file()};write(S/'configs'/(stem+'.json'),c)
 m=json.loads((old/'manifests'/('smoke-eval-'+arm+'-a03.yaml')).read_text());raw=json.dumps(m).replace('/a03-smoke-eval/','/a04-smoke-eval/').replace('smoke-eval-'+arm+'-a03','smoke-eval-'+arm+'-a04');m=json.loads(raw)
 m['jobDefVersion']['name']='s65_'+('p' if arm=='n-twopass' else 'pr')+'_smoke_eval_a04'
 write(S/'manifests'/(stem+'.yaml'),m)
write(D/'checkpoint-processor-diagnosis-a04/diagnosis.json',dict(status='diagnosed',failure='runner checkpoint manifests omitted preprocessor_config.json',both_source_sidecars_exist=True,source_bytes=341,source_sha256=source[0]['sha256'],raw_parameters_equal=True,original_manifests_retained=True,old_cache_untouched=True,scientific_code_change=False,training_replay=False,next_action='fresh evaluation-only cache contains all original files; formal hold remains'))
print(json.dumps(dict(status='prepared',package=str(S),fixtures=len(checks),submitted=0)))
