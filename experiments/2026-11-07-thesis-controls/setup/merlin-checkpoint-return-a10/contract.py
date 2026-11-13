import hashlib,json,subprocess
from pathlib import Path
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538';ID='2026-11-07-thesis-controls';ARMS=['n-twopass-rsep','n-reader-joint','n-none-twopass'];STEPS=[1000,2500,5000,10000,22667]
FILES={'checkpoint_complete.json','config.json','generation_config.json','model.safetensors','processor_config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','trainer_state.json','chat_template.jinja'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def validate(c,s):
 s=Path(s);repo=Path(c['repo']);assert c['head']==HEAD and c['experiment']==ID and c['approval_id']==6718977979 and c['kind']=='checkpoint-return' and c['arm'] in ARMS and c['optimizer'] is False and c['runner']=='seed'
 assert c['run_name']==c['arm']+'-s42' and c['steps']==STEPS and (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'])==(0,4,64000,43200)
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD and not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(repo/n)==h
 for p,h in c['dependencies'].items():assert sha(p)==h
 d=json.loads(Path(c['formal_completion']).read_text());t=json.loads(Path(c['training_complete']).read_text());assert d['status']==t['status']=='passed' and d['exit_code']==0 and d['head']==t['head']==HEAD and t['global_step']==22667 and t['arm']==c['arm']
 assert t['train_gpus']==4
 control=Path(c['root'])/'setup'/ID/'a05-formal/jobs'/('train-'+c['arm']+'-a05')/'worker'
 assert Path(c['formal_completion'])==control/'completion.json' and Path(c['training_complete'])==control/'training-complete.json'
 expected={str(control/n) for n in ['completion.json','training-complete.json','checkpoint-inventory.json',c['arm']+'-training-verification.json','train-'+c['arm']+'-post-warmup-gate.json']}
 assert set(c['dependencies'])==expected
 guard=json.loads((control/('train-'+c['arm']+'-post-warmup-gate.json')).read_text());assert guard['status']=='passed' and guard['step']==880 and guard['window']==[681,880] and guard['median_window']==[700,880]
 inv=json.loads((control/'checkpoint-inventory.json').read_text());assert inv['status']=='passed' and inv['optimizer_return'] is False and [r['step'] for r in inv['checkpoints']]==STEPS
 verified=json.loads((control/(c['arm']+'-training-verification.json')).read_text());assert verified['status']=='passed' and verified['metrics_rows']==22667
 assert [r['step'] for r in c['checkpoints']]==STEPS
 for r in c['checkpoints']:
  manifest=s/r['manifest'];assert sha(manifest)==r['manifest_sha256'];m=json.loads(manifest.read_text());src=Path(c['root'])/'runs'/ID/c['arm']/'0.6b/s42/cosine'/('checkpoint-'+str(r['step']))
  assert m['checkpoint']==str(src) and len(m['files'])==len(FILES) and {x['name'] for x in m['files']}==FILES
  done=json.loads((src/'checkpoint_complete.json').read_text());assert done['global_step']==r['step'] and done['world_size']==4
