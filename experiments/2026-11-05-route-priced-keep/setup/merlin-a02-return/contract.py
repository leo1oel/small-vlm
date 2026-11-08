import hashlib,json,subprocess
from pathlib import Path
HEAD='419d042f66a2e0538ebfd07ad592edc47855dee6';ID='2026-11-05-route-priced-keep';ARMS=['x-route-priced-l009', 'x-route-priced-l015', 'x-route-priced-l024', 'x-route-priced-l015-held'];STEPS=[1000,2500,5000,10000,22667]
FILES={'checkpoint_complete.json','config.json','generation_config.json','model.safetensors','processor_config.json','tokenizer.json','tokenizer_config.json','trainer_state.json','chat_template.jinja'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def validate(c,s):
 s=Path(s);repo=Path(c['repo']);assert c['head']==HEAD and c['experiment']==ID and c['approval_id']==6692692084 and c['kind']=='checkpoint-return' and c['arm'] in ARMS and c['optimizer'] is False and c['runner']=='seed'
 assert c['run_name']==c['arm']+'-s42' and c['steps']==STEPS and (c['gpus'],c['cpus'],c['memory_mib'],c['timeout_seconds'])==(0,4,64000,43200)
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD and not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(repo/n)==h
 for p,h in c['dependencies'].items():assert sha(p)==h
 d=json.loads(Path(c['formal_completion']).read_text());t=json.loads(Path(c['training_complete']).read_text());assert d['status']==t['status']=='passed' and d['exit_code']==0 and d['head']==t['head']==HEAD and t['global_step']==22667 and t['arm']==c['arm']
 assert [r['step'] for r in c['checkpoints']]==STEPS
 for r in c['checkpoints']:
  manifest=s/r['manifest'];assert sha(manifest)==r['manifest_sha256'];m=json.loads(manifest.read_text());src=Path(c['root'])/'runs'/ID/c['arm']/'0.6b/s42/cosine'/('checkpoint-'+str(r['step']))
  assert m['checkpoint']==str(src) and len(m['files'])==len(FILES) and {x['name'] for x in m['files']}==FILES
  done=json.loads((src/'checkpoint_complete.json').read_text());assert done['global_step']==r['step'] and done['world_size']==4
