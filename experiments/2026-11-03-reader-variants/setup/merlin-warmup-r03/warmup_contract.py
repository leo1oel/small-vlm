import hashlib,json
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_relaunch(c,setup):
 a=json.loads((setup/'owner-authorization.json').read_text())
 assert c['pr']==93 and c['arm'] in a['arms'] and c['reader_guard_warmup_steps']==a['reader_guard_warmup_steps']==680
 assert a['seed']==42 and a['from_scratch'] and a['nonfinite_from_step']==1
 assert sha(c['original_config'])==c['original_config_sha256']
 original=json.loads(Path(c['original_config']).read_text())
 for k,v in original.items():
  if k not in ['control','campaign_root','sources']:assert c[k]==v,('original setting changed',k)
 assert c['campaign_root']==original['campaign_root']+'-warmup-r03'
 assert c['control']==str(setup/'jobs'/('train-'+c['arm']+'-r03'))
 for name in ['prior_formal_completion','prior_formal_stop']:
  assert sha(c[name])==c[name+'_sha256']
 done=json.loads(Path(c['prior_formal_completion']).read_text());stop=json.loads(Path(c['prior_formal_stop']).read_text())
 assert done['head']==c['head'] and done['status']=='failed' and done['exit_code']==2
 assert stop['rule']=='reader-grad-spike' and stop['values']['step']==200
 return True
