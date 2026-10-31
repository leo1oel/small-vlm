"""Validate fixed remaining checkpoint units against the already approved original jobs."""
from pathlib import Path
from shard_ops import sha,read,stamp
from eval_ops import validate_checkpoint,HEADS,ARMS

def validate(c,setup,fresh=True):
 assert c['eval_commit']=='462646cc02d55dd03df0a5778a3f2dcc887c18af'
 assert c['head']==HEADS[c['pr']] and c['arm'] in ARMS[c['pr']]
 assert c['kind']=='eval-unit' and c['gpus']==1 and c['cpus']==8 and c['timeout_seconds']==8900
 assert c['part'] in ['milestone','coco-two-pass']
 if c['part']=='milestone':assert c['step'] in [1000,2500,5000,10000] and c['components']==['coco','recap','geometry','centroid']
 else:assert c['step']==22667 and c['arm']=='n-selfdistill' and c['components']==['coco']
 assert c['include_two_pass']==(c['pr']==82 and c['arm']=='n-selfdistill')
 for n,h in c['sources'].items():assert sha(setup/n)==h,'operational source changed'
 for k in ['training_completion','training_verification','stage_completion']:assert sha(c[k])==c[k+'_sha256']
 assert read(c['training_completion'])['status']=='passed' and read(c['training_verification'])['global_step']==22667
 assert sha(setup/c['checkpoint_identity'])==c['checkpoint_identity_sha256'] and read(setup/c['checkpoint_identity'])==c['checkpoint']
 assert c['checkpoints'][str(c['step'])]==c['checkpoint'];validate_checkpoint(c,c['step'])
 for name in ['input-manifest.json','benchmark-manifest.json']:assert sha(setup/name)==c[name.replace('-','_').replace('.json','_sha256')]
 assert any(x['job_id']==c['original_job'] and x['status']==7 for x in read(setup/'native-terminal.json')['jobs'])
 for previous in c['prior_attempts']:
  control=Path(previous['control']);completion=control/'worker/completion.json'
  if previous.get('completion_sha256'):
   assert sha(completion)==previous['completion_sha256']
   done=read(completion);assert done['status']=='failed' and done['phase']=='local-checkpoint' and done['error_class']=='TimeoutError' and done['head']==c['head']
  else:assert not control.exists(),'previous attempt now exists; reconcile'
  assert not Path(previous['output']).exists(),'previous output exists; reconcile'
 if fresh:
  assert not Path(c['output']).exists(),'existing unit; reconcile'
  for p in c['original_outputs']:assert not Path(p).exists(),'original output now exists; reconcile'
  if c['include_two_pass']:assert not Path(c['two_pass_output']).exists()
 return True
