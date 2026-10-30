"""Sync only the nine completed experiment runs using the approved W&B module."""
import json,os,sys,traceback
from pathlib import Path
from shard_ops import read,write,sha
from return_ops import validate

def main(config):
 config=Path(config);setup=config.parent.parent;c=read(config);w=Path(c['control'])/'worker';validate(c,setup)
 sys.path.insert(0,str(Path(c['repo'])/'devtools'));import op_secrets,wandb_runs
 os.environ.pop('WANDB_API_KEY',None)
 assert op_secrets.load_secrets(['WANDB_API_KEY'])==['WANDB_API_KEY']
 os.environ.update(WANDB_MODE='online',WANDB_ENTITY=wandb_runs.ENTITY,WANDB_PROJECT=wandb_runs.PROJECT)
 uploader=wandb_runs.Uploader.from_env();urls={}
 for run in c['runs']:
  paths=wandb_runs.find_offline_runs(Path(run['source']));assert len(paths)==1
  original=run['offline'];assert str(paths[0])==original['path']
  for data in original['data']:
   p=paths[0]/data['name'];assert p.stat().st_size==data['bytes'] and p.stat().st_mtime_ns==data['mtime_ns']
  r=wandb_runs.read_offline_run(paths[0]);assert not r.active()
  if not uploader.exists(r.run_id):uploader.sync(r)
  label=run['run'];name=c['experiment']+'/'+label
  uploader.annotate(r.run_id,name,c['experiment'],['runner:seed','cluster:merlin'],{'vlm/experiment':c['experiment'],'vlm/arm':label,'vlm/cluster':'merlin','vlm/runner':'seed','vlm/git_commit':c['head']})
  api=uploader.api.run(f'{uploader.entity}/{uploader.project}/{r.run_id}')
  assert api.name==name and api.group==c['experiment']
  urls[label]=wandb_runs.run_url(r.run_id)
  write(w/('wandb-'+label+'.json'),{'status':'passed','url':urls[label],'head':c['head'],'run_id':r.run_id})
 write(w/'wandb-gate.json',{'status':'passed','head':c['head'],'runs':urls})
if __name__=='__main__':
 try:main(sys.argv[1])
 except BaseException as e:
  c=read(sys.argv[1]);write(Path(c['control'])/'worker/wandb-error-public.json',{'status':'failed','error_class':type(e).__name__,'http_status':getattr(e,'status_code',None),'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]})
  # Preserve checkpoint delivery even if a separate W&B service is unavailable.
