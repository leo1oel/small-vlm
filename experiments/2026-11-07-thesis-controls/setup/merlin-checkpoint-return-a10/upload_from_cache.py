"""Call the approved uploader with an isolated record root and verified local views."""
import json,sys
from pathlib import Path
from contract import HEAD,ID,STEPS,FILES,sha
def verify_return(d, cache, c):
 assert d['runner']=='seed' and d['experiment']==ID and d['run']==c['run_name']
 assert set(d['checkpoints'])=={'checkpoint-'+str(x) for x in STEPS}
 for step in STEPS:
  returned=d['checkpoints']['checkpoint-'+str(step)];assert returned['optimizer'] is False and set(returned['files'])==FILES
  assert len(cache[str(step)]['files'])==len(FILES) and {f['name'] for f in cache[str(step)]['files']}==FILES
  for f in cache[str(step)]['files']:
   got=returned['files'][f['name']];assert got['bytes']==f['bytes'] and got['sha256']==f['sha256']
   assert got['blob']=='yiming/small-vlm/runs/seed/'+ID+'/'+c['run_name']+'/checkpoint-'+str(step)+'/'+f['name']

def main():
 C=Path(sys.argv[1]);c=json.loads(C.read_text());W=Path(c['control'])/'worker';R=Path(c['repo']);sys.path.insert(0,str(R/'devtools'))
 from checkpoint_return import upload
 from fetch_azure_assets import container_from_env
 from ranged_copy import stamp
 cache=json.loads((W/'staged-checkpoints.json').read_text());record_root=W/'return-record';spec=record_root/'experiments'/ID/'README.md';spec.parent.mkdir(parents=True,exist_ok=False);spec.write_bytes((R/'experiments'/ID/'README.md').read_bytes())
 assert sha(spec)==c['code_sources']['experiments/'+ID+'/README.md']
 view=Path('/tmp/small-vlm-jobs')/('return-'+c['job_id']);view.mkdir(parents=True,exist_ok=False)
 for step in STEPS:
  ready=cache[str(step)];assert ready['status']=='passed' and ready['full_sha256_verified'];local=Path(ready['local_root']);dest=view/('checkpoint-'+str(step));dest.mkdir()
  assert {f['name'] for f in ready['files']}==FILES
  for f in ready['files']:
   p=local/f['name'];assert stamp(p)==f['local_stat'];(dest/f['name']).symlink_to(p)
 record=upload(container_from_env(),record_root,ID,c['run_name'],view,'seed')
 d=json.loads(record.read_text());verify_return(d,cache,c)
 result=dict(status='passed',head=HEAD,arm=c['arm'],steps=STEPS,optimizer=False,record=str(record),record_sha256=sha(record),source_manifests=c['checkpoints'],azure_verification='approved uploader verifies byte counts and full downloaded SHA; verified existing blobs follow its recorded SHA reuse protocol',files=sum(len(x['files']) for x in d['checkpoints'].values()))
 with (W/'return-validation.json').open('x') as out:json.dump(result,out,indent=2);out.write('\n')
 print(json.dumps(result))

if __name__=='__main__':main()
