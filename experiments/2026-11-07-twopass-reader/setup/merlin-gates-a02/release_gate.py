"""Accept both complete prescribed SMA-65 smokes; never submits a job."""
import datetime,json,sys
from pathlib import Path
# Arguments are the immutable GPU and CPU judge setup directories, then a new gate path.
setup,judge_setup,destination=map(Path,sys.argv[1:]);sys.path.insert(0,str(setup))
from contract import ARMS,HEAD,ANCHOR,sha,validate_identity,validate_checkpoint_config,validate_startup
from eval_gate import validate as validate_evaluation
from metric_guard import Guard,relative
bindings={}
def read(path,digest=None,lines=False):
 path=Path(path);h=sha(path)
 if digest:assert h==digest
 bindings[str(path)]=h
 return [json.loads(l) for l in path.read_text().splitlines() if l] if lines else json.loads(path.read_text())
smokes={};first={}
for arm in ARMS:
 config=setup/'configs'/('smoke-'+arm+'-a02.json');cfg=read(config);validate_identity(cfg,setup)
 control=Path(cfg['control']);W=control/'worker'
 submission=read(control/'submission.json');assert submission['config_sha256']==sha(config) and submission['head']==HEAD
 read(setup/'manifests'/(config.stem+'.yaml'),submission['manifest_sha256'])
 comp=read(W/'completion.json');assert comp['status']=='passed' and comp['exit_code']==0 and comp['head']==HEAD
 gate=read(W/'smoke-gate.json');assert gate['status']=='passed' and gate['head']==HEAD and gate['arm']==arm and gate['train_steps']==4 and gate['train_gpus']==4
 verify=read(W/(arm+'-training-verification.json'));assert verify['status']=='passed' and verify['metrics_rows']==4
 cp=Path(cfg['campaign_root'])/arm/'0.6b/s42/cosine-smoke/checkpoint-4';assert verify['checkpoint']==gate['training_checkpoint']==str(cp)
 state=read(cp/'trainer_state.json',verify['trainer_state_sha256']);saved=[r for r in state['log_history'] if 'loss' in r]
 assert saved==verify['rows'] and state['global_step']==4
 cpc=read(cp/'checkpoint_complete.json');assert cpc['global_step']==4 and cpc['world_size']==4
 validate_checkpoint_config(arm,read(cp/'config.json'));validate_startup(arm,verify['startup'])
 guard=Guard(101,arm,True,ANCHOR if arm==ARMS[0] else None)
 for row in saved:guard.update(row)
 first[arm]={k:saved[0][k] for k in ANCHOR['keys']}
 assert guard.anchor_result==verify['anchor']
 assert read(W/'config-load-validation.json')['status']=='passed' and read(W/'public-protocol-fixture.json')['status']=='passed'
 shared=read(W/'shared-input-verification.json');assert shared['status']=='passed' and shared['corpus_bytes_copied']==0 and shared['receipt_sha256']==cfg['shared_receipt_sha256']
 local=read(W/'checkpoint-local.json');assert local['status']=='passed' and local['full_sha256_verified'] is True and local['source']==str(cp) and local['local_root']==gate['evaluation']['checkpoint']
 read(W/'checkpoint-input.json',local['manifest_sha256'])
 evaluation=validate_evaluation(gate['evaluation'],read)
 jc=judge_setup/'configs'/('judge-'+arm+'-a02.json');jcfg=read(jc);assert jcfg['arm']==arm and jcfg['head']==HEAD and jcfg['passes']==1 and jcfg['limit']==20
 for p,h in jcfg['dependencies'].items():read(p,h)
 JW=Path(jcfg['control'])/'worker';js=read(Path(jcfg['control'])/'submission.json');assert js['config_sha256']==sha(jc)
 read(judge_setup/'manifests'/(jc.stem+'.yaml'),js['manifest_sha256'])
 done=read(JW/'completion.json');assert done['status']=='passed' and done['exit_code']==0 and done['head']==HEAD
 j=read(JW/'judge-validation.json');assert j['status']=='passed' and j['samples']==20 and j['passes']==1 and j['arm']==arm
 for f in j['files']:read(f['path'],f['sha256'],lines=f['path'].endswith('.jsonl'))
 assert j['captions_sha256']==sha(Path(evaluation['output_dir'])/'capeval-captions.json')
 smokes[arm]=dict(status='passed',native_job_id=submission['job_id'],judge_job_id=js['job_id'],step1=first[arm],evaluation=evaluation,judge=j)
anchor_p=relative(first[ARMS[0]],ANCHOR['row'],1e-4,ANCHOR['keys']);anchor_pr=relative(first[ARMS[1]],first[ARMS[0]],1e-4,ANCHOR['keys'])
g=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),head=HEAD,status='passed',formal_allowed=True,eligible_arms=ARMS,p_step1=first[ARMS[0]],anchors={'P_vs_Sown':anchor_p,'PR_vs_P':anchor_pr},smokes=smokes,bindings=[dict(path=p,sha256=h) for p,h in sorted(bindings.items())])
with destination.open('x') as f:json.dump(g,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(dict(status='passed',head=HEAD,eligible_arms=ARMS,formal_allowed=True,gate=str(destination),sha256=sha(destination))))
