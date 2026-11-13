"""Fixed approved profiles bound to completed SMA-66 formal training receipts."""
import hashlib,json,subprocess
from pathlib import Path
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538';ID='2026-11-07-thesis-controls';ARMS=['n-twopass-rsep','n-reader-joint','n-none-twopass'];STEPS=[1000,2500,5000,10000]
FILES={'checkpoint_complete.json','config.json','generation_config.json','model.safetensors','processor_config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','trainer_state.json','chat_template.jinja'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def shape(c):
 assert c['arm'] in ARMS and c['profile'] in ['final','milestone','single-diagnostic']
 if c['profile']=='milestone':assert c['step'] in STEPS
 else:assert c['step']==22667
 if c['profile']=='single-diagnostic':assert c['arm']!='n-reader-joint'
 path='single' if c['profile']=='single-diagnostic' or c['arm']=='n-reader-joint' else 'two_pass'
 parts={'final':['scores','captions'],'milestone':['milestone'],'single-diagnostic':[]}[c['profile']]
 assert c['self_distill_path']==path and c['parts']==parts
 assert (c['gpus'],c['cpus'],c['memory_mib'])==(1,8,128000)
 assert c['timeout_seconds']==(36000 if c['profile']=='final' else 18000)
 suffix='-single' if c['profile']=='single-diagnostic' else '-twopass' if path=='two_pass' else ''
 label=c['arm']+'-s42'+suffix
 if c['profile']=='milestone':label+='-'+str(c['step'])
 assert Path(c['eval_dir'])==Path(c['root'])/'runs'/ID/'eval'/label
 return label

def validate_identity(c,s):
 s=Path(s);repo=Path(c['repo']);assert c['head']==HEAD and c['kind']=='posttrain-eval' and c['experiment']==ID and c['approval_id']==6718977979 and c['seed']==42
 shape(c)
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 assert sha(repo/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(repo/n)==h
 for p,h in c['dependencies'].items():assert sha(p)==h
 control=Path(c['root'])/'setup'/ID/'a05-formal/jobs'/('train-'+c['arm']+'-a05')/'worker'
 assert Path(c['formal_completion'])==control/'completion.json' and Path(c['training_complete'])==control/'training-complete.json' and Path(c['checkpoint_inventory'])==control/'checkpoint-inventory.json'
 expected={control/name for name in ['completion.json','training-complete.json','checkpoint-inventory.json','train-'+c['arm']+'-post-warmup-gate.json',c['arm']+'-training-verification.json']}|{control.parent/'submission.json'}
 assert set(c['dependencies'])=={str(p) for p in expected}
 grad=json.loads((control/('train-'+c['arm']+'-post-warmup-gate.json')).read_text());assert grad['status']=='passed' and grad['step']==880 and grad['window']==[681,880] and grad['median_window']==[700,880]
 verified=json.loads((control/(c['arm']+'-training-verification.json')).read_text());assert verified['status']=='passed' and verified['metrics_rows']==22667
 done=json.loads(Path(c['formal_completion']).read_text());assert done['status']=='passed' and done['exit_code']==0 and done['head']==HEAD
 trained=json.loads(Path(c['training_complete']).read_text());assert trained['status']=='passed' and trained['global_step']==22667 and trained['train_gpus']==4 and trained['head']==HEAD and trained['arm']==c['arm']
 inv=json.loads(Path(c['checkpoint_inventory']).read_text());assert inv['status']=='passed' and inv['optimizer_return'] is False
 assert [r['step'] for r in inv['checkpoints']]==STEPS+[22667]
 manifest=s/c['checkpoint_manifest'];assert sha(manifest)==c['checkpoint_manifest_sha256'];cp=json.loads(manifest.read_text());source=Path(c['root'])/'runs'/ID/c['arm']/'0.6b/s42/cosine'/('checkpoint-'+str(c['step']))
 assert cp['checkpoint']==str(source) and {r['name'] for r in cp['files']}==FILES
 assert len(cp['files'])==len(FILES)
 from processor_contract import validate as validate_processor
 validate_processor(cp,source)
 row=next(r for r in inv['checkpoints'] if r['step']==c['step']);assert row['path']==str(source) and row['completion_sha256']==sha(source/'checkpoint_complete.json')
 complete=json.loads((source/'checkpoint_complete.json').read_text());assert complete['global_step']==c['step'] and complete['world_size']==4
 from formal_contract import validate_checkpoint_config
 validate_checkpoint_config(c['arm'],json.loads((source/'config.json').read_text()))
