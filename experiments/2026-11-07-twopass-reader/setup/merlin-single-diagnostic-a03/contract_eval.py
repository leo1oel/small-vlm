"""Fixed approved profiles bound to completed SMA-65 formal training receipts."""
import hashlib,json,subprocess
from pathlib import Path
HEAD='16c9545e2cf2d8aaddb06c108df1efe47bf97608';ID='2026-11-07-twopass-reader';ARMS=['n-twopass','n-twopass-sep'];STEPS=[1000,2500,5000,10000]
FILES={'checkpoint_complete.json','config.json','generation_config.json','model.safetensors','processor_config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','trainer_state.json','chat_template.jinja'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def shape(c):
 assert c['arm'] in ARMS and c['profile']=='single-diagnostic'
 if c['profile']=='milestone':assert c['step'] in STEPS
 else:assert c['step']==22667
 path='single' if c['profile']=='single-diagnostic' else 'two_pass'
 parts={'final':['scores','captions'],'milestone':['milestone'],'single-diagnostic':[]}[c['profile']]
 assert c['self_distill_path']==path and c['parts']==parts
 assert (c['gpus'],c['cpus'],c['memory_mib'])==(1,8,128000)
 assert c['timeout_seconds']==(36000 if c['profile']=='final' else 18000)
 label=c['arm']+'-s42-'+('single' if path=='single' else 'twopass')
 if c['profile']=='milestone':label+='-'+str(c['step'])
 label+='-a03'
 assert Path(c['eval_dir'])==Path(c['root'])/'runs'/ID/'eval'/label
 return label

def validate_identity(c,s):
 s=Path(s);repo=Path(c['repo']);assert c['head']==HEAD and c['kind']=='posttrain-eval' and c['experiment']==ID and c['approval_id']==6709766084 and c['seed']==42
 shape(c)
 from diagnostic_protocol import config as protocol_config
 protocol_config(c,s)
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 assert sha(repo/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
 for n,h in c['sources'].items():assert sha(s/n)==h
 for n,h in c['code_sources'].items():assert sha(repo/n)==h
 for p,h in c['dependencies'].items():assert sha(p)==h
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
 cfg=json.loads((source/'config.json').read_text());expected={'self_distill':True,'self_distill_single_pass_ce':False,'self_distill_kl_weight':0.,'self_distill_two_pass_ce_weight':1.,'self_distill_teacher_norms':True,'self_distill_teacher_connector':True,'self_distill_second_pass_image_reader':c['arm']=='n-twopass-sep'}
 for k,v in expected.items():assert cfg[k]==v
