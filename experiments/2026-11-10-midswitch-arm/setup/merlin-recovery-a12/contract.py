HEAD='15b043a2c4a936b1ca3f25e2a4040485caf46239'
ID='2026-11-10-midswitch-arm'
ARMS=['n-midswitch']
PR=114
APPROVAL=6790814011
LOCK='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
import hashlib,json,re,subprocess
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def validate_checkpoint_config(arm,c):
 assert arm in ARMS
 expected={'vision_distill_transplant':True,'vision_distill_transplant_applied':True}
 if arm=='n-midswitch':expected.update(self_distill=False,visual_expert_layers=list(range(14)))
 else:
  expected.update(self_distill=True,self_distill_single_pass_ce=False,self_distill_kl_weight=0.,self_distill_two_pass_ce_weight=1.,self_distill_teacher_norms=True,self_distill_teacher_connector=True,self_distill_second_pass_image_reader=False,self_distill_second_pass_text_image_cut_layers=(0 if arm=='n-twopass' else 14),self_distill_second_pass_image_insert_layer=(14 if arm=='n-twopass-insert14' else 0))
 for k,v in expected.items():assert c.get(k,False if v is False else None)==v,'checkpoint option mismatch: '+k
 return expected

def validate_startup(arm,facts):
 assert arm in ARMS
 assert any(r['kind']=='throughput' for r in facts)
 visual=[r for r in facts if r.get('component')=='visual_expert' and r.get('kind')=='parameters']
 assert len(visual)==1 and visual[0]['state']=='trainable' and re.search(r'\(100(?:\.0+)?% of ',visual[0]['count'])
 if arm!='n-midswitch':
  teacher=[r for r in facts if r.get('component')=='self_distill_teacher' and r.get('kind')=='parameters']
  assert len(teacher)==1 and teacher[0]['state']=='trainable' and teacher[0]['count'].startswith('2.2M ')
 return {'visual':visual,'parameter_groups_verified':True}

def validate_identity(c,s,require_gate=False):
 s=Path(s)
 assert c['head']==c['scientific_base']==HEAD and c['experiment']==ID and c['pr']==PR and c['approval_id']==APPROVAL
 assert c['kind'] in ('smoke','train') and c['seed']==42 and c['arm'] in ARMS
 assert (c['gpus'],c['cpus'],c['memory_mib'])==(4,32,512000)
 assert c['timeout_seconds']==57500 and c['public_metrics']==c['tqdm_disable']==1
 if c['kind']=='smoke':
  assert not require_gate and c['stage_role']=='smoke-batch' and c['smoke_arms']==ARMS
  expected={'n-twopass':{'row':{'loss':12.357720375061035},'keys':['loss'],'tolerance':1e-4}} if PR==115 else {}
  assert c['anchors']==expected
 else:
  assert require_gate and c['stage_role']=='formal-training' and c['arm']!='n-twopass'
  if c.get('launch_authorization')=='owner-direct-formal-20261113':
   authorization=s/'owner-direct-launch.json';assert sha(authorization)==c['launch_authorization_sha256']
   owner=json.loads(authorization.read_text())
   assert owner['authority']=='explicit-owner-conversation-instruction' and owner['status']=='owner-authorized-direct-formal-start'
   assert owner['owner_instructions']==['删掉这个清单吧 不要设置黑名单','这两个都开始正式训练吧']
   assert owner['head']==HEAD and owner['seed']==42 and owner['train_gpus']==4 and owner['formal_steps']==22667
   assert c['arm'] in owner['arms'] and set(owner['arms'])==set(ARMS)-{'n-twopass'}
   assert c['anchors']=={a:v for a,v in owner['anchors'].items() if a==c['arm']}
   assert PR==114 and owner['recovery_instruction']=='这个修复一下继续 68和66都修复'
   assert owner['recovery_policy_sha256']==sha(s/'recovery-policy.json')
   assert c['anchors']['n-midswitch']['mode']=='diagnostic'
   assert c['anchors']['n-midswitch']['first_batch']=={'num_input_tokens_seen':35202,'samples_seen':60}
   assert c['campaign_root']==str(Path(c['root'])/'runs'/(ID+'-recovery-a12'))
  else:
   path=Path(c['smoke_gate']);assert sha(path)==c['smoke_gate_sha256']
   gate=json.loads(path.read_text());assert gate['head']==HEAD and gate['status']=='passed' and gate['formal_allowed']
   assert gate['seed']==42 and gate['train_gpus']==gate['train_steps']==4 and set(gate['arms'])==set(ARMS)
   for a in ARMS:
    x=gate['arms'][a];assert x['status']=='passed'
    if a!='n-twopass':assert x['evaluation']['status']=='passed' and x['judge_passes']==1 and x['judge_failed']==0
   assert c['anchors']=={c['arm']:{'row':{'loss':gate['arms'][c['arm']]['step1']['loss']},'keys':['loss'],'tolerance':1e-4}}
 repo=Path(c['repo'])
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 assert sha(repo/'uv.lock')==LOCK
 for name,digest in c['code_sources'].items():assert sha(repo/name)==digest,'approved code changed: '+name
 for name,digest in c['sources'].items():assert sha(s/name)==digest,'operational source changed: '+name
 assert sha(c['stage_completion'])==c['stage_completion_sha256']
 receipt=Path(c['shared_root'])/'completion.json'
 assert sha(receipt)==c['shared_receipt_sha256']
 ready=json.loads(receipt.read_text());assert ready['status']=='passed' and ready['full_sha256_verified'] is True
 assert ready['manifest_sha256']==sha(s/'all-inputs.json') and ready['files']==15765 and ready['bytes']==585613985799
 stage1=next(f for f in json.loads((s/'all-inputs.json').read_text())['files'] if f['relative']=='checkpoints/campaign-siglip2-naflex-imagenet-10ep-arm-e-attn-copy/checkpoint-12520/model.safetensors')
 assert stage1['sha256']=='ba1b52de6da1da86579bd18886d5c2f44a435e4ade37c0f83bde449326446fc0'
