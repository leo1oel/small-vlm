"""The three approved SMA66 formal arms after all complete smoke and anchor gates."""
import hashlib,json,re,subprocess
from pathlib import Path
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538'
ID='2026-11-07-thesis-controls'
ARMS=['n-twopass-rsep','n-reader-joint','n-none-twopass']
ANCHORS={'n-twopass':12.357720375061035,'n-reader-sep':3.469667911529541}
LOCK='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_checkpoint_config(arm,c):
 assert arm in ARMS
 if arm=='n-reader-joint':
  expected={'self_distill':False,'source_routed_attention_mode':'conditional_image_reader','source_conditional_separate_sources':True,'source_conditional_joint_mass':True,'vision_distill_transplant':True,'vision_distill_transplant_applied':True}
 else:
  separate=arm=='n-twopass-rsep'
  expected={'self_distill':True,'self_distill_single_pass_ce':False,'self_distill_kl_weight':0.,'self_distill_two_pass_ce_weight':1.,'self_distill_teacher_norms':True,'self_distill_teacher_connector':True,'self_distill_second_pass_image_reader':separate,'self_distill_second_pass_separate_sources':separate,'vision_distill_transplant':separate,'vision_distill_transplant_applied':separate}
  if not separate:expected['visual_expert_init_from_text']=True
 for k,v in expected.items():assert c.get(k,False if v is False else None)==v,'checkpoint option mismatch: '+k
 return expected
def validate_startup(arm,facts):
 throughput=[r for r in facts if r.get('kind')=='throughput'];assert throughput
 if arm!='n-reader-joint':
  teachers=[r for r in facts if r.get('kind')=='parameters' and r.get('component')=='self_distill_teacher']
  assert len(teachers)==1 and teachers[0]['state']=='trainable' and teachers[0]['count'].split()[0]==('60.9M' if arm=='n-twopass-rsep' else '2.2M')
  assert all(r['flex_applied'] for r in throughput)
  return {'teacher':teachers[0],'flex_attention':True}
 writers=[r for r in facts if r.get('kind')=='parameters' and r.get('component')=='visual_expert']
 assert len(writers)==1 and writers[0]['state']=='trainable' and re.search(r'\(100(?:\.0+)?% of ',writers[0]['count'])
 assert all(not r['flex_applied'] and r['source_reader_sdpa'] for r in throughput)
 return {'all_visual_experts_trainable':writers[0],'conditional_image_o_proj_in_visual_expert_group':True,'flex_attention':False,'source_reader_sdpa':True}
def validate_initial_anchors(c):
 expected={}
 for arm in ANCHORS:
  base=Path(c['root'])/'setup'/ID/'a01-anchors/jobs'/('anchor-'+arm+'-a01')/'worker'
  for name in ('completion.json','anchor-gate.json'):expected[str(base/name)]=(arm,name)
 assert set(c['anchor_dependencies'])==set(expected)
 for path,(arm,name) in expected.items():
  assert sha(path)==c['anchor_dependencies'][path]
  x=json.loads(Path(path).read_text());assert x['status']=='passed' and x['head']==HEAD
  if name=='completion.json':assert x['exit_code']==0 and x['phase']=='completed' and x['passed_arms']==[arm]
  else:
   assert x['arm']==arm and x['train_steps']==4 and x['train_gpus']==4
   anchor=x['anchor']['loss'];assert anchor['reference']==ANCHORS[arm] and anchor['tolerance']==1e-4
   assert abs(anchor['actual']-ANCHORS[arm])/abs(ANCHORS[arm])<=1e-4
def validate_release(c):
 import math
 path=Path(c['full_smoke_gate']);assert sha(path)==c['full_smoke_gate_sha256']
 gate=json.loads(path.read_text());assert gate['status']=='passed' and gate['head']==HEAD and gate['formal_allowed'] is True
 assert gate['seed']==42 and set(gate['arms'])==set(ARMS) and gate['failed_smokes']==[]
 expected={}
 root=Path(c['root'])/'setup'/ID
 for arm in ARMS:
  row=gate['arms'][arm];assert row['status']=='passed' and row['train_steps']==row['train_gpus']==4
  assert row['samples']==20 and row['judge_passes']==1 and row['judge_failed']==0
  assert row['self_distill_path']==('single' if arm=='n-reader-joint' else 'two_pass')
  assert math.isfinite(row['step1_loss']) and row['step1_loss']>0
  for setup,stem,names in [
      ('a02-training','smoke-'+arm+'-a02',['completion.json','training-gate.json',arm+'-training-verification.json']),
      ('a03-smoke-eval','smoke-eval-'+arm+'-a03',['completion.json','evaluation-validation.json','processor-validation.json']),
      ('a04-smoke-judge','judge-'+arm+'-a04',['completion.json','judge-validation.json'])]:
   for name in names:expected[str(root/setup/'jobs'/stem/'worker'/name)]=arm
 assert set(gate['public_receipt_sha256'])==set(expected)
 for name,arm in expected.items():
  assert sha(name)==gate['public_receipt_sha256'][name]
  report=json.loads(Path(name).read_text());assert report['status']=='passed'
  if Path(name).name=='completion.json':assert report['exit_code']==0 and report['head']==HEAD
  elif Path(name).name=='training-gate.json':
   assert report['arm']==arm and report['head']==HEAD and report['train_steps']==report['train_gpus']==4
   assert report['step1']['loss']==gate['arms'][arm]['step1_loss']
  elif Path(name).name=='evaluation-validation.json':
   assert report['samples']==report['caption_count']==20 and report['self_distill_path']==gate['arms'][arm]['self_distill_path']
  elif Path(name).name=='judge-validation.json':assert report['samples']==20 and report['passes']==1 and report['head']==HEAD
  elif Path(name).name=='processor-validation.json':assert report['original_parameters_equal'] is True
  else:assert report['metrics_rows']==4
 expected_anchor=dict(row={'loss':gate['arms'][c['arm']]['step1_loss']},keys=['loss'],tolerance=1e-4)
 assert c['step1_anchor']==expected_anchor
def validate_identity(c,s,require_gate=False):
 assert require_gate,'this package is only for formal training'
 validate_release(c)
 s=Path(s);assert c['head']==c['scientific_base']==HEAD and c['pr']==102 and c['experiment']==ID
 assert c['kind']=='train' and c['stage_role']=='formal-training' and c['arm'] in ARMS
 assert c['approval_id']==6718977979
 assert (c['gpus'],c['cpus'],c['memory_mib'])==(4,32,512000)
 assert c['seed']==42 and c['public_metrics']==c['tqdm_disable']==1 and c['timeout_seconds']==57500
 validate_initial_anchors(c)
 repo=Path(c['repo']);assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],text=True).strip()
 assert sha(repo/'uv.lock')==LOCK
 for n,h in c['sources'].items():assert sha(s/n)==h,'operational source changed'
 for n,h in c['code_sources'].items():assert sha(repo/n)==h,'approved source changed'
 assert sha(c['stage_completion'])==c['stage_completion_sha256']
 st=json.loads(Path(c['stage_completion']).read_text());assert st['status']=='passed' and st['exit_code']==0 and st['head']==c['stage_head']
 receipt=Path(c['shared_root'])/'completion.json';assert sha(receipt)==c['shared_receipt_sha256']
 shared=json.loads(receipt.read_text());assert shared['status']=='passed' and shared['full_sha256_verified'] is True
 assert shared['manifest_sha256']==sha(s/'all-inputs.json') and (shared['files'],shared['bytes'])==(15765,585613985799)
