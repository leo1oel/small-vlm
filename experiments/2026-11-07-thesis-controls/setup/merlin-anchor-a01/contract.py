"""SMA66 anchor-only launcher contract. No formal or new-arm submission allowed."""
import hashlib,json,re,subprocess
from pathlib import Path
HEAD='9acf895ea5568ef2976b2d59b98e28cb93f0d538'
ID='2026-11-07-thesis-controls'
ARMS=['n-twopass','n-reader-sep']
ANCHORS={a:dict(row={'loss':loss},keys=['loss'],tolerance=1e-4) for a,loss in [('n-twopass',12.357720375061035),('n-reader-sep',3.469667911529541)]}
LOCK='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_checkpoint_config(arm,c):
 assert arm in ARMS
 if arm=='n-twopass':
  expected={'self_distill':True,'self_distill_single_pass_ce':False,'self_distill_kl_weight':0.,'self_distill_two_pass_ce_weight':1.,'self_distill_teacher_norms':True,'self_distill_teacher_connector':True,'self_distill_second_pass_image_reader':False,'self_distill_second_pass_separate_sources':False}
 else:expected={'self_distill':False,'source_routed_attention_mode':'conditional_image_reader','source_conditional_separate_sources':True,'source_conditional_joint_mass':False}
 for k,v in expected.items():assert c.get(k,False if v is False else None)==v,'checkpoint option mismatch: '+k
 return expected

def validate_startup(arm,facts):
 throughput=[r for r in facts if r.get('kind')=='throughput'];assert throughput
 if arm=='n-twopass':
  teachers=[r for r in facts if r.get('kind')=='parameters' and r.get('component')=='self_distill_teacher']
  assert len(teachers)==1 and teachers[0]['state']=='trainable' and teachers[0]['count'].split()[0]=='2.2M'
  assert all(r['flex_applied'] for r in throughput)
  return {'teacher':teachers[0],'flex_attention':True}
 writers=[r for r in facts if r.get('kind')=='parameters' and r.get('component')=='visual_expert']
 assert len(writers)==1 and writers[0]['state']=='trainable' and re.search(r'\(100(?:\.0+)?% of ',writers[0]['count'])
 assert all(not r['flex_applied'] and r['source_reader_sdpa'] for r in throughput)
 return {'all_visual_experts_trainable':writers[0],'conditional_image_o_proj_in_visual_expert_group':True,'flex_attention':False,'source_reader_sdpa':True}

def validate_identity(c,s,require_gate=False):
 assert not require_gate,'anchor package cannot submit a formal run'
 s=Path(s);assert c['head']==c['scientific_base']==HEAD and c['pr']==102 and c['experiment']==ID
 assert c['kind']=='smoke' and c['stage_role']=='anchor' and c['arm'] in ARMS
 assert c['step1_anchor']==ANCHORS[c['arm']] and c['approval_id']==6718977979
 assert (c['gpus'],c['cpus'],c['memory_mib'])==(4,32,512000)
 assert c['seed']==42 and c['public_metrics']==c['tqdm_disable']==1 and c['timeout_seconds']==21500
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
