from pathlib import Path
import subprocess,json,base64,hashlib,ast,datetime,math
R=Path('/Users/bytedance/Desktop/code/pr-51');E=R/'experiments/2026-10-14-p1a-n2-cross-wiring';D=E/'setup/evidence/smoke-gpu-s43-complete-a01';assert not D.exists()
obs=json.loads(Path('/tmp/small-vlm-smoke-observation-20261017T0125Z.json').read_text())
pins={x['attempt']:{'job_id':x['job_id'],'completion_sha256':x['completion.json']['sha256']} for x in obs['smokes'] if x['completion.json']['exists']}
assert set(pins)=={'smoke-gpu-n2a-s43-a01','smoke-gpu-n2b-s43-a01'}
code=r'''
from pathlib import Path
import subprocess,json,hashlib,base64,math,datetime
PINS=PAYLOAD
B=Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai');R=B/'small-vlm-seed';ID='2026-10-14-p1a-n2-cross-wiring';C=R/'setup'/ID/'a01';F=B/'small-vlm-launch-pr51-smoke-gpu-a01';HEAD='091441738e61470927f68e2e4891f2a6fe5d3429';CORE='579e71c75ebfce3601e2cf2353458844e201b165'
g=['git','-C',str(F)]
def frozen():
 assert subprocess.check_output(g+['rev-parse','HEAD'],text=True).strip()==HEAD
 assert not subprocess.check_output(g+['status','--porcelain','--untracked-files=all'],text=True).strip()
 subprocess.run(g+['diff','--exit-code','--quiet',CORE,'--','.',':!experiments',':!devtools/clusters/merlin.sh',':!docs/clusters/merlin.md'],check=True)
frozen();files={};results={}
def read(p):return json.loads(p.read_text())
def add(rel,p):
 assert '.private.' not in str(p) and p.is_file() and not p.is_symlink();st=p.stat();assert st.st_size<16*1024*1024
 b=p.read_bytes();assert (st.st_size,st.st_mtime_ns)==(p.stat().st_size,p.stat().st_mtime_ns)
 h=hashlib.sha256(b).hexdigest();files[rel]={'source':str(p),'bytes':len(b),'sha256':h,'mtime_ns':st.st_mtime_ns,'base64':base64.b64encode(b).decode()};return h
expectcoco=[x['key'] for x in read(R/'benchmarks/paper-heldout-20261002-coco-val1000/manifest.json')['samples'][:4]]
expectcap=[json.loads(s)['img_path'] for s in (R/'benchmarks/CAPEval/data/checklist.jsonl').read_text().splitlines() if s.strip()][:4]
for attempt,pin in PINS.items():
 w=C/attempt/'worker';h=add(attempt+'/worker/completion.json',w/'completion.json');assert h==pin['completion_sha256'];c=read(w/'completion.json')
 assert c['job_id']==pin['job_id'] and c['status']=='passed' and c['phase']=='completed' and c['exit_code']==0 and c['child_exit_code']==0 and c['launch_commit']==HEAD and c['approved_core']==CORE
 for n,h in c['artifact_sha256'].items():
  assert Path(n).name==n and '.private.' not in n;assert add(attempt+'/worker/'+n,w/n)==h
 arm=c['arm'];seed=c['seed'];assert seed==43
 t=read(w/'training-validation.json');v=read(w/'launch-smoke-gpu-evaluation.json');i=read(w/'inputs.json')
 assert t['status']==v['status']=='passed' and t['steps']==4 and t['schedule_horizon']==2000 and t['world_size']==1 and i['status']=='verified'
 for a in (t,v,c['outputs']):assert a['judge_pending'] is True and a['formal_allowed'] is False
 assert i['dataset_files']==2116 and i['no_dataset_download'] is True
 cp=Path(t['checkpoint']);assert str(cp)==c['outputs']['checkpoint'] and cp.name=='checkpoint-4'
 state=read(cp/'trainer_state.json');marker=read(cp/'checkpoint_complete.json');rows=[x for x in state['log_history'] if 'loss' in x]
 assert state['global_step']==marker['global_step']==4 and marker['world_size']==1 and state['max_steps']==2000
 assert [x['step'] for x in rows]==[1,2,3,4] and rows[-1]==t['last_row'] and marker==t['checkpoint_marker']
 assert all(isinstance(x[k],(int,float)) and math.isfinite(x[k]) for x in rows for k in ('loss','grad_norm'))
 precision=read(cp.parent/'precision-contract.json');assert precision==t['precision'] and precision['master_weights']=='fp32 parameters' and precision['compute']=='bf16 autocast' and set(precision['trainable_elements_by_dtype'])=={'torch.float32'}
 cpfiles={p.name:{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in cp.iterdir() if p.is_file()}
 for n in ('model.safetensors','optimizer.pt','scheduler.pt','trainer_state.json','config.json'):assert cpfiles[n]['bytes']>0
 assert any(n.startswith('rng_state') for n in cpfiles) and any(n.startswith('energon_state') for n in cpfiles)
 assert cpfiles['model.safetensors']['bytes']==t['checkpoint_model_bytes']
 for n in ('trainer_state.json','checkpoint_complete.json','config.json'):add(attempt+'/checkpoint-4/'+n,cp/n)
 add(attempt+'/train/precision-contract.json',cp.parent/'precision-contract.json')
 out=Path(c['outputs']['evaluation']);assert out==R/'runs'/(ID+'-launch-smoke-a01')/'eval'/f'{arm}-s{seed}'
 for p,h in v['output_sha256'].items():
  q=Path(p);rel=q.relative_to(out);assert '..' not in rel.parts and '.private.' not in str(rel);assert add(attempt+'/eval/'+str(rel),q)==h
 for n in ('checkpoint-sha256.txt',):add(attempt+'/eval/'+n,out/n)
 coco=read(out/'coco1000.json');captions=read(out/'capeval-captions.json');meta=read(out/'capeval-captions.metadata.json');prov=read(out/'capeval-captions.provenance.json')
 assert coco['checkpoint']==str(cp) and coco['sdpa_backend']=='math' and [x['key'] for x in coco['rows']]==expectcoco
 assert coco['checkpoint_config_sha256']==files[attempt+'/checkpoint-4/config.json']['sha256']
 assert all(x['target_tokens']>0 and all(math.isfinite(x[k+'_nll_sum']) for k in ('correct','shuffled','blank')) for x in coco['rows'])
 assert set(captions)==set(expectcap) and len(captions)==4 and all(isinstance(s,str) and s.strip() for s in captions.values())
 assert meta['num_images']==4 and meta['checkpoint']==str(cp) and meta['decoding']['max_new_tokens']==1024 and meta['decoding']['do_sample'] is False and meta['disabled_reader_layers']==[]
 assert prov['checkpoint']==str(cp) and prov['settings']=={'max_new_tokens':1024,'disabled_reader_layers':[]}
 hashtext=(out/'checkpoint-sha256.txt').read_text();assert t['checkpoint_model_sha256'] in hashtext
 results[attempt]={'job_id':pin['job_id'],'completion_sha256':pin['completion_sha256'],'ended_epoch':c['ended_epoch'],'arm':arm,'seed':seed,'training_rows':rows,'checkpoint':str(cp),'checkpoint_files':cpfiles,'checkpoint_model_sha256':t['checkpoint_model_sha256'],'model_hash_source':'original worker full-byte hash corroborated by original evaluation checkpoint-sha256.txt; no login model rehash','full_state_presence_verified':True,'full_state_bytes_hashed':False,'coco_rows':4,'caption_count':4,'judge_pending':True,'formal_allowed':False}
frozen();print(json.dumps({'files':files,'results':results,'source_head':HEAD,'source_core_clean':True,'at':datetime.datetime.now(datetime.timezone.utc).isoformat()},allow_nan=False))
'''.replace('PAYLOAD',repr(pins))
ast.parse(code)
r=subprocess.run(['ssh','63662','python3','-'],input=code,text=True,capture_output=True,timeout=150)
assert r.returncode==0,r.stderr[-1600:]
d=json.loads(r.stdout);D.mkdir(parents=True)
for rel,v in d['files'].items():
 b=base64.b64decode(v.pop('base64'));assert len(b)==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256'];p=D/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
d.update(status='passed',archive_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),repeated_training=0,repeated_gpu_evaluation=0,judge_submissions=0)
(D/'transfer-and-validation.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');(D/'native-observation.json').write_text(json.dumps(obs,indent=2)+'\n')
print(json.dumps({'status':'passed','files':len(d['files']),'stored_bytes':sum(x['bytes'] for x in d['files'].values()),'results':d['results']}))
