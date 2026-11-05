"""Immutable native-worker adapter for the approved SMA-59/60/61 formal training.

Uses the explicitly approved opt-in full-precision metrics hook. Public
metrics are redacted at production; private files are never read. No scheduler
submission, retries, recurring monitoring or hidden arm/seed expansion here.
"""
import datetime, hashlib, json, math, os, selectors, shutil, signal, socket, subprocess, sys, time, traceback
from pathlib import Path
from metric_guard import Guard, GateFailure, parse_record, startup_record

os.umask(0o077)
sys.dont_write_bytecode = True
CONFIG=Path(sys.argv[1]); CFG=json.loads(CONFIG.read_text()); SETUP=CONFIG.parent.parent
REPO=Path(CFG['repo']); ROOT=Path(CFG['root']); CONTROL=Path(CFG['control']); WORK=CONTROL/'worker'
RUNTIME=Path('/tmp/small-vlm-seed-runtime'); PYTHON=RUNTIME/'venvs/small-vlm/bin/python'
phase='identity'; active=None; child_exit=None; started=time.monotonic(); deadline=started+CFG['timeout_seconds']-120

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,d):
    with Path(p).open('x') as f:
        json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def append(p,d):
    with Path(p).open('a') as f:f.write(json.dumps(d,allow_nan=False)+'\n');f.flush()
def freeze():
    from warmup_contract import validate_relaunch
    validate_relaunch(CFG,SETUP)
    assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==CFG['head']
    assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip()
    assert sha(REPO/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for f,d in CFG['sources'].items():assert sha(SETUP/f)==d,'operational source changed'
    for f,d in CFG['code_sources'].items():assert sha(REPO/f)==d,'approved code source changed'
    previous=Path(CFG['previous_completion']);assert sha(previous)==CFG['previous_completion_sha256']
    prior=json.loads(previous.read_text());assert prior['status']=='failed' and prior['exit_code']==2 and prior['head']==CFG['scientific_base']
def stop_check():
    if any(p.exists() for p in [ROOT/'setup/STOP',SETUP/'STOP',CONTROL/'STOP']):raise RuntimeError('operator STOP')
    if time.monotonic()>deadline:raise TimeoutError('worker deadline')
def terminate():
    if active and active.poll() is None:
        os.killpg(active.pid,signal.SIGTERM)
        try:active.wait(20)
        except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait(10)
def interrupted(sig,_frame):terminate();raise SystemExit(128+sig)

def run(label,command,timeout,extra_env=None,public=False,guard=None):
    global phase,active,child_exit
    stop_check();phase=label;child_exit=None; facts=[]
    append(WORK/'phases.jsonl',dict(at=now(),phase=label,event='start'))
    with (WORK/(label+('.log' if public else '.private.log'))).open('xb') as raw:
        active=subprocess.Popen(command,cwd=REPO,env=dict(os.environ,**(extra_env or {})),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
        selector=selectors.DefaultSelector();selector.register(active.stdout,selectors.EVENT_READ)
        pending=b'';until=min(deadline,time.monotonic()+timeout)
        def consume(line):
            if guard is None:return
            text=line.decode('utf-8',errors='replace')
            row=parse_record(text)
            if row is not None:
                try:row=guard.update(row)
                except GateFailure as e:
                    write(WORK/(label+'-stop.json'),dict(at=now(),status='failed',rule=e.rule,values=e.values));raise
                append(WORK/(label+'-metrics.jsonl'),dict(at=now(),**row))
                if row['step']==880 and guard.reader_check_result is not None:
                    write(WORK/(label+'-post-warmup-gate.json'),dict(at=now(),**guard.reader_check_result))
                if len(guard.rows)==1:
                    write(WORK/(label+'-step1.json'),dict(row=row,anchor=guard.anchor_result))
            fact=startup_record(text)
            if fact and fact not in facts:
                facts.append(fact);append(WORK/(label+'-startup.jsonl'),fact)
            if 'RouteBlindError:' in text:raise GateFailure('RouteBlindError')
        try:
            while selector.get_map():
                stop_check()
                if time.monotonic()>until:raise TimeoutError(label)
                for key,_ in selector.select(timeout=1):
                    chunk=os.read(key.fileobj.fileno(),65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        if pending:consume(pending);pending=b''
                        continue
                    raw.write(chunk);raw.flush();pending+=chunk
                    while b'\n' in pending:
                        line,pending=pending.split(b'\n',1);consume(line)
                    if len(pending)>1048576:raise GateFailure('oversized-child-line')
            child_exit=active.wait(timeout=20)
        finally:selector.close();terminate()
    append(WORK/'phases.jsonl',dict(at=now(),phase=label,event='exit',exit_code=child_exit))
    if child_exit!=0:raise GateFailure('child-exit',exit_code=child_exit,phase=label)
    return facts

def finite(x):
    if isinstance(x,float):assert math.isfinite(x)
    elif isinstance(x,dict):
        for v in x.values():finite(v)
    elif isinstance(x,list):
        for v in x:finite(v)

def anchor_for(arm,rows):
    baseline=json.loads((SETUP/'anchors.json').read_text())
    if CFG['pr']==89:return dict(row=baseline['n-selfdistill']['step1'],tolerance=1e-4,keys=['loss','caption_single_ce','caption_two_pass_ce','caption_self_distill_kl'])
    if CFG['pr']==93:
        if arm=='n-reader-sep':return None
        if arm=='n-reader-text-kv':return None  # Cross-job pair gate, checked before formal submission.
        return dict(row=baseline['n-dist']['step1'],tolerance=1e-4 if arm=='n-reader-kv-copy' else 1e-3,keys=['loss'])
    if arm=='x-dist':return dict(row=baseline['x-dist']['step1'],tolerance=1e-4,keys=['loss'])
    return None  # Cross-job five-arm anchor is checked before formal submission.

def verify_training(out,arm,guard,facts):
    cp=out/'checkpoint-22667';state=json.loads((cp/'trainer_state.json').read_text());complete=json.loads((cp/'checkpoint_complete.json').read_text())
    assert state['global_step']==complete['global_step']==22667 and complete['world_size']==4
    rows=[r for r in state['log_history'] if 'loss' in r];assert [r['step'] for r in rows]==list(range(1,22668))
    finite(rows);assert len(guard.rows)==22667,'public metric stream incomplete'
    for stream,saved in zip(guard.rows,rows):
        assert all(abs(stream[k]-saved[k])<=1e-6*max(abs(saved[k]),1) for k in stream if k in saved),'stream/checkpoint disagree'
    plan=json.loads(next(out.glob('campaign-plan-*.json')).read_text())
    assert (plan['world'],plan['nproc'],plan['grad_accum'],plan['token_budget'],plan['seed'],plan['max_steps'],plan['segment_steps'])==(4,4,2,8000,42,22667,None)
    assert plan['throughput']=='default' and plan['mode']=='full'
    pc=json.loads((out/'precision-contract.json').read_text());assert pc['master_weights']=='fp32 parameters' and pc['compute']=='bf16 autocast'
    assert set(pc['trainable_elements_by_dtype'])=={'torch.float32'}
    params={r['component']:r for r in facts if r['kind']=='parameters'}
    model_cfg=json.loads((cp/'config.json').read_text())
    if CFG['pr']==89:
        assert params['self_distill_teacher']['state']=='trainable'
        assert any(r['kind']=='optimizer' and r['group']=='model' and r['lr']==2e-5 for r in facts)
    if CFG['pr']==93:
        special=arm in ['n-reader-kv-copy','n-reader-gains'];component='separate_image_reader' if special else 'visual_expert'
        assert params[component]['state']=='trainable'
        throughput=[r for r in facts if r['kind']=='throughput'];assert throughput
        assert all(r['flex_applied']==special and (special or r['source_reader_sdpa']) for r in throughput)
        if arm=='n-reader-gains':
            assert params[component]['count']=='448 (100.0% of 448)'
            assert model_cfg['separate_image_reader_lr_multiplier']==10
        else:assert model_cfg.get('separate_image_reader_lr_multiplier',1)==1
    if CFG['pr']==94 and arm!='x-dist':
        expected={'x-route-anneal':(0,False,False),'x-route-floor':(.05,False,False),'x-route-straight':(.05,True,False),'x-route-straight-keys':(.05,True,True),'x-route-priced':(0,False,False)}[arm]
        assert tuple(model_cfg['image_depth_router_'+k] for k in ['grad_floor','straight_through','soft_keys'])==expected
        prices=model_cfg['image_depth_router_penalty_layer_weights']
        expected_prices=[.018,.012,.006,1,1,1,1,1,1,1,.299,.082,1,1,1,1,1,1,1,.208,.042,.07,.062,.085,.068,.029,.043,.018]
        assert prices==(expected_prices if arm=='x-route-priced' else [])
    write(WORK/(arm+'-training-verification.json'),dict(status='passed',checkpoint=str(cp),rows=[rows[0],rows[-1]],metrics_rows=len(rows),trainer_state_sha256=sha(cp/'trainer_state.json'),plan=plan,precision=pc,startup=facts,anchor=guard.anchor_result))
    checkpoints=[]
    for step in [1000,2500,5000,10000,22667]:
        milestone=out/f'checkpoint-{step}'
        receipt=json.loads((milestone/'checkpoint_complete.json').read_text())
        assert receipt['global_step']==step and receipt['world_size']==4
        assert (milestone/'model.safetensors').is_file() and (milestone/'config.json').is_file()
        checkpoints.append(dict(step=step,path=str(milestone),completion_sha256=sha(milestone/'checkpoint_complete.json')))
    write(WORK/'checkpoint-inventory.json',dict(status='passed',checkpoints=checkpoints,optimizer_return=False))
    return cp,rows[0]

def score_check(path,cp,mode='single',router=False):
    d=json.loads(path.read_text());finite(d)
    assert d['checkpoint']==str(cp.resolve()) and d['sdpa_backend']=='math' and d['self_distill_path']==mode
    assert len(d['rows'])==len({r['key'] for r in d['rows']})==20
    if router:
        keep=d['image_depth_router']['keep_fraction_per_layer'];assert len(keep)==28 and all(abs(k-1)<1e-6 for k in keep)
    return dict(output=str(path),sha256=sha(path),nll=d['aggregate']['caption_token_weighted_nll'][0])

def eval_arm(arm,cp):
    ev=Path(CFG['campaign_root'])/'eval';ev.mkdir(exist_ok=True,parents=True)
    device=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    env=dict(CUDA_VISIBLE_DEVICES=device,LIMIT='20',ALLOW_UNVERIFIED_OVERLAP='1',EVAL_DIR=os.environ['VLM_COCO1000'])
    scores=[]
    if CFG['pr']==93:
        dest=ev/arm;assert not dest.exists()
        run('eval-'+arm,['bash',str(REPO/'devtools/eval_precision_control.slurm'),str(cp),str(dest)],1800,dict(env,MAX_NEW_TOKENS='64'))
        scores.append(score_check(dest/'coco1000.json',cp))
        captions=json.loads((dest/'capeval-captions.json').read_text());meta=json.loads((dest/'capeval-captions.metadata.json').read_text())
        assert len(captions)==20 and all(isinstance(s,str) and s.strip() for s in captions.values())
        assert meta['num_images']==20 and meta['decoding']['max_new_tokens']==64 and meta['checkpoint']==str(cp.resolve())
        scores.append(dict(output=str(dest/'capeval-captions.json'),sha256=sha(dest/'capeval-captions.json'),caption_count=20,max_new_tokens=64))
    else:
        for mode in (['two_pass','single'] if CFG['pr']==89 else ['single']):
            output=ev/(arm+'-'+mode+'.json');assert not output.exists()
            run('coco-'+arm+'-'+mode,['bash',str(REPO/'devtools/paper_heldout_eval.slurm')],1800,dict(env,CHECKPOINT=str(cp),OUTPUT=str(output),SELF_DISTILL_PATH=mode))
            scores.append(dict(path=mode,**score_check(output,cp,mode,CFG['pr']==94)))
        if CFG['pr']==89:assert scores[0]['nll']!=scores[1]['nll']
    return scores

def probes(checkpoints,arm):
    # The reference model is hashed here on the actual GPU worker, not the login node.
    old=Path(CFG['xdist_checkpoint'])
    results=[];device=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    cases=[]
    if arm=='x-dist':
        assert sha(old/'model.safetensors')==CFG['xdist_model_sha256']
        cases=[('x-dist',old,True)]
    elif arm=='x-route-priced':cases=[('x-route-priced',checkpoints['x-route-priced'],False)]
    for name,cp,curve in cases:
        output=Path(CFG['campaign_root'])/'probe'/(name+'.json');assert not output.exists()
        run('probe-'+name,['bash',str(REPO/'devtools/image_router_probe.slurm')],1800,dict(CUDA_VISIBLE_DEVICES=device,CHECKPOINT=str(cp),EVAL_DIR=os.environ['VLM_COCO1000'],OUTPUT=str(output),LIMIT='5',STATIC_CURVE='1' if curve else '0'))
        d=json.loads(output.read_text());finite(d)
        assert d['checkpoint']==str(cp.resolve()) and d['layers']==28 and len(d['skip'])==28 and len(d['per_image'])==5 and d['sdpa_backend']=='math'
        assert len(d['keep_fraction_per_layer'])==28 and all(abs(x-1)<1e-6 for x in d['keep_fraction_per_layer'])
        if curve:
            assert d['pass_through_router'] is True and len(d['static_curve'])==28
            reference=REPO/'experiments/2026-10-24-route-selfdistill/results/x-dist-s42/coco1000.json.gz'
            command=[str(PYTHON),str(SETUP/'probe_anchor.py'),str(output),str(reference),str(WORK/'probe-anchor.json')]
            run('probe-anchor',command,120,public=True)
        results.append(dict(output=str(output),sha256=sha(output)))
    return results

signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
WORK.mkdir();exit_code=2;error_class=None;failures={};passed={}
try:
    freeze();assert CFG['kind']=='train' and CFG['pr'] in [89,93,94]
    gate_path=Path(CFG['smoke_gate']);assert sha(gate_path)==CFG['smoke_gate_sha256']
    gate=json.loads(gate_path.read_text());assert gate['head']==CFG['head'] and gate['formal_allowed'] and CFG['arm'] in gate['eligible_arms']
    for item in gate['bindings']:assert sha(item['path'])==item['sha256']
    for _ in range(60):
        if (CONTROL/'submission.json').exists():break
        time.sleep(2)
    submission=json.loads((CONTROL/'submission.json').read_text());assert submission['config_sha256']==sha(CONFIG)
    job=submission['job_id'];write(WORK/'start.json',dict(at=now(),job_id=job,host=socket.gethostname(),head=CFG['head'],kind='train',config_sha256=sha(CONFIG)))
    for key in ['SLURM_JOB_NUM_NODES','SLURM_NNODES','SLURM_GPUS_ON_NODE','SLURM_GPUS_PER_NODE','WORLD_SIZE','RANK','LOCAL_RANK','VLM_SEGMENT_STEPS','VLM_SEGMENT_END_STEP','VLM_STOP_AT']:
        os.environ.pop(key,None)
    cuda=RUNTIME/'cuda13/usr/local/cuda-13.0'
    os.environ.update(REPO=str(REPO),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_EXPERIMENT=CFG['experiment'],VLM_SCRATCH=str(ROOT),VLM_RUNS_ROOT=str(ROOT/'runs'),VLM_RUNTIME_ROOT=str(RUNTIME),VLM_RUNTIME_ARCHIVE=str(ROOT/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_VENV=str(PYTHON.parent.parent),VLM_SMOKE_DIR=str(WORK),VLM_WORKER_DIR=str(WORK),VLM_JOB_ID=job,SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK='32',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(REPO/'src')+':'+str(REPO/'devtools'),VLM_CUDA_HOME=str(cuda),VLM_CUDA_COMPAT_DIR=str(cuda/'compat'),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),VLM_LOCAL_CACHE='/tmp',MSC_CACHE_DIR='/tmp/small-vlm-jobs/job-'+job+'/msc-cache',VLM_OP=str(ROOT/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(ROOT/'private/runners-token'),VLM_WANDB_MODE='offline',WANDB_MODE='offline',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',AUTO_REQUEUE='0',RETURN_CHECKPOINTS='0',VLM_PUBLIC_TRAIN_METRICS='1',COLUMNS='4096',NO_COLOR='1',TERM='dumb',TQDM_DISABLE='1')
    os.environ['PATH']=str(PYTHON.parent)+':'+str(RUNTIME/'bin')+':'+str(cuda/'bin')+':'+os.environ['PATH']
    os.environ['LD_LIBRARY_PATH']=str(cuda/'compat')+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    sys.path.insert(0,str(REPO/'devtools'));from worker_preflight import DirLock
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
        run('runtime',['/usr/bin/python3',str(SETUP/'runtime_stage.py')],1800,public=True)
        local=Path('/tmp/small-vlm-inputs')/sha(SETUP/'models-eval-inputs.json')
        run('models-eval-cache',['/usr/bin/python3',str(SETUP/'cache_stage.py'),str(SETUP/'models-eval-inputs.json'),str(local),str(WORK/'models-cache.json')],1800,public=True)
    os.environ['PREFLIGHT_OUT']=str(WORK/'worker-preflight.json')
    run('worker-preflight',['bash',str(REPO/'devtools/worker_preflight.slurm')],180,public=True)
    run('hardware',[str(PYTHON),str(SETUP/'hardware.py'),'4',str(WORK/'hardware.json')],180,public=True)
    from shared_cache import verify as verify_shared
    stage=Path(CFG['stage_completion']);assert sha(stage)==CFG['stage_completion_sha256']
    st=json.loads(stage.read_text());assert st['status']=='passed' and st['exit_code']==0 and st['head']==CFG['stage_head']
    shared=Path(CFG['shared_root']);verified=verify_shared(SETUP/'all-inputs.json',shared,CFG['shared_receipt_sha256'],CFG['shared_mount'])
    verified['local_free_bytes']=shutil.disk_usage(local).free;write(WORK/'shared-input-verification.json',verified)
    os.environ.update(VLM_HF_HOME=str(local/'hf'),VLM_CHECKPOINTS=str(local/'checkpoints'),VLM_BENCHMARKS=str(local/'benchmarks'),VLM_COCO1000=str(local/'benchmarks/paper-heldout-20261002-coco-val1000'),VLM_DATASETS=str(shared/'datasets'),VLM_RECAP_WDS=str(shared/'datasets/encoder-recap-clean-v1'),VLM_IMAGENET=str(shared/'datasets/imagenet'))
    fixture=Guard(93,'public-protocol-fixture',True)
    run('public-protocol-fixture',[str(PYTHON),str(SETUP/'protocol_fixture.py')],180,public=True,guard=fixture)
    assert len(fixture.rows)==4 and all(r['loss']==11.713272094726562 for r in fixture.rows)
    write(WORK/'public-protocol-fixture.json',dict(status='passed',synthetic_cpu_fixture=True,rows=4,model_or_optimizer_steps=0,tqdm_disable=1))
    arm=CFG['arm'];anchor=CFG['step1_anchor']
    out=Path(CFG['campaign_root'])/arm/'0.6b/s42/cosine';assert not out.exists(),'fresh formal arm output required'
    guard=Guard(CFG['pr'],arm,False,anchor,reader_guard_shift=CFG['reader_guard_warmup_steps'])
    args=[arm,'--size','0.6b','--seed','42','--mode','full','--root',CFG['campaign_root']]
    facts=run('train-'+arm,['bash',str(REPO/'devtools/train_campaign.slurm'),*args],43200,dict(VLM_ARM=arm+'-s42'),guard=guard)
    cp,row=verify_training(out,arm,guard,facts)
    passed[arm]=dict(checkpoint=str(cp),step1=row)
    write(WORK/'training-complete.json',dict(at=now(),status='passed',head=CFG['head'],arm=arm,final_checkpoint=str(cp),global_step=22667,train_gpus=4,smoke_gate_sha256=CFG['smoke_gate_sha256'],scientific_acceptance=False))
    freeze();phase='completed';exit_code=0
except BaseException as e:
    error_class=type(e).__name__
    write(WORK/'error-public.json',dict(at=now(),phase=phase,error_class=error_class,rule=getattr(e,'rule',None),values=getattr(e,'values',{}),frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)]))
finally:
    terminate();write(WORK/'completion.json',dict(at=now(),status='passed' if exit_code==0 else 'failed',phase=phase,exit_code=exit_code,child_exit_code=child_exit,error_class=error_class,head=CFG['head'],elapsed_seconds=time.monotonic()-started,passed_arms=list(passed),failed_arms=list(failures)))
raise SystemExit(exit_code)
