"""Immutable native-worker adapter for the approved SMA-66 smoke and formal training.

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
    assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==CFG['head']
    assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip()
    assert sha(REPO/'uv.lock')=='47ff0edbb50daa66a22acdee78d6277319700a2b5bf7734b63512d870b9d7560'
    for f,d in CFG['sources'].items():assert sha(SETUP/f)==d,'operational source changed'
    for f,d in CFG['code_sources'].items():assert sha(REPO/f)==d,'approved code source changed'
    from contract import validate_identity
    validate_identity(CFG, SETUP, require_gate=CFG['kind']=='train')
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
                append(WORK/(label+'-observed-metrics.jsonl'),dict(at=now(),metrics={k:(v if math.isfinite(v) else str(v)) for k,v in row.items()},nonfinite_fields=[k for k,v in row.items() if not math.isfinite(v)]))
                try:row=guard.update(row)
                except GateFailure as e:
                    write(WORK/(label+'-stop.json'),dict(at=now(),status='failed',rule=e.rule,values=e.values));raise
                append(WORK/(label+'-metrics.jsonl'),dict(at=now(),**row))
                if CFG['kind']=='train' and row['step']==880 and guard.reader_check_result is not None:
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

def verify_training(out, arm, guard, facts):
    from contract import validate_checkpoint_config, validate_startup
    smoke = CFG['kind'] == 'smoke'
    steps = 4 if smoke else 22667
    cp = out / ('checkpoint-' + str(steps))
    state = json.loads((cp/'trainer_state.json').read_text())
    complete = json.loads((cp/'checkpoint_complete.json').read_text())
    assert state['global_step'] == complete['global_step'] == steps and complete['world_size'] == 4
    rows = [r for r in state['log_history'] if 'loss' in r]
    assert [r['step'] for r in rows] == list(range(1, steps+1))
    finite(rows)
    assert len(guard.rows) == steps, 'public metric stream incomplete'
    for stream, saved in zip(guard.rows, rows):
        assert all(k in saved and abs(stream[k]-saved[k]) <= 1e-6*max(abs(saved[k]),1) for k in stream), 'stream/checkpoint disagree'
    plans = list(out.glob('campaign-plan-*.json')); assert len(plans) == 1
    plan = json.loads(plans[0].read_text())
    assert (plan['world'],plan['nproc'],plan['grad_accum'],plan['token_budget'],plan['seed'],plan['max_steps'],plan['segment_steps']) == (4,4,2,8000,42,22667,4 if smoke else None)
    assert plan['throughput'] == 'default' and plan['mode'] == ('smoke' if smoke else 'full')
    pc = json.loads((out/'precision-contract.json').read_text())
    assert pc['master_weights'] == 'fp32 parameters' and pc['compute'] == 'bf16 autocast'
    assert set(pc['trainable_elements_by_dtype']) == {'torch.float32'}
    model_cfg = json.loads((cp/'config.json').read_text())
    validate_checkpoint_config(arm, model_cfg)
    validate_startup(arm, facts)
    write(WORK/(arm+'-training-verification.json'), dict(status='passed',checkpoint=str(cp),rows=rows if smoke else [rows[0],rows[-1]],metrics_rows=len(rows),trainer_state_sha256=sha(cp/'trainer_state.json'),plan=plan,precision=pc,startup=facts,anchor=guard.anchor_result,self_distill_config={k:v for k,v in model_cfg.items() if k.startswith('self_distill')}))
    inventory=[]
    for step in ([4] if smoke else [1000,2500,5000,10000,22667]):
        p=out/('checkpoint-'+str(step)); c=json.loads((p/'checkpoint_complete.json').read_text())
        assert c['global_step']==step and c['world_size']==4
        assert (p/'model.safetensors').is_file() and (p/'config.json').is_file()
        inventory.append(dict(step=step,path=str(p),completion_sha256=sha(p/'checkpoint_complete.json')))
    write(WORK/(arm+'-checkpoint-inventory.json'),dict(status='passed',checkpoints=inventory,optimizer_return=False))
    return cp, rows[0]

def eval_smoke(arm, cp):
    from checkpoint_stage import stage, stamp
    from eval_gate import validate
    names=['checkpoint_complete.json','config.json','generation_config.json','model.safetensors','processor_config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','trainer_state.json','chat_template.jinja']
    manifest=WORK/(arm+'-checkpoint-input.json')
    files=[]
    for name in names:
        p=cp/name; assert p.is_file() and not p.is_symlink()
        st=stamp(p); item=dict(name=name,bytes=p.stat().st_size,identity=st[1:])
        if name in ('processor_config.json','preprocessor_config.json'):item['sha256']=sha(p)
        files.append(item)
    write(manifest,dict(checkpoint=str(cp),files=files))
    from processor_contract import validate as validate_processor
    validate_processor(json.loads(manifest.read_text()),cp)
    cached=Path('/tmp/small-vlm-checkpoints')/sha(manifest)
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
        receipt=stage(manifest,cached,lambda d:append(WORK/'checkpoint-progress.jsonl',dict(at=now(),**d)))
    write(WORK/(arm+'-checkpoint-local.json'),receipt)
    write(WORK/(arm+'-processor-validation.json'),validate_processor(json.loads(manifest.read_text()),cached))
    ev=Path(CFG['campaign_root'])/'eval'/arm;ev.mkdir(parents=True,exist_ok=False)
    device=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    env=dict(CUDA_VISIBLE_DEVICES=device,LIMIT='20',PASSES='1',SELF_DISTILL_PATH=('single' if arm=='n-midswitch' else 'two_pass'),VLM_EVAL_WORKERS='4',SLURM_CPUS_PER_TASK='4',SLURM_MEM_PER_NODE='128000')
    for part in ['scores','captions']:
        run('tier-a-'+part+'-'+arm,['bash',str(REPO/'devtools/eval_tier_a.slurm'),str(cached),str(ev),part],5400,env)
    passed=dict(checkpoint=str(cached),source_checkpoint=str(cp),output_dir=str(ev))
    result=validate(passed,eval_path=('single' if arm=='n-midswitch' else 'two_pass'))
    write(WORK/(arm+'-evaluation-validation.json'),result)
    return result


signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
WORK.mkdir();exit_code=2;error_class=None;failures={};passed={}
try:
    freeze(); assert CFG['kind'] in ('smoke','train') and CFG['pr'] in (114,115)
    for _ in range(60):
        if (CONTROL/'submission.json').exists():break
        time.sleep(2)
    submission=json.loads((CONTROL/'submission.json').read_text());assert submission['config_sha256']==sha(CONFIG)
    job=submission['job_id'];write(WORK/'start.json',dict(at=now(),job_id=job,host=socket.gethostname(),head=CFG['head'],kind=CFG['kind'],config_sha256=sha(CONFIG)))
    for key in ['SLURM_JOB_NUM_NODES','SLURM_NNODES','SLURM_GPUS_ON_NODE','SLURM_GPUS_PER_NODE','WORLD_SIZE','RANK','LOCAL_RANK','VLM_SEGMENT_STEPS','VLM_SEGMENT_END_STEP','VLM_STOP_AT']:
        os.environ.pop(key,None)
    cuda=RUNTIME/'cuda13/usr/local/cuda-13.0'
    os.environ.update(REPO=str(REPO),VLM_CLUSTER='merlin',VLM_RUNNER='seed',VLM_EXPERIMENT=CFG['experiment']+('-smoke' if CFG['kind']=='smoke' else ''),VLM_SCRATCH=str(ROOT),VLM_RUNS_ROOT=str(ROOT/'runs'),VLM_RUNTIME_ROOT=str(RUNTIME),VLM_RUNTIME_ARCHIVE=str(ROOT/'runtime/smoke1-54d535b-runtime.tar'),VLM_RUNTIME_SHA256='b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180',VLM_VENV=str(PYTHON.parent.parent),VLM_SMOKE_DIR=str(WORK),VLM_WORKER_DIR=str(WORK),VLM_JOB_ID=job,SLURM_JOB_ID=job,SLURM_CPUS_PER_TASK='32',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(REPO/'src')+':'+str(REPO/'devtools'),VLM_CUDA_HOME=str(cuda),VLM_CUDA_COMPAT_DIR=str(cuda/'compat'),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),VLM_LOCAL_CACHE='/tmp',MSC_CACHE_DIR='/tmp/small-vlm-jobs/job-'+job+'/msc-cache',VLM_OP=str(ROOT/'runtime/op-2.41.0'),VLM_OP_TOKEN_FILE=str(ROOT/'private/runners-token'),VLM_WANDB_MODE='offline',WANDB_MODE='disabled' if CFG['kind']=='smoke' else 'offline',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',AUTO_REQUEUE='0',RETURN_CHECKPOINTS='0',VLM_PUBLIC_TRAIN_METRICS='1',COLUMNS='4096',NO_COLOR='1',TERM='dumb',TQDM_DISABLE='1')
    os.environ['PATH']=str(PYTHON.parent)+':'+str(RUNTIME/'bin')+':'+str(cuda/'bin')+':'+os.environ['PATH']
    os.environ['LD_LIBRARY_PATH']=str(cuda/'compat')+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    sys.path.insert(0,str(REPO/'devtools'));from worker_preflight import DirLock
    with DirLock('/tmp/small-vlm-seed-staging-v2.lock.d',timeout=1800):
        run('runtime',['/usr/bin/python3',str(SETUP/'runtime_stage.py')],1800,public=True)
        local=Path('/tmp/small-vlm-inputs')/sha(SETUP/'all-inputs.json')
        if local.exists() and not (local/'models-verified.json').exists():
            preserved=local
            local=Path('/tmp/small-vlm-inputs-recovery-a02')/sha(SETUP/'all-inputs.json')
            write(WORK/'prior-partial-preserved.json',dict(path=str(preserved),new_cache=str(local),unverified_partial_reused=False,files_deleted=0))
        run('all-local-inputs',['/usr/bin/python3',str(SETUP/'cache_stage.py'),str(SETUP/'all-inputs.json'),str(local),str(WORK/'all-local-cache.json')],14400,public=True)
    os.environ['PREFLIGHT_OUT']=str(WORK/'worker-preflight.json')
    run('worker-preflight',['bash',str(REPO/'devtools/worker_preflight.slurm')],180,public=True)
    run('hardware',[str(PYTHON),str(SETUP/'hardware.py'),'4',str(WORK/'hardware.json')],180,public=True)
    local_receipt=json.loads((WORK/'all-local-cache.json').read_text())
    assert local_receipt['status']=='passed' and local_receipt['manifest_sha256']==sha(SETUP/'all-inputs.json')
    assert shutil.disk_usage(local).free > 100*(1<<30)
    os.environ.update(VLM_HF_HOME=str(local/'hf'),VLM_CHECKPOINTS=str(local/'checkpoints'),VLM_BENCHMARKS=str(local/'benchmarks'),VLM_COCO1000=str(local/'benchmarks/paper-heldout-20261002-coco-val1000'),VLM_DATASETS=str(local/'datasets'),VLM_RECAP_WDS=str(local/'datasets/encoder-recap-clean-v1'),VLM_IMAGENET=str(local/'datasets/imagenet'))
    os.environ['RECAP256']=str(local/'benchmarks/evalset-recap256')
    fixture=Guard(0,'public-protocol-fixture',True)
    run('public-protocol-fixture',[str(PYTHON),str(SETUP/'protocol_fixture.py')],180,public=True,guard=fixture)
    assert len(fixture.rows)==4 and all(r['loss']==11.713272094726562 for r in fixture.rows)
    write(WORK/'public-protocol-fixture.json',dict(status='passed',synthetic_cpu_fixture=True,rows=4,model_or_optimizer_steps=0,tqdm_disable=1))
    smoke=CFG['kind']=='smoke'
    run('config-load-validation',[str(PYTHON),str(SETUP/'compose_validate.py'),str(CONFIG)],180)
    arms=CFG['smoke_arms'] if smoke else [CFG['arm']]
    for arm in arms:
        anchor=CFG['anchors'].get(arm)
        out=Path(CFG['campaign_root'])/arm/'0.6b/s42'/('cosine-smoke' if smoke else 'cosine')
        assert not out.exists(),'fresh arm output required'
        guard=Guard(CFG['pr'],arm,smoke,anchor)
        args=[arm,'--size','0.6b','--seed','42','--mode','smoke' if smoke else 'full','--root',CFG['campaign_root']]
        facts=run('train-'+arm,['bash',str(REPO/'devtools/train_campaign.slurm'),*args],1800 if smoke else 43200,dict(VLM_ARM=arm+('-smoke' if smoke else '-s42')),guard=guard)
        cp,row=verify_training(out,arm,guard,facts)
        passed[arm]=dict(checkpoint=str(cp),step1=row,status='passed')
        if smoke and arm!='n-twopass':
            evaluation=eval_smoke(arm,cp)
            ev=Path(evaluation['output_dir']);model_name=CFG['experiment']+'-smoke-'+arm
            run('judge-'+arm,['bash',str(REPO/'devtools/eval_capeval_judge.slurm')],5400,dict(CUDA_VISIBLE_DEVICES='',CAPTIONS=str(ev/'capeval-captions.json'),MODEL_NAME=model_name,OUTPUT_DIR=str(ev/'judge'),PASSES='1',LIMIT='20',WORKERS='8'))
            j=ev/'judge/pass-1';captions=json.loads((ev/'capeval-captions.json').read_text())
            verdicts=[json.loads(line) for line in (j/'verdicts.jsonl').read_text().splitlines() if line]
            assert len(verdicts)==20 and {r['image_id'] for r in verdicts}==set(captions) and all(r['status']=='ok' for r in verdicts)
            assert json.loads((j/'judge_errors.json').read_text())['failed']==0
            summary=json.loads((j/'metrics.json').read_text())['models'][model_name]['summary']
            assert summary['n_images']==20 and all(math.isfinite(summary[k]) for k in ['C','P'])
            write(WORK/(arm+'-judge-validation.json'),dict(status='passed',samples=20,passes=1,summary=summary,verdicts_sha256=sha(j/'verdicts.jsonl')))
            passed[arm].update(evaluation=evaluation,judge_passes=1,judge_failed=0)
    if smoke:
        write(WORK/'smoke-gate.json',dict(at=now(),status='passed',head=CFG['head'],seed=42,train_gpus=4,train_steps=4,arms=passed,formal_allowed=True))
    else:
        write(WORK/'training-complete.json',dict(at=now(),status='passed',head=CFG['head'],arm=CFG['arm'],global_step=22667,train_gpus=4,checkpoint=str(cp),step1=row,full_evaluation_and_checkpoint_return_required=True))
    freeze(); phase='completed'; exit_code=0
except BaseException as e:
    error_class=type(e).__name__
    write(WORK/'error-public.json',dict(at=now(),phase=phase,error_class=error_class,rule=getattr(e,'rule',None),values=getattr(e,'values',{}),frames=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name) for f in traceback.extract_tb(e.__traceback__)]))
finally:
    terminate();write(WORK/'completion.json',dict(at=now(),status='passed' if exit_code==0 else 'failed',phase=phase,exit_code=exit_code,child_exit_code=child_exit,error_class=error_class,head=CFG['head'],elapsed_seconds=time.monotonic()-started,passed_arms=list(passed),failed_arms=list(failures)))
raise SystemExit(exit_code)
