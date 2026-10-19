"""One original PR51 milestone, final score, or caption job; no training or API calls."""
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

from formal_eval_gate_a01 import BATCH, CORE, ID, ROOT, frozen, parent, read, sha, stopped


def write(p, value):
    with Path(p).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def finite(value):
    if isinstance(value, float):
        assert math.isfinite(value)
    elif isinstance(value, dict):
        for v in value.values(): finite(v)
    elif isinstance(value, list):
        for v in value: finite(v)


def main():
    os.umask(0o077)
    repo = Path(os.environ['REPO']); setup = repo/'experiments'/ID/'setup'
    attempt = os.environ['VLM_EVAL_ATTEMPT']
    inputs = read(setup/'formal-eval-inputs-a01.json')
    task = next(t for t in inputs['tasks'] if t['attempt'] == attempt)
    part = task['part']; step = task['step']; name = task['name']
    worker = BATCH/attempt/'worker'; worker.mkdir()
    output = Path(task['output']); checkpoint = Path(task['checkpoint'])
    started = time.time(); deadline = started + 36000
    child = None; job = None; head = None; phase = 'identity'
    exitcode = 2; child_exit = None; error = None; error_location = None

    def stop():
        stopped()
        assert not (worker.parent/'STOP').exists()
        if time.time() > deadline-60: raise TimeoutError('evaluation deadline')

    def terminate():
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM); child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=10)
            except ProcessLookupError: pass

    def interrupt(sig, _):
        terminate(); raise SystemExit(128+sig)

    signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)

    def run(command, label, seconds):
        nonlocal child, child_exit, phase
        stop(); phase = label
        write(worker/(label+'-started.json'), {'phase':label, 'at_epoch':time.time(), 'job_id':job})
        with (worker/(label+'.private.log')).open('x') as log:
            child = subprocess.Popen(command, cwd=repo, env=dict(os.environ), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                end = min(deadline-60, time.time()+seconds)
                while child.poll() is None:
                    stop()
                    if time.time() > end: raise TimeoutError(label)
                    time.sleep(5)
                child_exit = child.returncode
                if child_exit: raise RuntimeError('child failed: '+label)
            finally: terminate()
        child = None

    try:
        stop(); receipt = worker.parent/'submission.json'; end = time.time()+90
        while not receipt.exists() and time.time() < end: stop(); time.sleep(2)
        r = read(receipt); job = r['job_id']; head = r['launch_commit']
        assert re.fullmatch(r'[0-9a-f]{16}', job) and r['attempt'] == attempt and r['status'] == 'submitted'
        assert r['manifest_sha256'] == sha(setup/'manifests-formal-eval-a01'/(attempt+'.yaml'))
        review = frozen(repo, head); p = parent(setup, name); cp = p['checkpoints'][str(step)]
        assert str(checkpoint) == cp['path']
        assert (step in (500,1000) and part == 'milestone') or (step == 2000 and part in ('scores','captions'))
        assert not any(os.environ.get(k) for k in ('LIMIT','MAX_NEW_TOKENS','VLM_DISABLE_READER_LAYERS'))
        host = socket.gethostname().split('.')[0]; assert host not in ('n124-174-050','n124-173-212')
        assert os.environ.get('ARNOLD_WORKER_GPU') == '1' and os.environ.get('ARNOLD_WORKER_NUM') == '1'
        local = Path('/tmp/small-vlm-pr51-formal-eval')/job
        caches = {k:str(local/n) for k,n in [('TMPDIR','tmp'),('TORCH_EXTENSIONS_DIR','torch'),('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','cache'),('HF_MODULES_CACHE','hf-modules'),('MSC_CACHE_DIR','msc')]}
        for path in caches.values(): Path(path).mkdir(parents=True, exist_ok=True)
        os.environ.update(caches, TMP=caches['TMPDIR'], TEMP=caches['TMPDIR'], SLURM_JOB_ID=job, SLURM_CPUS_PER_TASK='8', VLM_SMOKE_DIR=str(worker), VLM_APPROVED_COMMIT='54d535b3f5d681fca4a3f1bf1d1cf635cd5a42b1', VLM_RUNTIME_ARCHIVE=str(ROOT/'runtime/smoke1-54d535b-runtime.tar'), VLM_RUNTIME_SHA256=review['runtime_sha256'], MAX_NEW_TOKENS='2048', VLM_BENCHMARKS=str(ROOT/'benchmarks'), VLM_COCO1000=str(ROOT/'benchmarks/paper-heldout-20261002-coco-val1000'), RECAP256=str(ROOT/'benchmarks/evalset-recap256'), VLM_HF_HOME=str(ROOT/'hf'), WANDB_MODE='disabled', VLM_WANDB_MODE='disabled')
        write(worker/'start.json', {'job_id':job,'attempt':attempt,'launch_commit':head,'approved_core':CORE,'train_completion_sha256':p['completion_sha256'],'host':host,'started_epoch':started,'step':step,'part':part,'output':str(output),'shape':{'gpus':1,'cpus':8,'memory_mib':128000,'workers':1},'local_caches':caches,'no_auto_retry':True,'max_new_tokens':2048,'limit':None})
        run(['/usr/bin/python3',str(setup/'runtime_stage.py'),'stage'], 'runtime-stage', 7200)
        py = str(Path(os.environ['VLM_VENV'])/'bin/python')
        hardware = "import json,torch;from pathlib import Path;assert torch.cuda.device_count()==1;p=torch.cuda.get_device_properties(0);u=str(p.uuid).removeprefix('GPU-');assert 'H100' in p.name and p.total_memory>79_000_000_000 and u not in ('f20547d1-ef13-fcbb-6672-d8c0b52c3818','6ed5f78c-48c5-22ee-f058-5a66bc1ba898');Path("+repr(str(worker/'hardware.json'))+").write_text(json.dumps({'name':p.name,'uuid':u,'count':1,'torch':torch.__version__,'cuda':torch.version.cuda}))"
        run([py,'-c',hardware], 'hardware', 180)
        phase = 'verify-checkpoint-and-benchmarks'
        assert sha(checkpoint/'model.safetensors') == cp['model_sha256']
        benchmark = setup/'smoke-benchmark-inputs-a01.json'
        assert sha(benchmark) == inputs['benchmark_manifest_sha256']
        bm = read(benchmark); assert bm['counts'] == {'coco1000':1000,'recap256':256,'capeval':300}
        used = {n:v for n,v in bm['files'].items() if (n.startswith('CAPEval/') if part=='captions' else n.startswith('evalset-recap256/') if part=='milestone' else not n.startswith('CAPEval/'))}
        assert len(used) == {'captions':301,'milestone':258,'scores':1259}[part]
        for n,v in used.items():
            stop(); f = ROOT/'benchmarks'/n
            assert not Path(n).is_absolute() and '..' not in Path(n).parts
            assert f.stat().st_size == v['bytes'] and sha(f) == v['sha256']
        write(worker/'inputs.json', {'status':'verified','manifest_sha256':sha(benchmark),'benchmark_files':len(used),'checkpoint':cp,'checkpoint_model_sha256':cp['model_sha256'],'parent_completion_sha256':p['completion_sha256']})
        output.mkdir(parents=True, exist_ok=False)
        launcher = setup/'milestone_recap_a01.sh' if part == 'milestone' else repo/'devtools/eval_tier_a.slurm'
        frozen(repo, head)
        run(['bash',str(launcher),str(checkpoint),str(output),part], 'evaluation', 28800)
        if part == 'captions':
            captions = read(output/'capeval-captions.json')
            expected = {json.loads(l)['img_path'] for l in (ROOT/'benchmarks/CAPEval/data/checklist.jsonl').read_text().splitlines() if l.strip()}
            assert len(captions) == 300 and set(captions) == expected and all(isinstance(v,str) and v.strip() for v in captions.values())
            metadata = read(output/'capeval-captions.metadata.json')
            assert metadata['checkpoint'] == str(checkpoint) and metadata['num_images'] == 300 and not metadata['disabled_reader_layers']
            assert metadata['decoding']['do_sample'] is False and metadata['decoding']['max_new_tokens'] == 2048
            finite(read(output/'capeval-caption-stats.json'))
        else:
            rows = [json.loads(l) for l in (output/'recap256.jsonl').read_text().splitlines() if l.strip()]
            assert len(rows) == len({r['key'] for r in rows}) == 256; finite(rows)
            header = read(output/'recap256.header.json')
            assert header['checkpoint'] == str(checkpoint) and header['dtype'] == 'fp32'
            if part == 'scores':
                coco = read(output/'coco1000.json'); assert len(coco['rows']) == 1000; finite(coco)
                assert coco['checkpoint'] == str(checkpoint) and coco['weight_files_sha256']['model.safetensors'] == cp['model_sha256']
            else: assert not (output/'coco1000.json').exists()
        files = {f.name:{'sha256':sha(f),'bytes':f.stat().st_size} for f in output.iterdir() if f.is_file() and '.private.' not in f.name}
        write(worker/'outputs.json', {'status':'passed','files':files,'output':str(output)})
        frozen(repo, head); phase = 'completed'; exitcode = 0
    except BaseException as e:
        error = type(e).__name__
        tb = e.__traceback__
        while tb and tb.tb_next: tb = tb.tb_next
        if tb: error_location = {'file':Path(tb.tb_frame.f_code.co_filename).name,'line':tb.tb_lineno}
    finally:
        terminate()
        write(worker/'completion.json', {'status':'passed' if exitcode==0 else 'failed','exit_code':exitcode,'child_exit_code':child_exit,'phase':phase,'error_class':error,'error_location':error_location,'job_id':job,'step':step,'part':part,'attempt':attempt,'launch_commit':head,'approved_core':CORE,'ended_epoch':time.time(),'artifact_sha256':{p.name:sha(p) for p in worker.iterdir() if p.is_file() and '.private.' not in p.name}})
    return exitcode


if __name__ == '__main__':
    sys.exit(main())
