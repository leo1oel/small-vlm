"""Run the approved three-pass judge, with value-free stage/error receipts."""
import datetime,importlib,json,os,resource,runpy,sys,traceback
from pathlib import Path
from closeout_ops import read,sha,create,atomic
from public_eval_error import sanitized
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
def main(config):
    c=read(config);setup=Path(config).parent.parent;work=Path(c['control'])/'worker'
    benchmark=Path(os.environ['VLM_BENCHMARKS'])/'CAPEval'
    def phase(name,**extra):
        atomic(work/'judge-progress.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase=name,**extra))
    phase('verify-official-inputs')
    manifest=read(setup/'benchmark-manifest.json')
    assert sha(setup/'benchmark-manifest.json')==c['benchmark_manifest_sha256']
    for row in manifest['files']:
        if '/data/image/' not in row['relative']:
            p=Path(os.environ['VLM_BENCHMARKS']).parent/row['relative']
            assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256']
    sys.path.insert(0,str(benchmark))
    for name in ['capeval.metrics.aggregate','capeval.metrics.report',
                 'capeval.score.evaluate','capeval.score.io','capeval.score.prepare']:
        importlib.import_module(name)
    create(work/'judge-input-gate.json',dict(status='passed',official_commit=manifest['official_commit'],
        files=347,bytes=manifest['bytes'],benchmark_manifest_sha256=c['benchmark_manifest_sha256'],
        imports_passed=True,api_requests_before_gate=0))
    phase('load-runner-secrets')
    names=['AZURE_OPENAI_ENDPOINT','AZURE_OPENAI_API_KEY','AZURE_OPENAI_DEPLOYMENT','AZURE_OPENAI_API_VERSION']
    for name in names+['CAPARENA_JUDGE_MODEL']:os.environ.pop(name,None)
    import op_secrets
    loaded=op_secrets.load_secrets(names);assert set(loaded)==set(names)
    script=Path(c['repo'])/'devtools/eval_capeval_judge.py'
    for i in [1,2,3]:
        phase('judge-pass',pass_number=i)
        sys.argv=[str(script),'--benchmark-root',str(benchmark),'--captions',c['captions'],
            '--model-name',c['experiment']+'-'+c['arm']+'-s42',
            '--output-dir',str(Path(c['output'])/('pass-'+str(i))),'--workers','8']
        runpy.run_path(str(script),run_name='__main__')
    phase('all-three-passes-exited')
if __name__=='__main__':
    config=Path(sys.argv[1])
    try:main(config)
    except BaseException as error:
        if isinstance(error,SystemExit) and error.code in [None,0]:raise
        c=read(config);create(Path(c['control'])/'worker/judge-error-public.json',dict(
            at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='failed',exceptions=sanitized(error)))
        raise SystemExit(2)
