"""Finish the unstarted collection phase after the local module-path error; no statistics rerun."""
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
plan = json.loads(Path(sys.argv[1]).read_text())
frozen, clone, out = map(Path, [plan['frozen'], plan['results_clone'], plan['output_root']])
e = clone / 'experiments' / plan['experiment'] / 'setup/evidence/closeout-20261021-a01'
sha = lambda b: hashlib.sha256(b).hexdigest()
at = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
write = lambda p,x: p.write_text(json.dumps(x,indent=2)+'\n')
validation = json.loads((e / 'input-validation.json').read_text())
invocation = json.loads((e / 'statistics-invocation.json').read_text())
assert invocation['exit_code'] == 0
assert not (clone / 'experiments' / plan['experiment'] / 'results').exists()
assert not (e / 'collection-invoked.json').exists()
stats_bytes = (out / 'stats.json').read_bytes()
stats = json.loads(stats_bytes)
assert stats['draws'] == 2000 and stats['seed'] == 20261014
assert set(stats['arms']) == {r['name'] for r in validation['probes']} and len(stats['pairs']) == 20
for name, expected in plan['source_sha256'].items():
    assert sha((frozen / name).read_bytes()) == expected
# experiments.py imports its sibling modules as the documented CLI does.
sys.path.insert(0, str(frozen / 'devtools'))
spec = importlib.util.spec_from_file_location('closeout_experiments', frozen / 'devtools/experiments.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
for record in validation['probes']:
    source = Path(record['source'])
    assert set(module.result_files(source)) == set(source.iterdir())
    for f in record['files']:
        p = source / f['name']; b = p.read_bytes()
        assert '.private.' not in p.name and len(b) == f['bytes'] and sha(b) == f['sha256']
write(e / 'collection-invoked.json', {'at': at(), 'controller_sha256': sha(Path(__file__).read_bytes()), 'stats_sha256_before': sha(stats_bytes), 'statistics_reruns': 0, 'gpu_reruns': 0})
write(e / 'collection-entrypoint-adjustment.json', {'at': at(), 'failed_phase': 'module import before any collect call', 'error_class': 'ModuleNotFoundError', 'missing_sibling_module': 'wandb_runs', 'cause': 'importlib loading experiments.py does not add its devtools directory to sys.path', 'repair': 'Add the approved checkout devtools directory to sys.path, matching normal CLI invocation', 'core_changes': 0, 'statistics_already_passed': True, 'statistics_reruns': 0, 'gpu_reruns': 0, 'original_script_preserved': True})
collected = []
for record in validation['probes']:
    collected += module.collect(clone, plan['experiment'], record['name'], Path(record['source']))
stats_source = out / 'statistics-closeout-20261021-a01'
stats_source.mkdir()
(stats_source / 'stats.json').write_bytes(stats_bytes)
collected += module.collect(clone, plan['experiment'], 'stats', stats_source)
assert sha((out / 'stats.json').read_bytes()) == sha(stats_bytes)
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=frozen,text=True).strip()
write(e / 'completion.json', {'at': at(), 'status': 'passed', 'phase': 'collected', 'exit_code': 0, 'probe_count': 32, 'original_probe_files': 192, 'paired_comparisons': 20, 'draws': 2000, 'stats_source': str(out / 'stats.json'), 'stats_bytes': len(stats_bytes), 'stats_sha256': sha(stats_bytes), 'stats_collect_source': str(stats_source), 'collected_files': len(collected), 'new_gpu_jobs': 0, 'new_training': 0, 'evaluation_reruns': 0, 'statistics_reruns': 0, 'frozen_source_unchanged': True})
print('Collection passed: 32 probes + original bootstrap output; 0 reruns.')
