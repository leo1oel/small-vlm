"""One-shot CPU-only closeout. Never invokes a worker, scheduler or evaluation launcher."""
import collections
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def read(path):
    assert path.is_file() and not path.is_symlink() and '.private.' not in path.name
    before = identity(path)
    data = path.read_bytes()
    assert before == identity(path), 'source changed while reading'
    return data


def main():
    plan_path = Path(sys.argv[1])
    plan = json.loads(plan_path.read_text())
    frozen, clone, out = map(Path, [plan['frozen'], plan['results_clone'], plan['output_root']])
    exp_id = plan['experiment']
    marker = plan_path.with_suffix('.invoked.json')
    assert not marker.exists() and not clone.exists() and not (out / 'stats.json').exists()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=frozen, text=True).strip() == plan['approved_head']
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=frozen, text=True).strip()
    for name, expected in plan['source_sha256'].items():
        assert sha(read(frozen / name)) == expected, name
    names = [p['config']['arm'] for p in plan['probes']]
    assert len(set(names)) == 32 and len(names) == 32
    assert set(p.name for p in (out / 'eval').iterdir()) == set(names)
    records, receipts = [], {}
    common_images = common_labels = None
    for item in plan['probes']:
        cfg, worker = item['config'], Path(item['worker'])
        name, source = cfg['arm'], Path(cfg['output'])
        assert source == out / 'eval' / name
        public = {}
        for filename in ['completion.json', 'centroid-verification.json']:
            data = read(worker / filename)
            if filename in item['receipt_pins']:
                assert sha(data) == item['receipt_pins'][filename]
            public[filename] = data
        completion = json.loads(public['completion.json'])
        verification = json.loads(public['centroid-verification.json'])
        assert completion['status'] == 'passed' and completion['phase'] == 'completed'
        assert completion['exit_code'] == completion['child_exit_code'] == 0
        assert completion['head'] == plan['approved_head']
        assert verification['status'] == 'passed'
        files = sorted(source.iterdir())
        expected_fixed = {'centroid_correct.json', 'centroid_probe.json', 'checkpoint-sha256.txt', 'timings-centroid.tsv'}
        assert len(files) == 6 and expected_fixed <= {p.name for p in files}
        assert sum(p.name.startswith('env-freeze-') and p.suffix == '.txt' for p in files) == 1
        assert sum(p.name.startswith('env-torch-') and p.suffix == '.txt' for p in files) == 1
        data = {p.name: read(p) for p in files}
        correct, probe = [json.loads(data[n]) for n in ['centroid_correct.json', 'centroid_probe.json']]
        assert sha(data['centroid_correct.json']) == verification['correct_sha256']
        assert sha(data['centroid_probe.json']) == verification['probe_sha256']
        expected = {'L%02d' % i for i in range(29)}
        if name.startswith('x-'):
            expected |= {'T%02d' % i for i in range(29)} | {'tower'}
        assert set(correct['hit_by_layer']) == set(probe['accuracy_by_layer']) == expected
        assert set(verification['layers']) == expected
        assert probe['n_train'] == probe['n_val'] == verification['n_train'] == verification['n_val'] == 5000
        assert probe['limit'] == 0 and probe['checkpoint'] == cfg['checkpoint']
        assert len(correct['val_images']) == len(set(correct['val_images'])) == 5000
        assert collections.Counter(correct['val_labels']) == {i: 50 for i in range(100)}
        if common_images is None:
            common_images, common_labels = correct['val_images'], correct['val_labels']
        assert correct['val_images'] == common_images and correct['val_labels'] == common_labels
        for layer, hits in correct['hit_by_layer'].items():
            value = probe['accuracy_by_layer'][layer]
            assert len(hits) == 5000 and set(hits) <= set('01') and math.isfinite(value)
            assert abs(value - hits.count('1') / 5000) < 1e-12
        cp_hashes = {Path(line.split(None, 1)[1]).name: line.split()[0] for line in data['checkpoint-sha256.txt'].decode().splitlines()}
        cp = Path(cfg['checkpoint'])
        assert cp_hashes['config.json'] == sha(read(cp / 'config.json'))
        if 'checkpoint_sha256' in cfg:
            assert cp_hashes['model.safetensors'] == cfg['checkpoint_sha256']
            assert cp_hashes['config.json'] == cfg['checkpoint_config_sha256']
        else:
            init = Path(cfg['control']).parent / cfg['depends_on'] / 'worker' / 'step0-verification.json'
            init_data = read(init)
            init_v = json.loads(init_data)
            assert init_v['status'] == 'passed' and init_v['checkpoint'] == cfg['checkpoint']
            assert cp_hashes['model.safetensors'] == init_v['model_sha256']
            public['step0-verification.json'] = init_data
        records.append({'name': name, 'source': str(source), 'worker': str(worker), 'completion_at': completion['at'], 'n_train': 5000, 'n_val': 5000, 'layers': len(expected), 'checkpoint': cfg['checkpoint'], 'checkpoint_model_sha256': cp_hashes['model.safetensors'], 'checkpoint_identity_basis': 'original full-byte worker hash; no model rehash at closeout', 'files': [{'name': n, 'bytes': len(b), 'sha256': sha(b)} for n, b in data.items()], 'receipts': {n: {'bytes': len(b), 'sha256': sha(b)} for n, b in public.items()}})
        receipts[name] = public
    # Everything above is read-only. This marker fences the sole analysis/collect invocation.
    with marker.open('x') as f:
        json.dump({'at': now(), 'plan_sha256': sha(plan_path.read_bytes()), 'controller_sha256': sha(Path(__file__).read_bytes()), 'new_gpu_jobs': 0}, f)
    subprocess.run(['git', 'clone', '--shared', '--quiet', str(frozen), str(clone)], check=True)
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=clone, text=True).strip() == plan['approved_head']
    evidence = clone / 'experiments' / exp_id / 'setup/evidence/closeout-20261021-a01'
    write(evidence / 'input-validation.json', {'at': now(), 'status': 'passed', 'probes': records, 'shared_ordered_validation_images': 5000, 'val_images_sha256': sha(json.dumps(common_images, separators=(',', ':')).encode()), 'val_labels_sha256': sha(json.dumps(common_labels, separators=(',', ':')).encode()), 'approved_head': plan['approved_head'], 'source_sha256': plan['source_sha256']})
    for name, public in receipts.items():
        for filename, b in public.items():
            dest = evidence / 'workers' / name / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b)
    print('Validated 32 original probes, 192 original files; starting CPU bootstrap.', flush=True)
    cmd = [sys.executable, str(frozen / 'devtools/geometry_stats.py')]
    for name in names:
        cmd += ['--arm', name + '=' + str(out / 'eval' / name)]
    for arm in ['n-dist', 'x-dist']:
        for seed in [42, 43]:
            for step in [1000, 2500, 5000, 10000, 22667]:
                cmd += ['--pair', f'{arm}-step0:{arm}-s{seed}-{step}']
    cmd += ['--draws', '2000', '--seed', '20261014', '--output', str(out / 'stats.json')]
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        resource.setrlimit(resource.RLIMIT_CPU, (1800, 1800))
    started, t = now(), time.monotonic()
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800, preexec_fn=limits)
    write(evidence / 'statistics-invocation.json', {'started_at': started, 'finished_at': now(), 'command': cmd, 'exit_code': result.returncode, 'elapsed_seconds': time.monotonic() - t, 'address_space_cap_bytes': 2 * 1024**3, 'blas_threads': 1, 'new_gpu_jobs': 0, 'source_sha256': plan['source_sha256']['devtools/geometry_stats.py'], 'stdout': result.stdout.decode(), 'stderr': result.stderr.decode()})
    assert result.returncode == 0, 'CPU bootstrap failed; do not rerun blindly'
    stats_bytes = read(out / 'stats.json')
    stats = json.loads(stats_bytes)
    assert stats['draws'] == 2000 and stats['seed'] == 20261014 and set(stats['arms']) == set(names) and len(stats['pairs']) == 20
    spec = importlib.util.spec_from_file_location('closeout_experiments', frozen / 'devtools/experiments.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    collected = []
    for record in records:
        source = Path(record['source'])
        for f in record['files']:
            assert sha(read(source / f['name'])) == f['sha256']
        assert set(module.result_files(source)) == set(source.iterdir())
        collected += module.collect(clone, exp_id, record['name'], source)
    stats_source = out / 'statistics-closeout-20261021-a01'
    stats_source.mkdir()
    (stats_source / 'stats.json').write_bytes(stats_bytes)
    collected += module.collect(clone, exp_id, 'stats', stats_source)
    assert sha(read(out / 'stats.json')) == sha(stats_bytes)
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=frozen, text=True).strip()
    write(evidence / 'completion.json', {'at': now(), 'status': 'passed', 'phase': 'collected', 'exit_code': 0, 'probe_count': 32, 'original_probe_files': 192, 'paired_comparisons': 20, 'draws': 2000, 'stats_source': str(out / 'stats.json'), 'stats_bytes': len(stats_bytes), 'stats_sha256': sha(stats_bytes), 'stats_collect_source': str(stats_source), 'collected_files': len(collected), 'new_gpu_jobs': 0, 'new_training': 0, 'evaluation_reruns': 0, 'frozen_source_unchanged': True})
    print('CPU bootstrap and collection passed: 32 probes, 20 paired comparisons.', flush=True)


if __name__ == '__main__':
    main()
