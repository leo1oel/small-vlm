#!/usr/bin/env python3
"""Root controller: publish a real dependency gate, or submit one exact mode once."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

BASE = Path('/mnt/bn/tiktok-mm-5/aiic/users/liushuai')
SCRATCH = BASE / 'small-vlm-seed'
REPO = BASE / 'small-vlm-launch-smoke6-a01'
ID = '2026-10-14-seed-smoke-judge'
SETUP = REPO / 'experiments' / ID / 'setup'
ROOT = SCRATCH / 'setup' / ID
GATE = ROOT / 'prelaunch-gate.json'
FROZEN = '4b3bd2775088da3b52d9a2690f60ba07f8a36655'
RECORDED = '3a9d8380b92228c7ff02c8e0c9fac639c8b44234'
CORE = 'b32c74ada2524b2a9137c7efd64d181832b4131f'
AUDIT_SHA = '2b809114de9b77c845f109a1508018e4d4207950753591ef601f848ea60334ba'
HASHES = {
    'native_smoke6.py': '170ae328a113aa75cec8dba28eee91cf197d9e1973e7cf8399e0900465c4fdb5',
    'merlin_smoke6.sh': 'd81732f127116810d9c0a7130452b5940df3643c3745db99ad904ef7040f4c87',
    'runtime_stage.py': '7f75f1cf9ad1b03a80dc6ebbf781aa183c570711551f0bbf63d561d35d123c1b',
    'merlin-smoke6-judge-check.yaml': 'b2b2287b0d60a4136020a6c5c4bda61742d5000f2460d610f449b18351be721e',
    'merlin-smoke6-fixed-captions.yaml': '1c100e2bbc22c07995ae9fc475c5545fa20076b858174075fff805a683cbd983',
    'merlin-smoke6-scores.yaml': '2a2736defda680225329ece16e9cde1b7a47680e48b5998baaa1d34f3cf81ccc',
    'merlin-smoke6-captions.yaml': '6e6157dcc7cb749828a6381648ad830aea5fcb8363ef06d94e7e07a85dbdcb2c',
    'merlin-smoke6-judge.yaml': '7254ceb69ff7b4cdc69f6935d7f78930cf4c0b62aec3d610ef0de96f9cb380c9',
    'merlin-smoke6-summary.yaml': '7f49d36542401a3c1fc6452335419053f949c0c73a15f91e0aeee53232cd4631',
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())


def frozen():
    for name, digest in HASHES.items():
        require(sha(SETUP / name) == digest, 'frozen adapter/manifest changed')
    head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True, timeout=30).strip()
    require(head == FROZEN, 'frozen HEAD changed')
    require(not subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain', '--untracked-files=all'], text=True, timeout=30).strip(), 'frozen tree dirty')
    spec = importlib.util.spec_from_file_location('frozen_smoke6', SETUP / 'native_smoke6.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unspent(module, mode):
    p = module.paths(mode, REPO, SCRATCH)
    for name in ('submission-attempt.json', 'submission.json', 'submission-error.json', 'submission.log', 'worker'):
        require(not os.path.lexists(p['worker'].parent / name), 'attempt already used')
    if mode in ('judge-check', 'fixed-captions', 'judge'):
        require(not os.path.lexists(p['output']), 'mode output already exists')
    else:
        require(not module.outputs(mode, p), 'mode output already exists')
    return p


def publish():
    require(not os.path.lexists(GATE), 'gate already exists')
    module = frozen()
    unspent(module, 'judge-check')
    audit_path = SETUP / 'evidence/approval-sync.json'
    require(sha(audit_path) == AUDIT_SHA, 'approval audit hash')
    audit = read(audit_path)
    require(audit.get('schema') == 'small-vlm-approval-audit/v1' and audit.get('status') == 'passed'
            and audit.get('pr') == 'https://github.com/leo1oel/small-vlm/pull/45'
            and audit.get('runner') == 'seed' and audit.get('approved_core') == CORE
            and audit.get('recorded_commit') == RECORDED and 'exp:approved' in audit.get('labels', []), 'approval audit identities')
    comment = audit.get('approval_comment', {})
    require(comment.get('author') == 'leo1oel' and CORE in comment.get('body', '')
            and comment.get('url', '').endswith('#issuecomment-6175853121'), 'captain approval evidence')
    require(audit.get('sync', {}).get('exit_code') == 0
            and audit.get('allowed_change_check', {}).get('exit_code') == 0
            and audit['allowed_change_check'].get('stdout') == '', 'approval sync/source bounds')
    candidate = {'schema': 'small-vlm-merlin-smoke6-prelaunch/v1', 'status': 'passed',
                 'approved_commit': CORE, 'launch_commit': FROZEN, 'runtime_sha256': module.RUNTIME_SHA,
                 'output_root': str(SCRATCH / 'runs' / (ID + '-a01')),
                 'approval_sync': {'status': 'passed', 'recorded_commit': RECORDED,
                                   'evidence': [{'path': str(audit_path), 'sha256': AUDIT_SHA}]}}
    refs = {'smoke1_setup_gate': 'smoke1-train-local-a02/prelaunch-gate.json',
            'smoke1_precheck': 'train-precheck-local-a02/worker/completion.json',
            'smoke1_four_image_eval': 'four-image-eval-a02/worker/completion.json',
            'smoke1_four_image_judge': 'four-image-judge-a02/worker/completion.json',
            'smoke1_training': 'smoke1-train-local-a02/worker/completion.json',
            'smoke1_baseline': 'full-eval-a02/worker/completion.json'}
    for name, relative in refs.items():
        path = SCRATCH / 'setup' / relative
        candidate[name] = {'path': str(path), 'sha256': sha(path)}
    # Include tier evidence only after it actually passes. No future hash or
    # placeholder is written; later tier validation repeats all baseline checks.
    for key, attempt, schema in (
            ('smoke1_training', 'smoke1-train-local-a02', 'small-vlm-merlin-smoke1-train/v1'),
            ('smoke1_baseline', 'full-eval-a02', 'small-vlm-merlin-full-eval/v1')):
        path, completed = module.smoke1_completion(candidate[key], SCRATCH, attempt, schema)
        result = module.artifact(completed, path.parent, 'training-result.json' if key == 'smoke1_training' else 'result.json')
        if key == 'smoke1_training':
            require(result.get('status') == 'completed' and result.get('global_step') == 300, 'full300 not complete')
        else:
            require(result.get('status') == 'passed' and result.get('limit') == 100 and result.get('coco_rows') == 100, 'full100 not complete')
            module.hash_files(Path(result['output_dir']), result['output_sha256'])
            module.validate_coco(read(Path(result['output_dir']) / 'coco1000.json'), module.paths('scores', REPO, SCRATCH)['checkpoint'], SCRATCH)
    payload = (json.dumps(candidate, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    gate_sha = hashlib.sha256(payload).hexdigest()
    real_read, real_sha = module.read, module.sha
    observed = {}

    def checked_sha(path):
        if Path(path) == GATE:
            return gate_sha
        digest = real_sha(path)
        require(str(path) not in observed or observed[str(path)] == digest, 'evidence changed')
        observed[str(path)] = digest
        return digest

    module.read = lambda path: copy.deepcopy(candidate) if Path(path) == GATE else real_read(path)
    module.sha = checked_sha
    checked = module.validate_gate('judge-check', REPO, SCRATCH)
    require(checked['status'] == 'passed' and checked['gate_sha256'] == gate_sha, 'frozen setup gate rejected candidate')
    for ref in candidate.values():
        if isinstance(ref, dict) and 'path' in ref:
            require(sha(ref['path']) == ref['sha256'], 'referenced evidence changed')
    for path, digest in observed.items():
        require(sha(path) == digest, 'validated file changed')
    unspent(module, 'judge-check')
    ROOT.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.gate-', dir=ROOT)
    try:
        with os.fdopen(descriptor, 'wb') as f:
            f.write(payload); f.flush(); os.fsync(f.fileno())
        os.link(temporary, GATE)  # Atomic create-only publication.
    finally:
        os.unlink(temporary)
    print(json.dumps({'status': 'published', 'path': str(GATE), 'sha256': gate_sha}), flush=True)


def submit(mode):
    module = frozen()
    p = unspent(module, mode)
    upstream = module.validate_gate(mode, REPO, SCRATCH)
    unspent(module, mode)
    manifest = SETUP / ('merlin-smoke6-' + mode + '.yaml')
    digest = HASHES[manifest.name]
    require(sha(manifest) == digest, 'manifest changed during gate')
    out = p['worker'].parent
    out.mkdir(parents=True, exist_ok=True)
    command = ['/usr/local/bin/mlx', 'job', 'submitv2', '--path', str(manifest)]
    write(out / 'submission-attempt.json', {'started_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
          'command': command, 'launch_commit': FROZEN, 'manifest_sha256': digest, 'upstream_gate': upstream})
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    except Exception as error:
        write(out / 'submission-error.json', {'error_class': type(error).__name__, 'outcome': 'unknown; inspect platform before retry'})
        raise
    raw = result.stdout + '\n' + result.stderr
    with (out / 'submission.log').open('x') as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    jobs = list(dict.fromkeys(re.findall(r'/development/instance/jobs/([0-9a-f]{16})', raw)))
    receipt = {'status': 'submitted' if result.returncode == 0 and len(jobs) == 1 else 'failed_or_ambiguous',
               'exit_code': result.returncode, 'job_id': jobs[0] if len(jobs) == 1 else None,
               'job_ids': jobs, 'attempt': p['attempt'], 'mode': mode, 'launch_commit': FROZEN,
               'manifest_sha256': digest, 'upstream_gate': upstream,
               'submitted_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    write(out / 'submission.json', receipt)
    print(json.dumps(receipt, sort_keys=True), flush=True)
    require(receipt['status'] == 'submitted', 'submission failed or ambiguous')


if __name__ == '__main__':
    os.umask(0o077)
    sys.dont_write_bytecode = True
    try:
        if sys.argv[1:] == ['publish']:
            publish()
        elif len(sys.argv) == 3 and sys.argv[1] == 'submit':
            submit(sys.argv[2])
        else:
            raise ValueError('expected publish or submit MODE')
    except Exception as error:
        raise SystemExit('controller stopped (' + type(error).__name__ + '); inspect actual evidence and submission receipts before retry; no automatic retry') from None
