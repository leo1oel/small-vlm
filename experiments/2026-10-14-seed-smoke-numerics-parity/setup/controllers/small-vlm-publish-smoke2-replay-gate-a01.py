#!/usr/bin/env python3
"""Publish one PR41 replay gate from actual completed prerequisites; never submit."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

CONTROLLER = Path('/tmp/small-vlm-submit-smoke2-replay-a01.py')
CONTROLLER_SHA = '24be35075d554a672cddf8c76b159dae453b4b39f3d3c481d77862abe9ced07a'
AUDIT_SHA = '121362161a19853edb911d7ae160f88e54a6f008d56b4db9875c5a44c971ac06'
CORE = '96acd24f5f3a0c6f599b05359d83a2d842eb29e3'
RECORDED = '34e6c5f8f7aaa2f79a9f2893784aca7692b9f2ce'
FROZEN = '43ba215e24a0c2847ee5b4760e489bac5b4c3f7f'
RUNTIME = 'b655560cb0c67a52669c86782fdb0695417872b68c1a9b26f88049607e1b5180'
PR = 'https://github.com/leo1oel/small-vlm/pull/41'
APPROVAL_URL = PR + '#issuecomment-6175574982'


def require(condition, label):
    if not condition:
        raise ValueError(label)


def load_validator():
    source = CONTROLLER.read_bytes()
    require(hashlib.sha256(source).hexdigest() == CONTROLLER_SHA,
            'reviewed submission controller changed')
    tree = ast.parse(source, filename=str(CONTROLLER))
    boundary = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Try))
    # The first top-level try begins validation/submission. Load only the exact
    # reviewed definitions above it; none of the submission tail is executed.
    prefix = ast.Module(body=tree.body[:boundary], type_ignores=[])
    namespace = {'__name__': 'reviewed_smoke2_replay_validation', '__file__': str(CONTROLLER)}
    exec(compile(prefix, str(CONTROLLER) + ':definitions-only', 'exec'), namespace)
    require(all(namespace[name] == value for name, value in {
        'CORE': CORE, 'RECORDED': RECORDED, 'FROZEN': FROZEN,
        'RUNTIME': RUNTIME, 'ATTEMPT': 'smoke2-local-a01',
        'PRECHECK_JOB': '7ffc512e9a2fd9b5', 'PRECHECK_ATTEMPT': 'smoke2-precheck-a01',
        'SMOKE1_JOB': '4d8253a5de242374',
    }.items()), 'reviewed controller identities')
    return namespace


def validate_approval(audit):
    require(all(audit.get(name) == value for name, value in {
        'schema': 'small-vlm-approval-audit/v1', 'status': 'passed',
        'pr': PR, 'runner': 'seed', 'approved_core': CORE,
        'recorded_commit': RECORDED, 'frozen_commit': FROZEN,
    }.items()), 'approval audit identities')
    require('exp:approved' in audit.get('labels', []), 'captain approval label')
    comment = audit.get('approval_comment', {})
    require(comment.get('author') == 'leo1oel'
            and comment.get('url') == APPROVAL_URL
            and CORE in comment.get('body', ''), 'captain approval comment')
    sync = audit.get('sync', {})
    require(sync.get('command') == (
        'VLM_RUNNER=seed uv run --no-project --with pyyaml python '
        'devtools/experiments.py sync --no-linear --no-wandb')
        and sync.get('exit_code') == 0 and sync.get('stdout') == 'no status changes\n'
        and sync.get('stderr') == '', 'actual idempotent sync audit')
    checks = audit.get('allowed_change_checks', [])
    for head in (RECORDED, FROZEN):
        matches = [item for item in checks if item.get('head') == head]
        require(len(matches) == 1 and matches[0].get('stdout') == '',
                'recorded/frozen allowed-path diff audit')


def publish_once(path, payload):
    # Hard-link publication is atomic and create-only, including when an
    # existing destination is a dangling symlink. Never replace a root gate.
    descriptor, temporary = tempfile.mkstemp(prefix='.prelaunch-gate-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temporary)


def main():
    os.umask(0o077)
    sys.dont_write_bytecode = True
    namespace = load_validator()
    gate_path = namespace['GATE']
    audit_path = namespace['PRECHECK_ROOT'] / 'approval-sync-audit.json'
    prior_gate_path = namespace['PRECHECK_ROOT'] / 'prelaunch-gate.json'
    require(not os.path.lexists(gate_path), 'replay gate already exists')
    namespace['unspent']()
    # Missing evidence stops immediately, before creating any file or directory.
    # Only the replay gate itself is virtual; every prerequisite remains real.
    real_sha, real_read = namespace['sha'], namespace['read']
    require(real_sha(audit_path) == AUDIT_SHA, 'approval audit SHA256')
    validate_approval(real_read(audit_path))
    require(real_sha(prior_gate_path) == namespace['PRECHECK_GATE_SHA'],
            'actual precheck root gate SHA256')
    prior_gate = real_read(prior_gate_path)
    approval = copy.deepcopy(prior_gate.get('approval_sync'))
    require(approval == {
        'status': 'passed', 'recorded_commit': RECORDED,
        'evidence': [{'path': str(audit_path), 'sha256': AUDIT_SHA}],
    }, 'actual precheck approval chain')
    smoke = real_read(namespace['SMOKE1'])
    precheck = real_read(namespace['PRECHECK'])
    require(smoke.get('status') == 'passed' and smoke.get('exit_code') == 0
            and precheck.get('status') == 'passed' and precheck.get('exit_code') == 0,
            'actual Smoke1 full300 and own precheck must have passed')
    smoke_sha = real_sha(namespace['SMOKE1'])
    require(smoke_sha == namespace['SMOKE1_SHA'], 'actual Smoke1 completion SHA256')
    precheck_sha = real_sha(namespace['PRECHECK'])
    data_sha = real_sha(namespace['DATA'])
    candidate = {
        'schema': 'small-vlm-merlin-smoke2-prelaunch/v1', 'status': 'passed',
        'mode': 'replay', 'approved_commit': CORE, 'launch_commit': FROZEN,
        'runtime_sha256': RUNTIME, 'data_receipt_sha256': data_sha,
        'smoke1_completion': str(namespace['SMOKE1']),
        'smoke1_completion_sha256': smoke_sha,
        'precheck_completion': str(namespace['PRECHECK']),
        'precheck_completion_sha256': precheck_sha,
        'approval_sync': approval,
    }
    payload = (json.dumps(candidate, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    gate_sha = hashlib.sha256(payload).hexdigest()

    def virtual_read(path):
        return copy.deepcopy(candidate) if Path(path) == gate_path else real_read(path)

    def virtual_sha(path):
        return gate_sha if Path(path) == gate_path else real_sha(path)

    namespace.update(read=virtual_read, sha=virtual_sha)
    checked = namespace['validate']()
    require(checked['gate_path'] == str(gate_path) and checked['gate_sha256'] == gate_sha
            and checked['smoke1_job_id'] == namespace['SMOKE1_JOB']
            and checked['smoke1_completion_sha256'] == smoke_sha
            and checked['precheck_job_id'] == namespace['PRECHECK_JOB']
            and checked['precheck_completion'] == str(namespace['PRECHECK'])
            and checked['precheck_completion_sha256'] == precheck_sha
            and checked['data_receipt_sha256'] == data_sha
            and checked['approval_sync'] == approval,
            'exact reviewed validator did not accept the candidate')
    require(hashlib.sha256(CONTROLLER.read_bytes()).hexdigest() == CONTROLLER_SHA,
            'reviewed controller changed during validation')
    for path in list(namespace['observed']):
        real_sha(path)
    namespace['unspent']()
    require(not os.path.lexists(gate_path), 'replay gate already exists')
    # Replay has not been submitted, so its attempt directory may not exist yet.
    # Create it only after the full actual-evidence validation above has passed.
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    namespace['unspent']()
    require(not os.path.lexists(gate_path), 'replay gate already exists')
    publish_once(gate_path, payload)
    print(json.dumps({
        'status': 'published', 'gate_path': str(gate_path), 'gate_sha256': gate_sha,
        'smoke1_job_id': namespace['SMOKE1_JOB'], 'smoke1_completion_sha256': smoke_sha,
        'precheck_job_id': namespace['PRECHECK_JOB'], 'precheck_completion_sha256': precheck_sha,
        'approval_audit_sha256': AUDIT_SHA, 'reviewed_controller_sha256': CONTROLLER_SHA,
    }, sort_keys=True), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        raise SystemExit('gate publication refused or incomplete (' + type(error).__name__
                         + '); inspect prerequisites and any existing gate before retry; '
                         'no job was submitted') from None
