#!/usr/bin/env python3
"""Publish one PR41 precheck gate after actual upstream evidence; never submit."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

CONTROLLER = Path('/tmp/small-vlm-submit-smoke2-precheck-a01.py')
CONTROLLER_SHA = '49ceb91fc581a137434622cc1b95bce28de4a4a4e8f8676c936a048665485b1c'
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
    # The reviewed prefix contains imports, constants and function definitions.
    # Its first top-level try starts validation/submission: none of it is run.
    prefix = ast.Module(body=tree.body[:boundary], type_ignores=[])
    namespace = {'__name__': 'reviewed_smoke2_validation', '__file__': str(CONTROLLER)}
    exec(compile(prefix, str(CONTROLLER) + ':definitions-only', 'exec'), namespace)
    require(all(namespace[name] == value for name, value in {
        'CORE': CORE, 'RECORDED': RECORDED, 'FROZEN': FROZEN,
        'RUNTIME': RUNTIME, 'ATTEMPT': 'smoke2-precheck-a01',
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
    # Same-directory hard link publishes all bytes atomically and refuses an
    # existing destination, including a dangling symlink. Never replace a gate.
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
    audit_path = namespace['ROOT'] / 'approval-sync-audit.json'
    require(not os.path.lexists(gate_path), 'prelaunch gate already exists')
    namespace['unspent']()
    # Read actual prerequisites now; missing evidence stops without polling or
    # creating any file. The exact validator below verifies their full chain.
    real_sha, real_read = namespace['sha'], namespace['read']
    require(real_sha(audit_path) == AUDIT_SHA, 'approval audit SHA256')
    validate_approval(real_read(audit_path))
    smoke_sha = real_sha(namespace['SMOKE1'])
    data_sha = real_sha(namespace['DATA'])
    candidate = {
        'schema': 'small-vlm-merlin-smoke2-prelaunch/v1', 'status': 'passed',
        'mode': 'precheck', 'approved_commit': CORE, 'launch_commit': FROZEN,
        'runtime_sha256': RUNTIME, 'data_receipt_sha256': data_sha,
        'smoke1_completion': str(namespace['SMOKE1']),
        'smoke1_completion_sha256': smoke_sha,
        'approval_sync': {
            'status': 'passed', 'recorded_commit': RECORDED,
            'evidence': [{'path': str(audit_path), 'sha256': AUDIT_SHA}],
        },
    }
    payload = (json.dumps(candidate, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    gate_sha = hashlib.sha256(payload).hexdigest()

    def virtual_read(path):
        return copy.deepcopy(candidate) if Path(path) == gate_path else real_read(path)

    def virtual_sha(path):
        return gate_sha if Path(path) == gate_path else real_sha(path)

    namespace.update(read=virtual_read, sha=virtual_sha)
    checked = namespace['validate']()
    require(checked['gate_sha256'] == gate_sha
            and checked['smoke1_completion_sha256'] == smoke_sha
            and checked['data_receipt_sha256'] == data_sha
            and checked['approval_sync'] == candidate['approval_sync'],
            'exact reviewed validator did not accept the candidate')
    require(hashlib.sha256(CONTROLLER.read_bytes()).hexdigest() == CONTROLLER_SHA,
            'reviewed controller changed during validation')
    # Recheck every actual file read by the validator immediately before publish.
    for path in list(namespace['observed']):
        real_sha(path)
    namespace['unspent']()
    require(not os.path.lexists(gate_path), 'prelaunch gate already exists')
    publish_once(gate_path, payload)
    print(json.dumps({
        'status': 'published', 'gate_path': str(gate_path), 'gate_sha256': gate_sha,
        'smoke1_job_id': namespace['SMOKE1_JOB'], 'smoke1_completion_sha256': smoke_sha,
        'approval_audit_sha256': AUDIT_SHA, 'reviewed_controller_sha256': CONTROLLER_SHA,
    }, sort_keys=True), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        raise SystemExit('gate publication refused or incomplete (' + type(error).__name__
                         + '); inspect prerequisites and any existing gate before retry; '
                         'no job was submitted') from None
