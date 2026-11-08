"""Publish small acceptance metadata once; reconcile an uncertain commit before retry."""
import base64
import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

TARGETS = {'funnyhappy2/small-vlm-results', 'leo66666/small-vlm-resume-states'}
PREFIX = 'delivery-20261108-a01/acceptance/'
INCREMENT_PREFIX = 'delivery-20261108-a01/increments/SMA-65-smoke-a04-20261108T1318Z/'
LIMIT = 8 << 20


def digest(data):
    return hashlib.sha256(data).hexdigest()


def publish(api, repo, payloads, control, replacements=None):
    """API methods: info(repo,revision=None), read(repo,revision,path), commit(repo,body), quota()."""
    assert repo in TARGETS and payloads and sum(map(len, payloads.values())) < LIMIT
    assert all(isinstance(value, bytes) for value in payloads.values())
    replacements = replacements or {}
    assert set(replacements) <= set(payloads)
    for name, data in payloads.items():
        path = PurePosixPath(name)
        assert not path.is_absolute() and '..' not in path.parts
        assert name.startswith((PREFIX, INCREMENT_PREFIX)) or name == 'README.md'
        assert not re.search(rb'(?:hf_|ops_)[A-Za-z0-9_-]{24,}', data)
    control = Path(control)
    control.mkdir(parents=True, exist_ok=False)
    info = api.info(repo)
    assert info['private'] is True and info['id'] == repo
    assert re.fullmatch('[0-9a-f]{40}', info['sha'])
    quota = api.quota()
    reserve = 20_000_000_000 if repo.startswith('funnyhappy2/') else 0
    assert quota['private_limit_bytes'] - quota['used_bytes'] >= reserve + sum(map(len, payloads.values()))
    names = {row['rfilename'] for row in info['siblings']}
    operations = []
    for name, data in sorted(payloads.items()):
        if name in names:
            old = api.read(repo, info['sha'], name)
            if old == data:
                continue
            assert name in replacements and digest(old) == replacements[name], 'unexpected existing contents'
        else:
            assert name not in replacements, 'expected replacement file is absent'
        operations.append(dict(key='file', value=dict(path=name, content=base64.b64encode(data).decode(), encoding='base64')))
    claim = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), repo=repo,
                 parent=info['sha'], files=[dict(path=name, bytes=len(data), sha256=digest(data))
                                          for name, data in sorted(payloads.items())],
                 operations=len(operations), outcome='unknown-until-receipt')
    with (control / 'commit-attempt.json').open('x') as stream:
        json.dump(claim, stream, indent=2)
    revision = info['sha']
    if operations:
        header = dict(key='header', value=dict(summary='Publish verified small-vlm delivery index',
                                              description='', parentCommit=info['sha']))
        body = b''.join(json.dumps(row).encode() + b'\n' for row in [header] + operations)
        revision = api.commit(repo, body)['commitOid']  # Deliberately no commit retry.
        assert re.fullmatch('[0-9a-f]{40}', revision)
        with (control / 'commit-response.json').open('x') as stream:
            json.dump(dict(repo=repo, revision=revision), stream)
    verified = api.info(repo, revision)
    assert verified['private'] is True and verified['sha'] == revision
    rows = []
    for name, data in sorted(payloads.items()):
        result = api.read(repo, revision, name)
        assert len(result) == len(data) and digest(result) == digest(data), 'metadata readback mismatch'
        rows.append(dict(path=name, bytes=len(data), sha256=digest(data), revision=revision,
                         full_remote_readback=True))
    receipt = dict(status='passed', repo=repo, private=True, revision=revision, files=rows,
                   full_fixed_revision_byte_sha_readback=True, source_large_bytes_read=0)
    with (control / 'completion.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    return receipt
