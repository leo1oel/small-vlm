"""Bounded small evidence commit through the pinned SDK's upload-mode negotiation."""
import base64
from importlib.metadata import version
import json
import re

from huggingface_hub import CommitOperationAdd

PREFIX = 'delivery-20261108-a01/increments/SMA-65-smoke-a04-20261108T1318Z/'
NAMES = {PREFIX + name for name in ('AZURE_RETURN.json', 'MANIFEST.json', 'smoke-evidence.tar.gz')}


def commit(sdk, repo, body):
    assert version('huggingface-hub') == '1.30.0'
    assert repo == 'funnyhappy2/small-vlm-results'
    rows = [json.loads(row) for row in body.splitlines()]
    assert 2 <= len(rows) <= 4 and rows[0]['key'] == 'header'
    header = rows[0]['value']
    assert re.fullmatch('[0-9a-f]{40}', header['parentCommit'])
    seen = set()
    operations = []
    total = 0
    for row in rows[1:]:
        assert row['key'] == 'file'
        value = row['value']
        path = value['path']
        assert path in NAMES and path not in seen and value['encoding'] == 'base64'
        seen.add(path)
        raw = base64.b64decode(value['content'], validate=True)
        total += len(raw)
        assert total < 8 << 20
        operations.append(CommitOperationAdd(path_in_repo=path, path_or_fileobj=raw))
    # create_commit negotiates regular vs LFS per file. The pinned SDK defaults
    # _send_commit(retry_on_error=False); an uncertain commit is never replayed.
    result = sdk.create_commit(repo_id=repo, repo_type='dataset', operations=operations,
                               revision='main', parent_commit=header['parentCommit'],
                               commit_message=header['summary'],
                               commit_description=header.get('description', ''), num_threads=1)
    return {'commitOid': result.oid}
