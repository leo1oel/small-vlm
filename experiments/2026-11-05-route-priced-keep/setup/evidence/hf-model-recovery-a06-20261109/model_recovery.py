"""Validate the missing-only delivery partition; never reopen accepted source files."""
import hashlib
import json
from pathlib import Path
import re
import traceback

PREFIX = 'delivery-20261108-a01/'
REPO = 'funnyhappy2/small-vlm-checkpoints'
PRIOR_SHA = '6ac052d6f7890112f232980400e9c105dc1cf066fc8e4efd4603e259bec9c821'
PROGRESS_SHA = 'c3afc6e7d9ab0eb11b6ad79ebe8c9341604aaa3597b0efd790d258e3c94d353f'
HEAD = '48fff89de20f42ade629cff330102feafe670e13'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(root, cfg):
    root = Path(root)
    full = json.loads((root / 'FULL_PLAN.json').read_text())
    plan = json.loads((root / 'PLAN.json').read_text())
    previous = json.loads((root / 'previous-accepted-models.json').read_text())
    rec = json.loads((root / 'hf-reconciliation.json').read_text())
    prior = root / 'previous-completion.json'
    assert sha(prior) == cfg['prior_completion_sha256'] == PRIOR_SHA
    failure = json.loads(prior.read_text())
    assert failure['status'] == 'failed' and failure['error_class'] == 'RuntimeError'
    assert {'preupload_lfs_files', '_wrapped_lfs_upload'} <= {x['function'] for x in failure['frames']}
    assert any(c['error_class']=='IntegrityFailure' and any(f['file']=='bounded_lfs.py' and f['function']=='_sorted_urls' for f in c['frames']) for c in failure['cause_chain'])
    assert sha(root/'previous-accepted-models.json') == PROGRESS_SHA
    assert previous['uploaded_this_attempt_bytes'] == 0
    layout=json.loads((root/'lfs-layout-a04.json').read_text())
    assert layout['status']=='passed' and layout['private'] and layout['revision']==HEAD
    assert (layout['upload_info_size'],layout['chunk_size'],layout['expected_parts'],layout['received_parts'])==(3810743108,16000000,239,239)
    assert layout['numeric_part_keys']==[f'{i:05d}' for i in range(1,240)]
    assert layout['signed_part_numbers']==[[i] for i in range(1,240)]
    assert layout['unique_endpoints'] and layout['all_https'] and layout['contiguous_from_one']
    assert layout['upload_body_bytes']==layout['commits']==layout['source_bytes_read']==0
    assert layout['raw_response_persisted'] is False
    assert any(x['sha256']==layout['object_sha256'] and x['bytes']==layout['upload_info_size'] for x in plan['batches'][0]['files'])
    assert plan['scope'] == full['scope']
    expected = {b['id']: b for b in full['batches']}
    assert len(expected) == len(full['batches']) == 65
    assert sum(len(b['files']) for b in expected.values()) == 685
    assert sum(x['bytes'] for b in expected.values() for x in b['files']) == 231014461779
    originals = [x for b in expected.values() for x in b['files'] if x.get('source_stat') is not None]
    assert len(originals) == 620 and sum(x['bytes'] for x in originals) == 231014301023
    assert previous['batches_completed'] == len(previous['results']) == 49
    assert previous['uploaded_and_full_readback_bytes'] == 169616895212
    accepted = set()
    total = 0
    for result in previous['results']:
        name = result['batch']
        assert name in expected and name not in accepted
        accepted.add(name)
        assert result['repo'] == REPO and result['kind'] == 'model' and result['private'] is True
        assert re.fullmatch('[0-9a-f]{40}', result['revision'])
        want = {PREFIX + x['relative']: x for x in expected[name]['files']}
        got = {x['path']: x for x in result['files']}
        assert len(got) == len(result['files']) and set(got) == set(want)
        for path, entry in got.items():
            assert entry['bytes'] == want[path]['bytes'] and entry['sha256'] == want[path]['sha256']
            assert entry['full_remote_readback'] is True and entry['revision'] == result['revision']
            total += entry['bytes']
    assert total == previous['uploaded_and_full_readback_bytes']
    missing = [b for b in full['batches'] if b['id'] not in accepted]
    assert plan['batches'] == missing and len(missing) == 16
    assert all(b['kind'] == 'model' and 'committed_revision' not in b for b in missing)
    assert sum(len(b['files']) for b in missing) == 160
    size = sum(x['bytes'] for b in missing for x in b['files'])
    assert size == 61397566567 == cfg['payload_bytes'] == cfg['new_payload_bytes']
    assert size + total == 231014461779
    assert rec['status'] == 'reconciled' and rec['private'] is True and rec['revision'] == HEAD
    assert rec['accepted_batches'] == 49 and rec['accepted_bytes'] == total
    assert rec['remaining_batches'] == 16 and rec['remaining_bytes'] == size
    assert rec['unaccepted_committed_files'] == 0 and rec['failed_batch_committed'] is False
    assert rec['tree_matches_accepted_paths_sizes_and_lfs_shas'] is True
    assert previous['results'][-1]['revision'] == HEAD
    assert (cfg['nas_streams'], cfg['hf_streams'], cfg['hf_put_streams']) == (4, 2, 8)
    proof = json.loads((root / 'bounded-lfs-validation.json').read_text())
    assert proof['status'] == 'passed' and proof['tests'] == 27 and proof['max_actual_http_puts'] == 8
    assert proof['real_hf_writes'] == proof['scheduler_calls'] == proof['credential_reads'] == 0
    assert sha(root / 'bounded_lfs.py') == proof['files']['bounded_lfs.py']
    return previous, plan


def prior_is_terminal(root, cfg):
    root = Path(root)
    actual = Path(cfg['prior_control']) / 'completion.json'
    assert sha(actual) == sha(root / 'previous-completion.json') == PRIOR_SHA
    assert sha(Path(cfg['prior_control']) / 'progress.json') == sha(root / 'previous-accepted-models.json')


def verify_live_tree(api, previous, plan):
    """Small metadata only. Retain the fixed-revision full readback evidence for 49."""
    info = api.repo_info(REPO, repo_type='model')
    assert info.private and info.sha == HEAD, 'repository changed after reconciliation'
    accepted = {x['path']: x for r in previous['results'] for x in r['files']}
    missing = {PREFIX + x['relative'] for b in plan['batches'] for x in b['files']}
    names = set(api.list_repo_files(REPO, repo_type='model', revision=HEAD))
    assert names - {'.gitattributes'} == set(accepted) and not (names & missing)
    paths = sorted(accepted)
    seen = set()
    for offset in range(0, len(paths), 100):
        for row in api.get_paths_info(REPO, paths[offset:offset+100], repo_type='model', revision=HEAD):
            assert row.path in accepted and row.path not in seen
            seen.add(row.path)
            assert row.size == accepted[row.path]['bytes']
            if row.lfs is not None:
                actual = row.lfs.get('sha256') if isinstance(row.lfs, dict) else row.lfs.sha256
                assert actual == accepted[row.path]['sha256']
    assert seen == set(accepted)
    return dict(repo=REPO, private=True, revision=HEAD, accepted_batches=49,
                accepted_files=len(seen), missing_batches=16, missing_files=len(missing),
                accepted_sources_reopened=0, accepted_files_reuploaded=0)


def public_error(error):
    """Never include exception messages, source lines, URLs or response bodies."""
    chain = []
    seen = set()
    current = error
    while current is not None and id(current) not in seen and len(chain) < 12:
        seen.add(id(current))
        status = getattr(getattr(current, 'response', None), 'status_code', None)
        chain.append(dict(error_class=type(current).__name__,
                          http_status=status if isinstance(status, int) else None,
                          frames=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name)
                                  for f in traceback.extract_tb(current.__traceback__)]))
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return dict(status='failed', **chain[0], cause_chain=chain,
                action='preserve accepted receipts and reconcile; no automatic resubmission')
