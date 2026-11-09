"""Publish one reviewed closeout record batch; optional milestone comment; no scheduler actions."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from record_storage import read_record, verify

D = Path(__file__).parent
batch = sys.argv[1]
import re
assert re.fullmatch('[a-z0-9-]{3,64}', batch)
H = D / 'closeout-records' / batch
W = D / 'pr-101'
EXP = 'experiments/2026-11-07-twopass-reader'


def run(*args):
    return subprocess.check_output(args, cwd=W, text=True, stderr=subprocess.PIPE).strip()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


prepared = json.loads((H / 'preparation.json').read_text())
assert prepared['status'] == 'prepared-not-published'
assert run('git', 'rev-parse', 'HEAD') == prepared['previous']
assert run('git', 'branch', '--show-current') == prepared['branch']
assert run('git', 'ls-remote', 'origin', 'refs/heads/' + prepared['branch']).split()[0] == prepared['previous']
collection = json.loads((W / prepared['evidence'] / 'collection.json').read_text())
for name, identity in collection.items():
    verify(W / prepared['evidence'] / name, identity)
for name in collection:
    if name.endswith('-identity.json'):
        folder = name[:-len('-identity.json')]
        identities = json.loads(read_record(W / prepared['evidence'] / name)[0])
        for rel, identity in identities.items():
            target = W / EXP / 'setup' / ('merlin-' + folder) / rel
            verify(target, identity)
before_feedback = json.loads((H / 'feedback.json').read_text())
feedback = {}
for key, endpoint in {
    'pr': 'pulls/101', 'comments': 'issues/101/comments?per_page=100',
    'reviews': 'pulls/101/reviews?per_page=100',
    'reviewcomments': 'pulls/101/comments?per_page=100',
}.items():
    feedback[key] = json.loads(run('gh', 'api', 'repos/leo1oel/small-vlm/' + endpoint))
assert feedback['pr']['head']['sha'] == prepared['scientific_commit'] and feedback['pr']['merged'] is True
for key in ('comments', 'reviews', 'reviewcomments'):
    assert feedback[key] == before_feedback[key], 'Feedback changed: review it before publication'
assert not any(prepared['marker'] in row['body'] for row in feedback['comments'])
run('/tmp/small-vlm-sma66-20261109/a01/prep-venv/bin/python', 'devtools/experiments.py', 'check')
run('git', 'diff', '--check')
status_lines = subprocess.check_output(
    ['git', 'status', '--porcelain', '--untracked-files=all'], cwd=W, text=True).splitlines()
paths = [line[3:] for line in status_lines]
assert paths and all(path.startswith(EXP + '/') or path == 'experiments/README.md' for path in paths)
assert not run('git', 'diff', '--cached', '--name-only'), 'Unexpected staged work'
before = {path: sha((W / path).read_bytes()) for path in paths}
assert EXP + '/README.md' in before
template = (H / 'comment-template.md').read_text()
assert sha(template.encode()) == prepared['comment_template_sha256']
assert 'commit: ' + prepared['scientific_commit'] in (W / EXP / 'README.md').read_text()
with (H / 'publish.invoked').open('x') as stream:
    stream.write(datetime.datetime.now(datetime.timezone.utc).isoformat() + '\n')
run('git', 'add', '--', *paths)
assert set(run('git', 'diff', '--cached', '--name-only').splitlines()) == set(before)
for path, digest in before.items():
    assert sha(subprocess.check_output(['git', 'show', ':' + path], cwd=W)) == digest
run('git', '-c', 'core.commitGraph=false', '-c', 'user.name=Shuai Liu',
    '-c', 'user.email=76559926+choiszt@users.noreply.github.com',
    'commit', '-m', 'docs: record SMA-65 closeout ' + batch)
head = run('git', 'rev-parse', 'HEAD')
for path, digest in before.items():
    assert sha(subprocess.check_output(['git', 'show', head + ':' + path], cwd=W)) == digest
with (H / 'commit.json').open('x') as stream:
    json.dump(dict(head=head, previous=prepared['previous'], files=before), stream, indent=2)
    stream.write('\n')
run('git', 'push', '--no-thin', 'origin', 'HEAD:refs/heads/' + prepared['branch'])
assert run('git', 'ls-remote', 'origin', 'refs/heads/' + prepared['branch']).split()[0] == head
ref = json.loads(run('gh', 'api', 'repos/leo1oel/small-vlm/git/ref/heads/' + prepared['branch']))
assert ref['object']['sha'] == head and not run('git', 'status', '--porcelain')
with (H / 'push.json').open('x') as stream:
    json.dump(dict(head=head, ls_remote_verified=True, api_verified=True), stream, indent=2)
    stream.write('\n')
if not prepared['post_milestone']:
    receipt = dict(status='committed-without-comment', head=head, batch=batch,
                   job_ids=prepared['job_ids'], milestone_comment_posted=False)
    (H / 'publication.json').open('x').write(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))
    sys.exit(0)
comments = json.loads(run('gh', 'api', 'repos/leo1oel/small-vlm/issues/101/comments?per_page=100'))
assert comments == feedback['comments'], 'New comments after push: review before posting'
body = template.replace('@EVIDENCE@', 'https://github.com/leo1oel/small-vlm/blob/' + head + '/' + prepared['evidence'])
assert '@EVIDENCE@' not in body and body.startswith('🤖 seed (runner seed)\n')
(H / 'comment-body.md').open('x').write(body)
request = H / 'comment-request.json'
request.open('x').write(json.dumps({'body': body}))
posted = json.loads(run('gh', 'api', '--method', 'POST', 'repos/leo1oel/small-vlm/issues/101/comments', '--input', str(request)))
readback = json.loads(run('gh', 'api', 'repos/leo1oel/small-vlm/issues/comments/' + str(posted['id'])))
assert readback['body'] == body
receipt = dict(id=posted['id'], url=posted['html_url'], created_at=posted['created_at'],
               head=head, body_sha256=sha(body.encode()), exact_readback=True)
with (H / 'comment.json').open('x') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(receipt))
