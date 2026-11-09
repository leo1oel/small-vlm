"""Record newly submitted prescribed SMA65 closeout jobs; never submit a job."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess

from closeout_selection import select
from record_storage import preserve

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('batch')
parser.add_argument('--feedback', type=Path, required=True)
parser.add_argument('--post-milestone', action='store_true')
args = parser.parse_args()
assert re.fullmatch('[a-z0-9-]{3,64}', args.batch)
D = Path(__file__).parent
W = D / 'pr-101'
EXP = 'experiments/2026-11-07-twopass-reader'
SCIENCE = '16c9545e2cf2d8aaddb06c108df1efe47bf97608'
BRANCH = 'exp/sma-65-2026-11-07-twopass-reader'
REPORT = D / 'closeout-records' / args.batch
MARKER = '<!-- seed-sma65-closeout-' + args.batch + ' -->'
KINDS = {'posteval-a02': 'eval', 'return-a02': 'checkpoint-return',
         'cost-a02': 'inference-cost', 'final-judge-a02': 'judge', 'compare-a03': 'compare',
         'wandb-a01': 'wandb-upload'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def run(*command):
    return subprocess.check_output(command, cwd=W, text=True, stderr=subprocess.PIPE).strip()


assert not REPORT.exists()
old = run('git', 'rev-parse', 'HEAD')
assert run('git', 'branch', '--show-current') == BRANCH and not run('git', 'status', '--porcelain')
assert run('git', 'ls-remote', 'origin', 'refs/heads/' + BRANCH).split()[0] == old
assert not run('git', 'diff', '--name-only', SCIENCE, old, '--', '.', ':!experiments')
spec = W / EXP / 'README.md'
before = spec.read_text()
known = {json.loads(line[4:])['id'] for line in before.splitlines() if line.startswith('  - {')}
new = []
for path in sorted((D / 'submissions').glob('*/*/submission.json')):
    kind, key = path.parent.parent.name, path.parent.name
    if kind not in KINDS:
        continue
    record = json.loads(path.read_text())
    assert record['status'] == 'submitted'
    receipt = record['receipt']
    if receipt['job_id'] in known:
        continue
    folder, stem = select(kind, key)
    package = D / folder
    config = package / 'configs' / (stem + '.json')
    manifest = package / 'manifests' / (stem + '.yaml')
    cfg = json.loads(config.read_text())
    assert receipt['head'] == cfg['head'] == SCIENCE
    assert cfg['experiment'] == '2026-11-07-twopass-reader'
    assert sha(config.read_bytes()) == receipt['config_sha256']
    assert sha(manifest.read_bytes()) == receipt['manifest_sha256']
    assert record['control'] == cfg['control'] and Path(cfg['control']).name == stem
    assert re.fullmatch('[0-9a-f]{16}', receipt['job_id'])
    budget = json.loads((path.parent / 'nas-budget-release.json').read_text())
    assert budget['status'] == 'passed' and budget['source_pools_after_submission'] <= 2
    assert budget['total_source_streams'] <= 16
    new.append(dict(kind=kind, key=key, folder=folder, stem=stem, config=cfg,
                    submission=record, receipt_path=path, package=package))
assert new, 'No new actual submissions to record'
assert len({row['submission']['receipt']['job_id'] for row in new}) == len(new)
feedback = {}
reviewed = json.loads(args.feedback.read_text())['prs']['101']
for key, endpoint in {
    'pr': 'pulls/101', 'comments': 'issues/101/comments?per_page=100',
    'reviews': 'pulls/101/reviews?per_page=100', 'reviewcomments': 'pulls/101/comments?per_page=100',
}.items():
    feedback[key] = json.loads(run('gh', 'api', 'repos/leo1oel/small-vlm/' + endpoint))
assert feedback['pr']['head']['sha'] == SCIENCE and feedback['pr']['merged'] is True
for key in ('comments', 'reviews', 'reviewcomments'):
    assert len(feedback[key]) < 100 and feedback[key] == reviewed[key]
assert not any(MARKER in row['body'] for row in feedback['comments'])
REPORT.mkdir(parents=True)
(REPORT / 'feedback.json').write_text(json.dumps(feedback, indent=2) + '\n')
relative = EXP + '/setup/evidence/' + args.batch
destination = W / relative
destination.mkdir(parents=True, exist_ok=False)
collection = {}


for folder in sorted({row['folder'] for row in new}):
    package = D / folder
    mirror = W / EXP / 'setup' / ('merlin-' + folder)
    identities = {}
    for source in sorted(package.rglob('*')):
        if not source.is_file() or {'__pycache__', '.pytest_cache'} & set(source.parts):
            continue
        assert '.private.' not in source.name and source.name not in ('token', 'credentials')
        rel = source.relative_to(package)
        identities[str(rel)] = preserve(source, mirror / rel)
    raw = (json.dumps(identities, indent=2) + '\n').encode()
    target = folder + '-identity.json'
    (destination / target).write_bytes(raw)
    collection[target] = dict(bytes=len(raw), sha256=sha(raw))
for row in new:
    for name in ('submission.json', 'nas-budget-release.json'):
        target = row['stem'] + '-' + name
        collection[target] = preserve(row['receipt_path'].parent / name, destination / target)
    deployment = D / ('deployment-' + row['kind'] + '.json')
    target = row['kind'] + '-deployment.json'
    if target not in collection:
        collection[target] = preserve(deployment, destination / target)
(destination / 'collection.json').write_text(json.dumps(collection, indent=2) + '\n')
lines = before.splitlines()
last = max(i for i, line in enumerate(lines) if line.startswith('  - {'))
joblines = ['  - ' + json.dumps(dict(id=row['submission']['receipt']['job_id'],
             arm=row['config']['arm'], kind=KINDS[row['kind']])) for row in new]
lines[last + 1:last + 1] = joblines
index = next(i for i, line in enumerate(lines) if line.startswith('  progress: '))
lines[index] = '  progress: ' + json.dumps(
    'Both formal arms completed 22,667 steps and passed their anchors and gradient checks. '
    'Latest receipt-backed closeout submissions: ' + ', '.join(sorted({KINDS[row['kind']] for row in new})) + '. '
    'Submission alone does not establish completed held-out metrics, model returns, W&B synchronization or comparisons; '
    'scientific conclusions require the complete prescribed result set.')
after = '\n'.join(lines) + '\n'
labels = [row['stem'] + ' / ' + row['submission']['receipt']['job_id'] for row in new]
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
after += ('\n- ' + now[:10] + ' (' + now + '): submitted once the following prescribed closeout jobs: ' +
          '; '.join('`' + label + '`' for label in labels) + '. The native receipts and exact config/manifest identities '
          'are recorded under [this batch](setup/evidence/' + args.batch + '/collection.json). '
          'The mirrored operational packages include validated prepared configurations; only actual receipt-backed '
          'submissions are added to jobs. This records submission, not worker start or completion. '
          'The scientific checkout stays at `16c9545e`; settings, retained checkpoints and evaluation paths are unchanged. '
          'Model returns exclude optimizer state. Any W&B synchronization is limited to the two completed formal '
          'training records, with the original run IDs and public readbacks; it performs no training or evaluation. '
          'Each queued preparation reserves capacity, with at most two bulk '
          'preparation pools and sixteen total source readers; healthy jobs are not restarted.\n')
for key in ('answer', 'meaning', 'needs_decision'):
    assert next(line for line in before.splitlines() if line.startswith('  ' + key + ':')) == next(
        line for line in after.splitlines() if line.startswith('  ' + key + ':'))
spec.write_text(after)
run('/tmp/small-vlm-sma66-20261109/a01/prep-venv/bin/python', 'devtools/experiments.py', 'render')
run('/tmp/small-vlm-sma66-20261109/a01/prep-venv/bin/python', 'devtools/experiments.py', 'check')
body = ('🤖 seed (runner seed)\n\n**SMA-65 closeout submissions started:** ' +
        '; '.join('`' + label + '`' for label in labels) + '. Each was submitted once; no worker start or completion '
        'is claimed from the submission receipt. [Receipts and package identities](@EVIDENCE@/collection.json).\n\n'
        'Both formal arms have completed 22,667 steps. These jobs use the retained checkpoints at approved `16c9545e` '
        'and the prescribed evaluation/return settings; scientific conclusions follow validated held-out metrics and '
        'paired comparisons. Azure model returns exclude optimizer state; W&B synchronization, when listed above, '
        'only transfers the two completed formal training records and verifies their original run IDs.\n\n' + MARKER + '\n')
(REPORT / 'comment-template.md').write_text(body)
record = dict(status='prepared-not-published', previous=old, branch=BRANCH, scientific_commit=SCIENCE,
              evidence=relative, marker=MARKER, batch=args.batch, post_milestone=args.post_milestone,
              job_ids=[row['submission']['receipt']['job_id'] for row in new],
              comment_template_sha256=sha(body.encode()))
(REPORT / 'preparation.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
