"""Offline original CAPEval imports and full 300-image preparation; zero API calls."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys
import requests


def deny_network(*args, **kwargs):
    raise AssertionError('network prohibited in judge input preflight')


requests.sessions.Session.request = deny_network
benchmark, captions, output = map(Path, sys.argv[1:])
assert not output.exists()
sys.path.insert(0, str(benchmark))
from capeval.metrics.aggregate import cmd_metrics
from capeval.metrics.report import cmd_report
from capeval.score.evaluate import build_single_pass_user_prompt, normalize_verdict_list, parse_single_pass_json
from capeval.score.io import SINGLE_PASS_SYSTEM, iter_jsonl
from capeval.score.prepare import cmd_prepare

source = captions.read_bytes()
cmd_prepare(argparse.Namespace(output_dir=str(output), image_root=str(benchmark/'data/image'),
                               gt_jsonl=str(benchmark/'data/gt_caption.jsonl'),
                               checklist_jsonl=str(benchmark/'data/checklist.jsonl'),
                               caption_paths=[str(captions)], model_name='offline-preflight'))
rows = list(iter_jsonl(str(output/'prepared.jsonl')))
assert len(rows) == 300 and len({r['image_id'] for r in rows}) == 300
# Match the approved evaluator's exact prepared-item schema.
items = sum(len(r['checklist_items']) for r in rows)
assert items == 14965
assert captions.read_bytes() == source
receipt = {'at':datetime.datetime.now(datetime.timezone.utc).isoformat(), 'status':'passed',
           'images':len(rows), 'items':items, 'api_calls':0, 'gpu_computation':False,
           'captions_sha256':hashlib.sha256(source).hexdigest(),
           'prepared_sha256':hashlib.sha256((output/'prepared.jsonl').read_bytes()).hexdigest()}
(output/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
