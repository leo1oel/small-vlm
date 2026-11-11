"""Narrow adapter around the approved offline W&B uploader.

This is not a launcher. A future CPU worker must stage the two opaque records,
verify the accepted formal receipts and runtime, then pass its public configuration.
No original log directories are read, copied or passed to the uploader.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

HEAD = '16c9545e2cf2d8aaddb06c108df1efe47bf97608'
EXPERIMENT = '2026-11-07-twopass-reader'
ENTITY = 'leonardo666-tsinghua-university'
PROJECT = 'small-vlm'
RUNS = {
    'n-twopass': ('7doy3ddl', '954b22233fd0d32b', 1.3352519273757935),
    'n-twopass-sep': ('4rhx16di', '986e54cf8bd6a664', 1.3259445428848267),
}
QUERY = '''query ExactCompletedRun($project: String!, $entity: String!, $name: String!) {
  project(name: $project, entityName: $entity) {
    internalId
    run(name: $name) {
      name displayName group state commit historyLineCount config summaryMetrics
    }
  }
}'''


class ObservationUnknown(RuntimeError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ObservationUnknown('redirect')


def remote_run(run_id, api_key, opener=None):
    if run_id not in {r[0] for r in RUNS.values()}:
        raise ValueError('unapproved run')
    payload = json.dumps({'query': QUERY, 'variables': {
        'project': PROJECT, 'entity': ENTITY, 'name': run_id,
    }}).encode()
    request = urllib.request.Request('https://api.wandb.ai/graphql', data=payload,
        headers={'Content-Type': 'application/json', 'Authorization': 'Basic '+
                 base64.b64encode(('api:'+api_key).encode()).decode()}, method='POST')
    opener = opener or urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(request, timeout=60) as response:
            if response.status != 200:
                raise ObservationUnknown('HTTP status')
            raw = response.read(1048577)
        if len(raw) > 1048576:
            raise ObservationUnknown('response size')
        result = json.loads(raw)
        if result.get('errors'):
            raise ObservationUnknown('GraphQL error')
        project = (result.get('data') or {}).get('project')
        if not project or not project.get('internalId') or 'run' not in project:
            raise ObservationUnknown('project access')
        run = project['run']
        if run is None:
            return None
        if run.get('name') != run_id:
            raise ObservationUnknown('run identity')
        return run
    except ObservationUnknown:
        raise
    except Exception:
        # Exception messages and response bodies may contain private request data.
        raise ObservationUnknown('readback transport or decoding') from None


def decoded(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ObservationUnknown('invalid run metadata')
    return value


def public_identity(run, arm, require_annotation):
    run_id, native_job, expected_ce = RUNS[arm]
    summary = decoded(run.get('summaryMetrics'))
    config = decoded(run.get('config'))
    config = {k: v.get('value') if isinstance(v, dict) and 'value' in v else v
              for k, v in config.items()}
    if (run.get('name') != run_id or run.get('state') != 'finished'
            or run.get('commit') not in (None, '', HEAD)
            or type(run.get('historyLineCount')) is not int
            or run['historyLineCount'] < 22667
            or summary.get('train/global_step') != 22667):
        raise ObservationUnknown('incomplete remote training record')
    ce = summary.get('train/caption_two_pass_ce')
    if not isinstance(ce, (int, float)) or not math.isfinite(ce) or ce != expected_ce:
        raise ObservationUnknown('final metric identity')
    # Existing contradictory provenance never becomes a successful upload through annotation.
    expected = {'vlm/experiment': EXPERIMENT, 'vlm/arm': arm, 'vlm/runner': 'seed',
                'vlm/cluster': 'merlin', 'vlm/git_commit': HEAD,
                'vlm/slurm_job_id': native_job}
    for key, value in expected.items():
        if config.get(key) not in (None, '', value):
            raise ObservationUnknown('conflicting remote provenance')
        if require_annotation and config.get(key) != value:
            raise ObservationUnknown('missing remote provenance')
    if require_annotation and (run.get('group') != EXPERIMENT
            or run.get('displayName') != EXPERIMENT+'/'+arm):
        raise ObservationUnknown('missing remote label')
    return {'arm': arm, 'run_id': run_id, 'state': 'finished',
            'history_rows': run['historyLineCount'], 'global_step': 22667,
            'caption_two_pass_ce': ce, 'head': HEAD, 'native_training_job': native_job,
            'url': f'https://wandb.ai/{ENTITY}/{PROJECT}/runs/{run_id}'}


def native_runner(allowed_directory, receipt, runner=subprocess.run):
    allowed_directory = Path(allowed_directory)

    def invoke(args, **kwargs):
        expected = [sys.executable, '-m', 'wandb', 'sync', '--entity', ENTITY,
                    '--project', PROJECT, '--no-sync-tensorboard', str(allowed_directory)]
        if args != expected:
            raise ValueError('unexpected native uploader command')
        native_receipt = Path(receipt).with_name(Path(receipt).name.replace('-sync-invoked.json', '-native-readonly.json'))
        command = [sys.executable, str(Path(__file__).with_name('native_sync_readonly.py')),
                   str(allowed_directory), str(native_receipt)]
        # Do not read native stdout/stderr or the SDK's private log files.
        with Path(receipt).open('x') as handle:
            json.dump({'at': dt.datetime.now(dt.timezone.utc).isoformat(),
                       'scope': 'one exact staged offline run', 'directory': str(allowed_directory),
                       'skip_console': True, 'sync_tensorboard': False}, handle)
            handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
        completed = runner(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=False, timeout=7200)
        if completed.returncode == 0:
            native = json.loads(native_receipt.read_text())
            assert native['status'] == 'passed' and native['datastore_readonly_scans'] == 1
            assert native['strict_file_identity_preserved'] and not native['thread_or_main_errors']
        return subprocess.CompletedProcess(args, completed.returncode, '', '')

    return invoke


def sync_one(arm, directory, evidence, api_key, uploader_module, api, observe=remote_run):
    run_id, job_id, _ = RUNS[arm]
    directory, evidence = Path(directory), Path(evidence)
    assert directory.is_dir() and not directory.is_symlink()
    assert (directory/f'run-{run_id}.wandb').is_file()
    assert not (directory/'logs').exists() and not (directory/'files').exists()
    # The caller has fully SHA-verified the single opaque local file and all formal gates.
    before = observe(run_id, api_key)
    uploaded = False
    uploader = uploader_module.Uploader(api=api, entity=ENTITY, project=PROJECT,
        run=native_runner(directory, evidence/f'{arm}-sync-invoked.json'))
    if before is None:
        offline = uploader_module.OfflineRun(path=directory, run_id=run_id,
                                             job_id=job_id, label=arm)
        uploader.sync(offline)
        uploaded = True
        before = observe(run_id, api_key)
        if before is None:
            raise ObservationUnknown('upload result not visible')
    public_identity(before, arm, require_annotation=False)
    provenance = {'vlm/experiment': EXPERIMENT, 'vlm/arm': arm, 'vlm/cluster': 'merlin',
                  'vlm/runner': 'seed', 'vlm/git_commit': HEAD, 'vlm/slurm_job_id': job_id}
    with (evidence/f'{arm}-annotation-invoked.json').open('x') as handle:
        json.dump({'run_id': run_id, 'provenance': provenance}, handle)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    uploader.annotate(run_id, EXPERIMENT+'/'+arm, EXPERIMENT,
        [EXPERIMENT, 'arm:'+arm, 'runner:seed', 'cluster:merlin'], provenance)
    after = observe(run_id, api_key)
    if after is None:
        raise ObservationUnknown('annotated result not visible')
    result = public_identity(after, arm, require_annotation=True)
    result.update(status='passed', native_sync_invoked=uploaded, private_logs_read=False,
                  original_files_modified=False, training_replayed=False)
    with (evidence/f'{arm}-wandb-readback.json').open('x') as handle:
        json.dump(result, handle, indent=2); handle.write('\n')
    return result
