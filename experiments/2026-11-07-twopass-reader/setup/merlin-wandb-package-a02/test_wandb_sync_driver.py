import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

import wandb_sync_driver as driver


def remote(arm='n-twopass', annotated=False):
    run_id, job, ce = driver.RUNS[arm]
    config = {} if not annotated else {
        'vlm/experiment': driver.EXPERIMENT, 'vlm/arm': arm, 'vlm/runner': 'seed',
        'vlm/cluster': 'merlin', 'vlm/git_commit': driver.HEAD, 'vlm/slurm_job_id': job,
    }
    return {'name': run_id, 'state': 'finished', 'historyLineCount': 22668,
            'group': driver.EXPERIMENT, 'displayName': driver.EXPERIMENT+'/'+arm,
            'config': json.dumps({k: {'value': v} for k, v in config.items()}),
            'summaryMetrics': json.dumps({'train/global_step': 22667,
                                         'train/caption_two_pass_ce': ce})}


class Response:
    status = 200

    def __init__(self, value):
        self.raw = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit):
        return self.raw[:limit]


class Transport:
    def __init__(self, value):
        self.value = value
        self.calls = []

    def open(self, request, timeout):
        self.calls.append((request.full_url, json.loads(request.data), timeout))
        return Response(self.value)


class Tests(unittest.TestCase):
    def test_absence_requires_accessible_project_and_exact_query(self):
        transport = Transport({'data': {'project': {'internalId': 123, 'run': None}}})
        self.assertIsNone(driver.remote_run('7doy3ddl', 'fixture', transport))
        url, body, timeout = transport.calls[0]
        self.assertEqual(url, 'https://api.wandb.ai/graphql')
        self.assertEqual(body['variables']['name'], '7doy3ddl')
        self.assertNotIn('mutation', body['query'])
        self.assertEqual(timeout, 60)

    def test_unknown_is_never_absence(self):
        for value in [
            {'errors': [{'message': 'private fixture'}]},
            {'data': {'project': None}},
            {'data': {'project': {'internalId': 123}}},
            {'data': {'project': {'internalId': 123, 'run': {'name': 'wrong'}}}},
        ]:
            with self.subTest(value=value), self.assertRaises(driver.ObservationUnknown):
                driver.remote_run('7doy3ddl', 'fixture', Transport(value))

    def test_unapproved_run_never_contacts_service(self):
        transport = Transport({})
        with self.assertRaises(ValueError):
            driver.remote_run('unapproved', 'fixture', transport)
        self.assertEqual(transport.calls, [])

    def test_exact_accepted_metric_identity_for_both_arms(self):
        for arm in driver.RUNS:
            result = driver.public_identity(remote(arm, True), arm, True)
            self.assertEqual(result['global_step'], 22667)
            self.assertEqual(result['head'], driver.HEAD)
            self.assertNotIn('summaryMetrics', result)

    def test_partial_and_conflicting_remote_records_stop(self):
        replacements = [
            {'state': 'running'}, {'historyLineCount': 22666}, {'commit': 'wrong'},
            {'name': 'wrong'}, {'config': json.dumps({'vlm/git_commit': {'value': 'wrong'}})},
            {'summaryMetrics': json.dumps({'train/global_step': 22666,
                'train/caption_two_pass_ce': driver.RUNS['n-twopass'][2]})},
            {'summaryMetrics': json.dumps({'train/global_step': 22667,
                'train/caption_two_pass_ce': driver.RUNS['n-twopass'][2]+1e-9})},
        ]
        for change in replacements:
            with self.subTest(change=change), self.assertRaises(driver.ObservationUnknown):
                driver.public_identity({**remote(), **change}, 'n-twopass', False)

    def test_annotation_required_for_final_acceptance(self):
        with self.assertRaises(driver.ObservationUnknown):
            driver.public_identity(remote(), 'n-twopass', True)
        value = remote(annotated=True); value['group'] = 'other'
        with self.assertRaises(driver.ObservationUnknown):
            driver.public_identity(value, 'n-twopass', True)

    def test_native_exact_scope_no_console_and_no_output_capture(self):
        with tempfile.TemporaryDirectory() as temp:
            calls = []
            def fake(args, **kwargs):
                calls.append((args, kwargs))
                return subprocess.CompletedProcess(args, 2)
            directory = Path(temp)/'one-run'
            marker = Path(temp)/'invoked.json'
            invoke = driver.native_runner(directory, marker, fake)
            args = [sys.executable, '-m', 'wandb', 'sync', '--entity', driver.ENTITY,
                    '--project', driver.PROJECT, '--no-sync-tensorboard', str(directory)]
            result = invoke(args, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertEqual((result.stdout, result.stderr), ('', ''))
            self.assertEqual(Path(calls[0][0][1]).name, 'native_sync_readonly.py')
            self.assertEqual(calls[0][0][2], str(directory))
            self.assertEqual(calls[0][1]['stdout'], subprocess.DEVNULL)
            self.assertEqual(calls[0][1]['stderr'], subprocess.DEVNULL)
            with self.assertRaises(FileExistsError):
                invoke(args)
            with self.assertRaises(ValueError):
                invoke(args+['--sync-all'])
            self.assertEqual(len(calls), 1)

    def test_unknown_observation_never_uploads_or_annotates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'run-7doy3ddl.wandb').write_bytes(b'fixture')
            calls = []
            class Uploader:
                def __init__(self, **kwargs):
                    calls.append('constructed')
            def unknown(*args):
                raise driver.ObservationUnknown('unknown')
            with self.assertRaises(driver.ObservationUnknown):
                driver.sync_one('n-twopass', root, root, 'fixture',
                    types.SimpleNamespace(Uploader=Uploader), object(), unknown)
            self.assertEqual(calls, [])
            self.assertEqual(list(root.glob('*invoked*')), [])

    def test_existing_complete_run_is_not_resubmitted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'run-7doy3ddl.wandb').write_bytes(b'fixture')
            calls = []
            class Uploader:
                def __init__(self, **kwargs):
                    pass
                def sync(self, offline):
                    raise AssertionError('existing run must not be resubmitted')
                def annotate(self, *args):
                    calls.append(args)
            results = iter([remote(), remote(annotated=True)])
            result = driver.sync_one('n-twopass', root, root, 'fixture',
                types.SimpleNamespace(Uploader=Uploader), object(), lambda *args: next(results))
            self.assertFalse(result['native_sync_invoked'])
            self.assertEqual(len(calls), 1)
            self.assertTrue((root/'n-twopass-wandb-readback.json').exists())

    def test_private_log_directory_is_rejected_before_remote_work(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'run-7doy3ddl.wandb').write_bytes(b'fixture')
            (root/'logs').mkdir()
            with self.assertRaises(AssertionError):
                driver.sync_one('n-twopass', root, root, 'fixture', object(), object(),
                    lambda *args: self.fail('must not contact service'))


if __name__ == '__main__':
    unittest.main()
