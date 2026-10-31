import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import hf_job_env as auth

REPO = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location('fixture_approved_loader', REPO / 'devtools/op_secrets.py')
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)


class AuthTests(unittest.TestCase):
    def test_pipe_env_only_and_other_secret_template_restored(self):
        with tempfile.TemporaryDirectory() as t:
            token_file = Path(t) / 'runner';token_file.write_text('fixture-runner-token');token_file.chmod(0o600)
            calls = []
            def run(argv, **kwargs):
                calls.append((argv, kwargs))
                self.assertEqual(argv, ['/fixture/op', 'read', '--no-newline', auth.REFERENCE])
                self.assertEqual(kwargs['env']['OP_SERVICE_ACCOUNT_TOKEN'], 'fixture-runner-token')
                return subprocess.CompletedProcess(argv, 0, 'fixture-hf-value', '')
            def resolve(names, environ):
                return loader.load_secrets(names, environ=environ, run=run, binary='/fixture/op')
            base = {'HF_TOKEN': 'old-token', 'HF_TOKEN_PATH': '/legacy/token', 'OP_SERVICE_ACCOUNT_TOKEN': 'old-runner',
                    'VLM_OP_TOKEN_FILE': str(token_file), 'VLM_OP_ENV_FILE': '/approved/full-template', 'HF_HUB_OFFLINE': '1'}
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                env = auth.authenticated_environment(base, resolve)
            self.assertEqual(env['HF_TOKEN'], 'fixture-hf-value')
            self.assertEqual(env['VLM_OP_ENV_FILE'], '/approved/full-template')
            self.assertEqual(env['HF_HUB_OFFLINE'], '0')
            self.assertNotIn('HF_TOKEN_PATH', env);self.assertNotIn('OP_SERVICE_ACCOUNT_TOKEN', env)
            self.assertEqual(base['HF_TOKEN'], 'old-token');self.assertEqual(out.getvalue(), '')
            self.assertEqual(len(calls), 1)
            self.assertNotIn('fixture-hf-value', json.dumps(calls[0][0]))
            self.assertEqual(list(Path(t).iterdir()), [token_file])
            self.assertEqual(token_file.read_text(), 'fixture-runner-token')

    def test_failed_read_cannot_fall_back_to_inherited_token(self):
        with self.assertRaises(RuntimeError):
            auth.authenticated_environment({'HF_TOKEN': 'old-token'}, lambda names, environ: [])

    def test_multiline_or_empty_rejected(self):
        for value in ('', 'fixture\nvalue', 'fixture value'):
            def resolve(names, environ):
                environ['HF_TOKEN'] = value;return ['HF_TOKEN']
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                auth.authenticated_environment({}, resolve)

    def test_default_template_restored_for_later_wandb_azure(self):
        def resolve(names, environ):
            environ['HF_TOKEN'] = 'fixture-value';return ['HF_TOKEN']
        env = auth.authenticated_environment({}, resolve)
        self.assertNotIn('VLM_OP_ENV_FILE', env)
        self.assertEqual(env['CAMPAIGN_HUB_ONLINE'], '1')

    def test_loader_failure_does_not_echo_op_stderr(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'runner';f.write_text('fixture-runner');f.chmod(0o600)
            def run(*args, **kwargs):return subprocess.CompletedProcess(args[0], 1, '', 'fixture-sensitive-stderr')
            def resolve(names, environ):return loader.load_secrets(names, environ=environ, run=run, binary='/fixture/op')
            output=io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output), self.assertRaises(RuntimeError):
                auth.authenticated_environment({'VLM_OP_TOKEN_FILE':str(f)}, resolve)
            self.assertEqual(output.getvalue(),'')


if __name__ == '__main__':unittest.main()
