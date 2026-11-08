import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import submit


class SubmissionTests(unittest.TestCase):
    def fixture(self, root):
        (root / 'configs').mkdir()
        (root / 'manifests').mkdir()
        plan = {'files': [{'bytes': 417236919014}] + [{'bytes': 0}] * 714}
        (root / 'PLAN.json').write_text(json.dumps(plan))
        config = dict(package=str(root), kind='resume-lossless-packaging', hf_writes=False,
                      source_bytes=417236919014, nas_read_streams=4, sources={'PLAN.json': submit.sha(root / 'PLAN.json')},
                      control=str(root / 'jobs/test'), output=str(root / 'output'))
        path = root / 'configs/test.json'
        path.write_text(json.dumps(config))
        manifest = dict(jobDefVersion=dict(resource=dict(arnoldConfig=dict(roles=[dict(num=1, gpu=0, cpu=8, memory=64000)]))),
                        jobRunParams=dict(entrypointFullScript='set -euo pipefail\numask 077\nexec timeout --signal=TERM --kill-after=30s 86400s /usr/bin/python3 '
                                          + str(root / 'resume_worker.py') + ' ' + str(path) + ' ' + submit.sha(path) + '\n'))
        (root / 'manifests/test.yaml').write_text(json.dumps(manifest))
        return path

    def test_success_is_one_shot(self):
        with tempfile.TemporaryDirectory() as directory, patch('submit.subprocess.run', return_value=SimpleNamespace(returncode=0, stdout='https://host/development/instance/jobs/0123456789abcdef', stderr='')) as mocked:
            path = self.fixture(Path(directory))
            self.assertEqual(submit.main(path)['job_id'], '0123456789abcdef')
            with self.assertRaises(AssertionError):
                submit.main(path)
            self.assertEqual(mocked.call_count, 1)

    def test_unknown_submission_is_not_replayed(self):
        with tempfile.TemporaryDirectory() as directory, patch('submit.subprocess.run', side_effect=TimeoutError) as mocked:
            root = Path(directory)
            path = self.fixture(root)
            with self.assertRaises(RuntimeError):
                submit.main(path)
            self.assertTrue((root / 'jobs/test/submission-unknown.json').exists())
            with self.assertRaises(AssertionError):
                submit.main(path)
            self.assertEqual(mocked.call_count, 1)

    def test_gpu_request_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch('submit.subprocess.run') as mocked:
            root = Path(directory)
            path = self.fixture(root)
            mp = root / 'manifests/test.yaml'
            data = json.loads(mp.read_text())
            data['jobDefVersion']['resource']['arnoldConfig']['roles'][0]['gpu'] = 1
            mp.write_text(json.dumps(data))
            with self.assertRaises(AssertionError):
                submit.main(path)
            mocked.assert_not_called()

    def test_hf_writes_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch('submit.subprocess.run') as mocked:
            path = self.fixture(Path(directory))
            config = json.loads(path.read_text())
            config['hf_writes'] = True
            path.write_text(json.dumps(config))
            with self.assertRaises(AssertionError):
                submit.main(path)
            mocked.assert_not_called()


if __name__ == '__main__':
    unittest.main()
