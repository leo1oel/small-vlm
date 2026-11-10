import copy
import json
from pathlib import Path
import tempfile
import unittest

from preparation_budget import azure_local_proof, controller_streams

D = Path('/tmp/small-vlm-sma65-20261108/a01')
OBS = D / 'current-closeout-observations/20261110T040330Z'


class AzureProofTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.control = self.fixture('n-twopass', 'f6f1c02b2c02221d')

    def fixture(self, arm, jid):
        package = D / 'return-package-a02'
        stem = 'return-' + arm + '-a02'
        config = json.loads((package / 'configs' / (stem + '.json')).read_text())
        setup = self.root / arm
        control = setup / 'jobs' / stem
        (control / 'worker').mkdir(parents=True)
        (setup / 'configs').mkdir()
        config['control'] = str(control)
        (setup / 'configs' / (stem + '.json')).write_text(json.dumps(config))
        for entry in config['checkpoints']:
            target = setup / entry['manifest']
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((package / entry['manifest']).read_bytes())
        (control / 'worker/staged-checkpoints.json').write_bytes((OBS / jid / 'staged-checkpoints.json').read_bytes())
        (control / 'worker/phases.jsonl').write_text('{"event":"start","phase":"azure-return"}\n')
        (control / 'submission.json').write_text(json.dumps(dict(kind='checkpoint-return', arm=arm)))
        return control

    def mutate(self, update):
        path = self.control / 'worker/staged-checkpoints.json'
        data = json.loads(path.read_text())
        update(data)
        path.write_text(json.dumps(data))

    def test_both_actual_complete_local_receipts_release(self):
        other = self.fixture('n-twopass-sep', '5bfb9f3d1f3cc76b')
        for control in (self.control, other):
            proofs = {}
            self.assertTrue(azure_local_proof(control, proofs))
            self.assertEqual(controller_streams(control, proofs)[0], 0)
            self.assertIn(str(control / 'worker/staged-checkpoints.json'), proofs)

    def test_phase_alone_does_not_release(self):
        (self.control / 'worker/staged-checkpoints.json').unlink()
        self.assertEqual(controller_streams(self.control, {})[0], 8)

    def test_missing_checkpoint_is_refused(self):
        self.mutate(lambda d: d.pop('1000'))
        with self.assertRaises(AssertionError): azure_local_proof(self.control, {})

    def test_false_full_sha_is_refused(self):
        self.mutate(lambda d: d['1000'].update(full_sha256_verified=False))
        with self.assertRaises(AssertionError): azure_local_proof(self.control, {})

    def test_bad_digest_is_refused(self):
        self.mutate(lambda d: d['1000']['files'][0].update(sha256='z'*64))
        with self.assertRaises(AssertionError): azure_local_proof(self.control, {})

    def test_wrong_bytes_are_refused(self):
        self.mutate(lambda d: d['1000']['files'][0].update(bytes=0))
        with self.assertRaises(AssertionError): azure_local_proof(self.control, {})

    def test_network_cache_is_refused(self):
        self.mutate(lambda d: d['1000'].update(filesystem=dict(fstype='nfs4', source='host:/share')))
        with self.assertRaises(AssertionError): azure_local_proof(self.control, {})

    def test_changed_source_identity_is_refused(self):
        self.mutate(lambda d: d['1000']['files'][0]['source_stat'].__setitem__(1, 0))
        with self.assertRaises(AssertionError): azure_local_proof(self.control, {})


if __name__ == '__main__': unittest.main()
