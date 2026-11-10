"""CPU-only checks against the two frozen public judge configs."""
import copy
import json
from pathlib import Path
import unittest

from closeout_identity import HEAD65, SMA65, assert_identity


class IdentityTests(unittest.TestCase):
    def setUp(self):
        root = Path('/tmp/small-vlm-sma65-20261108/a01/final-judge-package-a02/configs')
        self.configs = [json.loads(p.read_text()) for p in sorted(root.glob('judge-*-a02.json'))]
        self.assertEqual(len(self.configs), 2)

    def test_both_frozen_configs_are_accepted_without_edit(self):
        for config in self.configs:
            assert_identity(config, SMA65, HEAD65)

    def test_explicit_identity_is_still_required_to_match(self):
        assert_identity(dict(head='fixture', experiment='fixture'), 'fixture', 'fixture')
        with self.assertRaises(AssertionError):
            assert_identity(dict(head='fixture', experiment='other'), 'fixture', 'fixture')

    def test_missing_identity_is_not_a_general_fallback(self):
        for experiment, head in [('other', HEAD65), (SMA65, 'other')]:
            with self.assertRaises(AssertionError):
                assert_identity(self.configs[0], experiment, head)

    def test_cross_arm_or_scope_fields_are_refused(self):
        for key in ('control', 'eval_dir', 'captions', 'gpu_completion', 'evaluation_validation',
                    'root', 'repo', 'arm', 'kind'):
            changed = dict(self.configs[0], **{key: 'unapproved'})
            with self.assertRaises(AssertionError, msg=key):
                assert_identity(changed, SMA65, HEAD65)

    def test_different_judge_protocol_is_refused(self):
        for key, value in [('passes', 1), ('limit', 20), ('gpus', 1)]:
            with self.assertRaises(AssertionError):
                assert_identity(dict(self.configs[0], **{key: value}), SMA65, HEAD65)

    def test_cross_arm_dependency_is_refused(self):
        changed = copy.deepcopy(self.configs[0])
        changed['dependencies'] = self.configs[1]['dependencies']
        with self.assertRaises(AssertionError):
            assert_identity(changed, SMA65, HEAD65)


if __name__ == '__main__':
    unittest.main()
