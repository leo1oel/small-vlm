import json
from pathlib import Path
import unittest
import test_compare as fixture
from contract import controls, sha, validate_dependencies

class PosthocBindingTests(unittest.TestCase):
    setUp = fixture.CompareTests.setUp
    dependencies = fixture.CompareTests.dependencies
    mutate_dependency = fixture.CompareTests.mutate_dependency
    def change_audit(self, mutate):
        p = self.root / 'setup/2026-11-07-thesis-controls/a22-compare-observer/rce-posthoc/collection.json'
        value = json.loads(p.read_text()); mutate(value); p.write_text(json.dumps(value))
        self.c['dependencies'][str(p)] = sha(p)

    def test_posthoc_report_preserves_failed_status(self):
        self.dependencies(); v = validate_dependencies(self.c)['n-reader-s42'][0]
        self.assertIn('original worker failed', v['acceptance'])

    def test_wrong_failure_phase_rejected(self):
        self.dependencies(); self.mutate_dependency('n-reader-s42', 0, 'completion.json', lambda d: d.update(phase='scores'))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)

    def test_unlabelled_recovery_rejected(self):
        self.dependencies(); self.change_audit(lambda d: d.update(audit_type='success'))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)

    def test_repeated_inference_rejected(self):
        self.dependencies(); self.change_audit(lambda d: d.update(new_inference=1))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)

    def test_cross_output_source_rejected(self):
        self.dependencies(); self.change_audit(lambda d: d['files'][0].update(source='/another/output'))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)

    def test_validation_digest_not_optional(self):
        self.dependencies(); self.change_audit(lambda d: d.update(posthoc_validation_sha256='0'*64))
        with self.assertRaises(AssertionError): validate_dependencies(self.c)
