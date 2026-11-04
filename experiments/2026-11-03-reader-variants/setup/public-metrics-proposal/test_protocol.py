import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from public_training_metrics import emit_public_training_metrics
from proposed_metric_guard import GateFailure, Guard, parse_record


class Protocol(unittest.TestCase):
    def line(self, row):
        output = io.StringIO()
        with patch.dict(os.environ, {'VLM_PUBLIC_TRAIN_METRICS': '1'}), contextlib.redirect_stdout(output):
            emit_public_training_metrics(SimpleNamespace(log_history=[row]))
        return output.getvalue()

    def test_exact_anchor_after_rounding_stdout_is_ignored(self):
        row = {'loss': 11.713272094726562, 'grad_norm': 218.31761169433594,
               'step': 1, 'peak_memory_allocated_gib': 39.987654321}
        displayed = {k: f'{v:.4g}' if isinstance(v, float) else v for k, v in row.items()}
        self.assertIsNone(parse_record(str(displayed)))
        decoded = parse_record(self.line(row))
        self.assertEqual(decoded, row)
        guard = Guard(93, 'n-reader', True, {'row': row, 'tolerance': 1e-4, 'keys': ['loss']})
        guard.update(decoded)
        self.assertEqual(guard.anchor_result['loss']['relative_error'], 0.0)

    def test_old_reader_reproduces_actual_callback_format_failure(self):
        path = Path(__file__).with_name('submitted_metric_guard.py')
        spec = importlib.util.spec_from_file_location('old_guard', path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        with self.assertRaises(old.GateFailure) as err:
            old.parse_record(str({'loss': '11.71', 'grad_norm': '218.3', 'step': 1}))
        self.assertEqual(err.exception.rule, 'nonnumeric-training-record')

    def test_nonfinite_reaches_stop_rule(self):
        row = parse_record(self.line({'loss': math.inf, 'grad_norm': 1., 'step': 1}))
        with self.assertRaises(GateFailure) as err:
            Guard(93, 'n-reader', False).update(row)
        self.assertEqual(err.exception.rule, 'nonfinite')

    def test_rounded_numeric_strings_rejected_in_public_protocol(self):
        with self.assertRaises(GateFailure):
            parse_record('svlm-public-training-metrics: ' + json.dumps({
                'schema': 1, 'metrics': {'loss': '11.71', 'grad_norm': 1., 'step': 1},
                'nonfinite_fields': []}))

    def test_malformed_protocol_rejected(self):
        for payload in ('{', '{"schema": 2}', '{"schema": 1, "metrics": {}}'):
            with self.subTest(payload=payload), self.assertRaises(GateFailure):
                parse_record('svlm-public-training-metrics: ' + payload)

    def test_duplicate_step_is_not_a_valid_second_step(self):
        row = {'loss': 1., 'grad_norm': 1., 'step': 1}
        guard = Guard(93, 'n-reader', False)
        guard.update(parse_record(self.line(row)))
        with self.assertRaises(GateFailure) as err:
            guard.update(parse_record(self.line(row)))
        self.assertEqual(err.exception.rule, 'nonsequential-training-record')


if __name__ == '__main__':
    unittest.main()
