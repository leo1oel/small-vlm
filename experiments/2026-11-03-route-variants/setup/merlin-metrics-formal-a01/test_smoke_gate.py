import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from smoke_gate import ARMS, build


class Gates(unittest.TestCase):
    def fixture(self, pr):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        controls = {}
        for arm in ARMS[pr] + (['x-dist'] if pr == 94 else []):
            path = Path(tmp.name) / arm / 'worker'; path.mkdir(parents=True)
            controls[arm] = str(path.parent)
            cp = str(path / 'checkpoint-4')
            scores = []
            def output(name, value):
                target = path / name
                target.write_text(json.dumps(value))
                return {'output': str(target), 'sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
            for mode in (['two_pass', 'single'] if pr == 89 else ['single']):
                loss = 3. if mode == 'two_pass' else 4.
                rows = [dict(key=str(i), target_tokens=3,
                             **{c + '_nll_sum': 2 * loss + 1. for c in ['correct', 'shuffled', 'blank']},
                             **{c + '_eos_nll': 1. for c in ['correct', 'shuffled', 'blank']}) for i in range(20)]
                value = dict(checkpoint=cp, sdpa_backend='math', self_distill_path=mode, rows=rows,
                             aggregate=dict(conditions=['correct', 'shuffled', 'blank'], caption_token_weighted_nll=[loss]*3),
                             image_depth_router=dict(keep_fraction_per_layer=[1.]*28))
                scores.append(dict(**output(mode + '.json', value), path=mode, nll=loss))
            if pr == 93:
                scores.append(dict(**output('capeval-captions.json', {str(i): 'caption' for i in range(20)}), caption_count=20, max_new_tokens=64))
                output('capeval-captions.metadata.json', dict(checkpoint=cp, num_images=20, decoding=dict(max_new_tokens=64)))
            probes = []
            if pr == 94 and arm == 'x-route-priced':
                probes.append(output('probe.json', dict(checkpoint=cp, sdpa_backend='math', layers=28, skip=[0.]*28,
                                                       per_image=[{}]*5, keep_fraction_per_layer=[1.]*28)))
            data = {
                'start.json': {'head': 'approved'},
                'completion.json': {'head': 'approved', 'status': 'passed', 'exit_code': 0},
                f'train-{arm}-step1.json': {'row': {'loss': 10., 'step': 1}, 'anchor': {'loss': {'relative_error': 0}}},
                'smoke-gate.json': {'head': 'approved', 'status': 'passed', 'failures': {},
                                   'train_steps': 4, 'train_gpus': 4,
                                   'probes': probes,
                                   'passed': {arm: {'step1': {'loss': 10., 'step': 1}, 'checkpoint': cp, 'scores': scores}}},
            }
            for name, value in data.items():
                (path / name).write_text(json.dumps(value))
        return controls

    def test_every_own_smoke_passes(self):
        for pr in ARMS:
            controls = self.fixture(pr)
            for arm in ARMS[pr]:
                self.assertEqual(build(pr, 'approved', controls, arm)['eligible_arms'], [arm])

    def test_reader_does_not_wait_for_other_smokes(self):
        controls = self.fixture(93)
        for arm in ARMS[93][1:]:
            (Path(controls[arm])/'worker/completion.json').unlink()
        self.assertTrue(build(93, 'approved', controls, 'n-reader')['formal_allowed'])

    def test_router_needs_rows_not_other_completions(self):
        controls = self.fixture(94)
        for arm in list(controls)[1:]:
            (Path(controls[arm])/'worker/completion.json').unlink()
        self.assertTrue(build(94, 'approved', controls, 'x-route-anneal')['formal_allowed'])

    def test_own_pending_or_failed_stays_held(self):
        controls = self.fixture(89); path = Path(controls['n-selfdistill-own'])/'worker/completion.json'
        path.write_text(json.dumps({'head': 'approved', 'status': 'failed', 'exit_code': 2}))
        self.assertFalse(build(89, 'approved', controls, 'n-selfdistill-own')['formal_allowed'])
        path.unlink()
        self.assertEqual(build(89, 'approved', controls, 'n-selfdistill-own')['status'], 'pending')

    def test_wrong_code_identity_rejected(self):
        with self.assertRaises(AssertionError):
            build(89, 'changed', self.fixture(89), 'n-selfdistill-own')

    def test_pair_mismatch_blocks_only_text_kv(self):
        controls = self.fixture(93); path = Path(controls['n-reader-sep'])/'worker/train-n-reader-sep-step1.json'
        data = json.loads(path.read_text()); data['row']['loss'] = 11.; path.write_text(json.dumps(data))
        self.assertFalse(build(93, 'approved', controls, 'n-reader-text-kv')['formal_allowed'])
        self.assertTrue(build(93, 'approved', controls, 'n-reader')['formal_allowed'])

    def test_missing_cross_arm_row_not_ignored(self):
        controls = self.fixture(94)
        (Path(controls['x-route-floor'])/'worker/train-x-route-floor-step1.json').unlink()
        self.assertFalse(build(94, 'approved', controls, 'x-route-anneal')['formal_allowed'])

    def test_five_arm_tolerance_unchanged(self):
        controls = self.fixture(94); path = Path(controls['x-route-floor'])/'worker/train-x-route-floor-step1.json'
        data = json.loads(path.read_text()); data['row']['loss'] = 10.01; path.write_text(json.dumps(data))
        self.assertEqual(build(94, 'approved', controls, 'x-route-anneal')['status'], 'blocked')

    def test_xdist_eval_does_not_block_router(self):
        controls = self.fixture(94)
        (Path(controls['x-dist'])/'worker/completion.json').unlink()
        self.assertTrue(build(94, 'approved', controls, 'x-route-floor')['formal_allowed'])

    def test_changed_score_bytes_fail_closed(self):
        controls = self.fixture(93)
        (Path(controls['n-reader'])/'worker/single.json').write_text('{}')
        with self.assertRaises(AssertionError):
            build(93, 'approved', controls, 'n-reader')

    def test_three_conditions_are_required(self):
        controls = self.fixture(93); work = Path(controls['n-reader'])/'worker'
        score = work/'single.json'; value = json.loads(score.read_text())
        del value['rows'][0]['blank_nll_sum']; score.write_text(json.dumps(value))
        gate = work/'smoke-gate.json'; value = json.loads(gate.read_text())
        value['passed']['n-reader']['scores'][0]['sha256'] = hashlib.sha256(score.read_bytes()).hexdigest()
        gate.write_text(json.dumps(value))
        with self.assertRaises(KeyError):
            build(93, 'approved', controls, 'n-reader')

    def test_bad_evaluation_checkpoint_is_rejected(self):
        controls = self.fixture(89); work = Path(controls['n-selfdistill-own'])/'worker'
        score = work/'two_pass.json'; value = json.loads(score.read_text())
        value['checkpoint'] = 'different'; score.write_text(json.dumps(value))
        gate = work/'smoke-gate.json'; value = json.loads(gate.read_text())
        value['passed']['n-selfdistill-own']['scores'][0]['sha256'] = hashlib.sha256(score.read_bytes()).hexdigest()
        gate.write_text(json.dumps(value))
        with self.assertRaises(AssertionError):
            build(89, 'approved', controls, 'n-selfdistill-own')


if __name__ == '__main__':
    unittest.main()
