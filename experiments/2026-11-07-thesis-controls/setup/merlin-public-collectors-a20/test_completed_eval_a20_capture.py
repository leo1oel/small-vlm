import copy
import json
from pathlib import Path
import unittest
import collect_completed_eval_a20_once as c

D = Path(__file__).parent


class CaptureTests(unittest.TestCase):
    def fixture(self, arm='n-twopass-rsep', profile='final', step=22667):
        stem = 'eval-' + arm + '-' + profile + '-' + str(step) + '-a20'
        cfg = json.loads((D / 'posteval-a20/configs' / (stem + '.json')).read_text())
        done = dict(status='passed', exit_code=0, head=c.SCIENCE, arm=arm)
        validation = dict(status='passed', head=c.SCIENCE, arm=arm, profile=profile,
                          step=step, self_distill_path=cfg['self_distill_path'], coco_images=1000,
                          recap_images=0 if profile == 'single-diagnostic' else 256,
                          caption_count=300 if profile == 'final' else 0,
                          geometry_and_centroid=arm == 'n-reader-joint',
                          pending_judge_passes=1 if profile == 'final' else 0,
                          likelihood_items={'pope': 9000, 'sugarcrepe': 7511, 'imagenet100_zeroshot': 1000})
        names = {'coco1000.json', 'tier_a.json'}
        if profile != 'single-diagnostic':
            names |= {'recap256.jsonl', 'recap256.header.json'}
        if profile == 'final':
            names |= {'capeval-captions.json', 'capeval-captions.metadata.json', 'capeval-caption-stats.json'}
            names |= {f'likelihood/{task}{suffix}' for task in ('pope', 'sugarcrepe', 'imagenet100_zeroshot') for suffix in ('.json', '.jsonl')}
        if arm == 'n-reader-joint':
            names |= {'geometry.json', 'centroid_probe.json'}
        validation['files'] = [dict(path=str(Path(cfg['eval_dir']) / n), bytes=3, sha256=c.sha(b'{}\n')) for n in sorted(names)]
        return cfg, done, validation

    def test_all_seventeen_prescribed_profiles(self):
        seen = 0
        for arm in ('n-twopass-rsep', 'n-reader-joint', 'n-none-twopass'):
            for profile, step in [('final', 22667)] + [('milestone', s) for s in (1000, 2500, 5000, 10000)] + ([] if arm == 'n-reader-joint' else [('single-diagnostic', 22667)]):
                c.check_evidence(*self.fixture(arm, profile, step)); seen += 1
        self.assertEqual(seen, 17)

    def test_rjoint_geometry_cannot_be_missing(self):
        cfg, done, val = self.fixture('n-reader-joint')
        val['files'] = [v for v in val['files'] if not v['path'].endswith('/geometry.json')]
        with self.assertRaises(AssertionError): c.check_evidence(cfg, done, val)

    def test_two_pass_diagnostic_has_no_geometry(self):
        cfg, done, val = self.fixture('n-twopass-rsep', 'single-diagnostic')
        val['files'].append(dict(path=str(Path(cfg['eval_dir']) / 'geometry.json'), bytes=3, sha256=c.sha(b'{}\n')))
        with self.assertRaises(AssertionError): c.check_evidence(cfg, done, val)

    def test_failed_or_unfinished_work_rejected(self):
        cfg, done, val = self.fixture()
        for state in ('failed', 'running'):
            with self.assertRaises(AssertionError): c.check_evidence(cfg, dict(done, status=state), val)

    def test_native_one_pass_judge_count_required(self):
        cfg, done, val = self.fixture()
        for count in (0, 3):
            with self.assertRaises(AssertionError): c.check_evidence(cfg, done, dict(val, pending_judge_passes=count))

    def test_wrong_arm_seed_path_checkpoint_rejected(self):
        cfg, done, val = self.fixture()
        for override in ({'arm': 'n-reader'}, {'seed': 0}, {'self_distill_path': 'single'}, {'step': 22666}, {'head': '0' * 40}):
            with self.assertRaises(AssertionError): c.check_evidence(dict(cfg, **override), done, val)

    def test_duplicate_private_traversal_rejected(self):
        cfg, done, val = self.fixture()
        for name in ('../token', 'secret.private.log', 'coco1000.json'):
            changed = copy.deepcopy(val)
            changed['files'].append(dict(path=str(Path(cfg['eval_dir']) / name), bytes=3, sha256=c.sha(b'{}\n')))
            with self.assertRaises(AssertionError): c.check_evidence(cfg, done, changed)


if __name__ == '__main__':
    unittest.main()
