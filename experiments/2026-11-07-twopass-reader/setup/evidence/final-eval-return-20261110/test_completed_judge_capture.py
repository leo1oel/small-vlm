import copy
import unittest

from collect_completed_eval_once import SCIENCE, expected_names
from collect_completed_judge_once import checked_inputs, expected_judge_names, selected_judge


def fixture():
    config = dict(head=SCIENCE, kind='tier-a-judge', arm='n-twopass-s42-twopass',
                  gpus=0, passes=3, limit=0, eval_dir='/public/eval')
    done = dict(status='passed', exit_code=0, head=SCIENCE)
    gpu = dict(status='passed', head=SCIENCE, profile='final', step=22667, arm='n-twopass',
               files=[dict(name=name, bytes=3, sha256='a' * 64) for name in sorted(expected_names('final'))])
    judge = dict(status='passed', head=SCIENCE, arm=config['arm'], samples=300, passes=3,
                 captions_sha256='a' * 64, files=[dict(path='/public/eval/' + name, bytes=4,
                 sha256='b' * 64) for name in sorted(expected_judge_names())])
    return config, done, judge, gpu


class CaptureValidation(unittest.TestCase):
    def test_actual_submission_stems(self):
        for label in ('n-twopass-s42-twopass', 'n-twopass-sep-s42-twopass'):
            folder, stem = selected_judge(label)
            self.assertEqual(folder, 'final-judge-package-a02')
            self.assertEqual(stem, 'judge-' + label + '-a02')
        with self.assertRaises(AssertionError):
            selected_judge('n-selfdistill-own-s42-twopass')

    def test_only_completed_tier_a_changes(self):
        values = fixture()
        combined = checked_inputs(*values)
        self.assertEqual(len(combined), 25)
        self.assertEqual(combined['tier_a.json']['sha256'], 'b' * 64)
        self.assertEqual(combined['coco1000.json']['sha256'], 'a' * 64)

    def test_failed_completion(self):
        values = fixture(); values[1]['status'] = 'failed'
        with self.assertRaises(AssertionError):
            checked_inputs(*values)

    def test_wrong_arm_or_head(self):
        for index, key, value in ((2, 'arm', 'n-twopass-sep-s42-twopass'),
                                  (3, 'head', 'other')):
            values = fixture(); values[index][key] = value
            with self.assertRaises(AssertionError):
                checked_inputs(*values)

    def test_missing_or_duplicate_pass_output(self):
        for duplicate in (False, True):
            values = fixture(); rows = values[2]['files']; rows.pop()
            if duplicate:
                rows.append(copy.deepcopy(rows[0]))
            with self.assertRaises(AssertionError):
                checked_inputs(*values)

    def test_caption_mutation(self):
        values = fixture(); values[2]['captions_sha256'] = 'c' * 64
        with self.assertRaises(AssertionError):
            checked_inputs(*values)

    def test_private_or_outside_file(self):
        for path in ('/public/eval/judge/private.log', '/public/eval/../private.log', '/other/result.json'):
            values = fixture(); values[2]['files'][0]['path'] = path
            with self.assertRaises((AssertionError, ValueError)):
                checked_inputs(*values)

    def test_partial_judging(self):
        for key, value in (('passes', 2), ('samples', 299)):
            values = fixture(); values[2][key] = value
            with self.assertRaises(AssertionError):
                checked_inputs(*values)

    def test_invalid_gpu_capture(self):
        for name in ('private.log', '../private.log', 'capeval-captions.json'):
            values = fixture(); values[3]['files'][0]['name'] = name
            with self.assertRaises(AssertionError):
                checked_inputs(*values)


if __name__ == '__main__':
    unittest.main()
