import unittest
from closeout_selection import allowed, select


class SelectionTests(unittest.TestCase):
    def test_all_and_only_prescribed_jobs(self):
        mapping = allowed(); self.assertEqual([len(v[1]) for v in mapping.values()], [17, 3, 3, 1, 1, 1, 1])
        for kind, (folder, stems) in mapping.items():
            self.assertEqual(len(stems), len(set(stems)))
            for stem in stems: self.assertEqual(select(kind, stem), (folder, stem))
    def test_no_rjoint_single_diagnostic(self):
        with self.assertRaises(AssertionError): select('posteval-a20', 'eval-n-reader-joint-single-diagnostic-22667-a20')
    def test_no_extra_seed(self):
        with self.assertRaises(AssertionError): select('final-judge-a15', 'judge-n-reader-joint-s43-a15')
    def test_old_three_pass_judge_rejected(self):
        with self.assertRaises(AssertionError): select('final-judge-a09', 'judge-n-reader-joint-s42-a09')
    def test_old_unsubmitted_posteval_rejected(self):
        with self.assertRaises(AssertionError): select('posteval-a08', 'eval-n-reader-joint-final-22667-a08')
    def test_old_auxiliary_entries_rejected(self):
        for kind,stem in [('compare-a18','compare-a18'),('cost-a11','inference-cost-a11'),('periodfree-a12','imagenet65-a12'),('compare-a14','compare-a14')]:
            with self.assertRaises(AssertionError):select(kind,stem)
    def test_no_extra_checkpoint(self):
        with self.assertRaises(AssertionError): select('posteval-a20', 'eval-n-reader-joint-milestone-20000-a20')
    def test_no_smoke_replay(self):
        with self.assertRaises(AssertionError): select('training-a02', 'smoke-n-reader-joint-a02')
    def test_no_arbitrary_name(self):
        with self.assertRaises(AssertionError): select('compare-a22', '../../compare-a14')
    def test_no_cross_experiment(self):
        with self.assertRaises(AssertionError): select('checkpoint-return-a10', 'return-n-twopass-a10')


if __name__ == '__main__': unittest.main()
