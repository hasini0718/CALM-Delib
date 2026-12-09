import unittest, tempfile, os
from calm_delib.core import Candidate, normalize_answer, correct, features, consensus, consensus_confidence, decide, run_item, MockBackend
from calm_delib.data import extract_boxed, _partition_indices
from calm_delib.learning import TemperatureCalibrator, Controller, ece, soft_rank_advantages
from calm_delib.cli import main as cli_main

class TestCore(unittest.TestCase):
    def test_numbers_and_math_latex(self):
        self.assertTrue(correct('The answer is 1,200. FINAL: 4', '#### 4'))
        self.assertEqual(normalize_answer(r'\boxed{12}'), '12.0')
        self.assertTrue(correct(r'\boxed{\frac{1}{2}}', '0.5'))
        self.assertTrue(correct(r'-\dfrac{3}{4}', '-0.75'))
        self.assertTrue(correct(r'\boxed{2\pi}', r'2\pi'))
        self.assertEqual(extract_boxed(r'Thus \boxed{\frac{\sqrt{3}}{2}}.'), r'\frac{\sqrt{3}}{2}')

    def test_disagreement_and_consensus_confidence(self):
        cs = [Candidate('1', '', .8, 2), Candidate('1', '', .6, 2), Candidate('2', '', .99, 2)]
        self.assertAlmostEqual(features(cs, 6, 100)[1], 1 / 3)
        self.assertEqual(consensus(cs), '1.0')
        self.assertAlmostEqual(consensus_confidence(cs), 0.7)

    def test_calibration_and_rank(self):
        c = TemperatureCalibrator().fit([.1, .2, .8, .9], [0, 0, 1, 1])
        self.assertTrue(c(.8) > c(.2))
        self.assertAlmostEqual(ece([.5, .5], [0, 1]), 0)
        a = soft_rank_advantages([0, 1, 2])
        b = soft_rank_advantages([100, 110, 120])
        self.assertTrue((abs(a - b) < 1e-9).all())

    def test_controller_learns_verify_and_respects_ablation(self):
        X = [[0.95, 0.0, 0.0, 0.9], [0.55, 0.33, 0.0, 0.8], [0.75, 0.67, 1.0, 0.7]] * 8
        R = [[1.0, 0.9, 0.8], [0.0, 1.0, 0.5], [0.0, 0.4, 1.0]] * 8
        ctrl = Controller(seed=42).fit(X, R)
        self.assertEqual(ctrl.predict([0.75, 0.67, 1.0, 0.7]), 'VERIFY')
        self.assertEqual(decide([0.75, 0.67, 1.0, 0.7], mode='learned', policy=ctrl, allow_verify=False), 'CONTINUE')

    def test_partition_disjointness(self):
        cal = set(_partition_indices(100, 'calibration'))
        ctrl = set(_partition_indices(100, 'controller'))
        dev = set(_partition_indices(100, 'dev'))
        self.assertEqual(len(cal & ctrl), 0)
        self.assertEqual(len(cal & dev), 0)
        self.assertEqual(len(ctrl & dev), 0)
        self.assertEqual(len(cal | ctrl | dev), 100)

    def test_end_to_end_cli_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal_p = os.path.join(tmp, 'cal.json')
            traj_p = os.path.join(tmp, 'traj.jsonl')
            ckpt_p = os.path.join(tmp, 'ctrl.pkl')
            pred_p = os.path.join(tmp, 'preds.jsonl')
            cli_main(['calibrate', '--backend', 'mock', '--limit', '6', '--calibration', cal_p, '--output', os.path.join(tmp, 'c.jsonl')])
            cli_main(['collect', '--backend', 'mock', '--limit', '8', '--calibration', cal_p, '--output', traj_p])
            cli_main(['train', '--input', traj_p, '--checkpoint', ckpt_p])
            cli_main(['run', '--backend', 'mock', '--mode', 'learned', '--limit', '6', '--calibration', cal_p, '--checkpoint', ckpt_p, '--output', pred_p])
            self.assertTrue(os.path.exists(pred_p))

if __name__ == '__main__':
    unittest.main()
