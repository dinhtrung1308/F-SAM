import tempfile
import unittest
from pathlib import Path

import evaluate_h4 as h4


def write_log(root, arm, seed, final_acc, epochs=30, q=None, imported=False):
    d = h4.run_dir(root, arm, seed)
    d.mkdir(parents=True, exist_ok=True)
    err = [0.9 - 0.01 * i for i in range(epochs - 1)] + [1 - final_acc / 100]
    text = f"test err:  {err}\ntest loss:  {[1.0] * epochs}\n"
    if q is not None:
        text += f"q share:  {q}\n"
    text += f"time:  {[10.0] * epochs}\n"
    (d / 'log').write_text(text)
    if imported:
        (d / 'IMPORTED.txt').write_text('copied')


def write_seed(root, seed, sam, fsam, early, late, **kw):
    for arm, acc in zip(h4.ARMS, (sam, fsam, early, late)):
        write_log(root, arm, seed, acc, **kw)


class H4Tests(unittest.TestCase):
    def test_primary_effect_is_early_minus_late(self):
        with tempfile.TemporaryDirectory() as root:
            write_seed(root, 1, 70.0, 71.5, 71.2, 70.3)
            rows = h4.seed_effects(h4.collect(root, [1]), [1])
            r = rows[0]
            self.assertTrue(r['complete'])
            self.assertAlmostEqual(r['G_fsam_minus_sam'], 1.5, places=6)
            self.assertAlmostEqual(r['E_early_minus_sam'], 1.2, places=6)
            self.assertAlmostEqual(r['L_late_minus_sam'], 0.3, places=6)
            self.assertAlmostEqual(r['D_early_minus_late'], 0.9, places=6)

    def test_incomplete_seed_is_pending_not_zero(self):
        with tempfile.TemporaryDirectory() as root:
            write_seed(root, 1, 70.0, 71.5, 71.2, 70.3)
            write_log(root, 'sam', 2, 70.0)
            rows = h4.seed_effects(h4.collect(root, [1, 2]), [1, 2])
            self.assertFalse(rows[1]['complete'])
            summary = h4.summarize(rows)
            self.assertEqual(summary['seeds_complete'], 1)

    def test_check_run_exit_codes(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(h4.check_run(root, 'sam', 1), 3)
            write_log(root, 'sam', 1, 70.0, epochs=10)
            self.assertEqual(h4.check_run(root, 'sam', 1), 4)
            write_log(root, 'fsam', 1, 70.0)
            self.assertEqual(h4.check_run(root, 'fsam', 1), 0)

    def test_single_seed_is_descriptive_only(self):
        with tempfile.TemporaryDirectory() as root:
            write_seed(root, 1, 70.0, 71.5, 71.2, 70.3)
            summary = h4.summarize(h4.seed_effects(h4.collect(root, [1]), [1]))
            self.assertEqual(summary['decision'], 'preliminary_support')
            self.assertIsNone(summary['interval95'])

    def test_three_seeds_give_interval_and_decision(self):
        with tempfile.TemporaryDirectory() as root:
            write_seed(root, 1, 70.0, 71.5, 71.2, 70.3)
            write_seed(root, 2, 70.2, 71.4, 71.0, 70.5)
            write_seed(root, 3, 69.9, 71.2, 71.1, 70.0)
            summary = h4.summarize(h4.seed_effects(h4.collect(root, [1, 2, 3]), [1, 2, 3]))
            self.assertEqual(summary['seeds_complete'], 3)
            self.assertIsNotNone(summary['interval95'])
            self.assertEqual(summary['decision'], 'supported')
            self.assertEqual(summary['gate_seeds_with_positive_G'], 3)

    def test_negative_effect_is_reported_as_opposed(self):
        with tempfile.TemporaryDirectory() as root:
            write_seed(root, 1, 70.0, 71.5, 70.2, 71.2)
            write_seed(root, 2, 70.2, 71.4, 70.4, 71.0)
            write_seed(root, 3, 69.9, 71.2, 70.1, 71.1)
            summary = h4.summarize(h4.seed_effects(h4.collect(root, [1, 2, 3]), [1, 2, 3]))
            self.assertEqual(summary['decision'], 'opposed')

    def test_zero_sd_is_not_given_an_interval(self):
        with tempfile.TemporaryDirectory() as root:
            for seed in (1, 2, 3):
                write_seed(root, seed, 70.0, 71.5, 71.0, 70.5)
            summary = h4.summarize(h4.seed_effects(h4.collect(root, [1, 2, 3]), [1, 2, 3]))
            self.assertIsNone(summary['interval95'])
            self.assertEqual(summary['decision'], 'preliminary_support')

    def test_report_and_figures_generate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'res'
            for seed in (1, 2):
                write_seed(root, seed, 70.0, 71.5, 71.2, 70.3, q=[0.5 - 0.01 * i for i in range(30)])
            out = Path(tmp) / 'rep'
            report = Path(tmp) / 'H4_REPORT.md'
            code = h4.main(['--root', str(root), '--seeds', '1', '2', '--output-dir', str(out), '--report', str(report)])
            self.assertEqual(code, 0)
            self.assertTrue(report.is_file())
            self.assertTrue((out / 'H4_final_accuracy.png').is_file())
            self.assertTrue((out / 'H4_q_curves.png').is_file())
            self.assertIn('Gate check', report.read_text())


    def test_q_curves_use_only_seeds_where_every_arm_logged_q(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'res'
            write_seed(root, 1, 70.0, 71.5, 71.2, 70.3, q=[0.5 - 0.01 * i for i in range(30)])
            write_seed(root, 2, 70.0, 71.5, 71.2, 70.3)
            out = Path(tmp) / 'rep'
            report = Path(tmp) / 'H4_REPORT.md'
            h4.main(['--root', str(root), '--seeds', '1', '2', '--output-dir', str(out), '--report', str(report)])
            text = report.read_text()
            self.assertIn('mean over seed(s) 1,', text)
            self.assertIn('Reading the results (descriptive)', text)


if __name__ == '__main__':
    unittest.main()
