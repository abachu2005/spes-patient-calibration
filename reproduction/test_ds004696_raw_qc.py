"""Synthetic audit checks, independent of clinical thresholds and raw outcomes."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

script = Path(__file__).parents[1]/"scripts/ds004696_raw_qc.py"
if not script.exists():
    script = Path(__file__).with_name("ds004696_raw_qc.py")
spec = importlib.util.spec_from_file_location("qc", script)
qc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qc)


class RawQCAudit(unittest.TestCase):
    def test_window_contract(self):
        self.assertEqual(int(qc.BASE.sum()), 922)
        self.assertEqual([int(m.sum()) for m in qc.MASKS], [164, 307, 512, 1024, 2048])

    def test_gain_before_bipolar_with_unequal_gains(self):
        a = np.tile(np.arange(5120), (8, 1))
        b = a + 4
        gained_a, gained_b = qc.convert(a, .25), qc.convert(b, .5)
        x, y = qc.targets(gained_a, gained_b)
        reference = .25*a-.5*b
        reference -= np.median(reference[:, qc.BASE], axis=1)[:, None]
        np.testing.assert_array_equal(x, reference)
        np.testing.assert_array_equal(y[0], [np.log1p(np.mean(reference.mean(0)[m]**2)) for m in qc.MASKS])

    def test_mean_before_energy_and_baseline_offset_invariance(self):
        pulse = np.zeros((8, 5120))
        pulse[:, qc.MASKS[0]] = np.array([2, -2]*4)[:, None]
        offset = np.arange(8)[:, None]*1000
        x, y = qc.targets(pulse+offset, np.zeros_like(pulse))
        np.testing.assert_array_equal(x, pulse)
        np.testing.assert_array_equal(y[0], np.zeros(5))
        self.assertGreater(np.mean(x[:, qc.MASKS[0]]**2), 0)

    def test_strict_adjacent_boundary_not_merged(self):
        s = 2048
        h = {"intervals": [[0, 3000], [3000, 9000]]}
        self.assertFalse(qc.strict([s]*8, h))
        self.assertTrue(qc.strict([s]*8, {"intervals": [[0, 9000]]}))
        self.assertTrue(qc.strict([1024]*8, {"intervals": [[0, 5120]]}))

    def test_line_noise_separate_candidates(self):
        x = np.tile(np.sin(2*np.pi*50*qc.T), (8, 1))
        np.testing.assert_allclose(qc.line_fraction(x, 50), 1., atol=1e-12)
        self.assertTrue(np.all(qc.line_fraction(x, 60) < .02))
        np.testing.assert_array_equal(qc.line_fraction(np.zeros_like(x), 50), np.zeros(8))

    def test_plateau_count_not_clipping_label(self):
        self.assertEqual(qc.longest_plateau(np.array([1, 2, 2, 2, 3])), 3)
        self.assertEqual(qc.longest_plateau(np.arange(10)), 1)
        self.assertEqual(qc.longest_plateau(np.ones(10)), 10)

    def test_variance_proxy_and_first_last_drift(self):
        a = np.zeros((8, 5120))
        a[:, qc.MASKS[0]] = np.arange(8)[:, None]
        d, y = qc.diagnostics(a, np.zeros_like(a), a, np.zeros_like(a))
        self.assertAlmostEqual(d["window_variance_mean_proxy_log_energy"][0],
                               np.log1p(np.var(np.arange(8), ddof=1)/8))
        self.assertAlmostEqual(d["window_first4_last4_target_difference"][0],
                               np.log1p(5.5**2)-np.log1p(1.5**2))
        self.assertAlmostEqual(y[0, 0], np.log1p(3.5**2))

    def test_nonfinite_and_bad_shape_rejected(self):
        with self.assertRaises(AssertionError):
            qc.convert(np.ones((8, 5000)), 1)
        with self.assertRaises(AssertionError):
            qc.convert(np.full((8, 5120), np.nan), 1)
        with self.assertRaises(AssertionError):
            qc.convert(np.zeros((8, 5120)), -1)


if __name__ == "__main__":
    unittest.main()
