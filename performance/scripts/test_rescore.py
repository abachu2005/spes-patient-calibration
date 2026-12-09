import itertools
import unittest
import numpy as np

from rescore import mayo_score, percentage


class ScoringTests(unittest.TestCase):
    def test_zero_denominator(self):
        self.assertIsNone(percentage(1., 0.))
        self.assertIsNone(percentage(0., -1.))
        self.assertEqual(percentage(2., 4.), 50.)
        self.assertEqual(percentage(6., 4.), -50.)

    def test_mean_percent_not_ratio_of_means(self):
        candidate, control = np.array([0., 8.]), np.array([1., 10.])
        self.assertEqual(np.mean([percentage(a, b) for a, b in zip(candidate, control)]), 60.)
        self.assertAlmostEqual(percentage(candidate.mean(), control.mean()), 100*3/11)

    def test_nested_weighting_not_pooled_rows(self):
        index = np.array([[0, 0], [0, 1], [1, 0], [2, 0]])
        components = np.array(["a", "a", "a", "b"])
        truth = np.zeros((4, 5))
        pred = np.repeat(np.array([1., 1., 3., 5.])[:, None], 5, axis=1)
        score = mayo_score(truth, pred, index, components, np.ones(4, bool), [])
        np.testing.assert_allclose(score["magnitude"], 15.)
        self.assertNotEqual(score["magnitude"][0], np.mean(pred**2))
        self.assertIsNone(score["contrast"])
        self.assertIsNone(score["double_difference"])

    def test_dd_identity_and_additive_cancellation(self):
        rng = np.random.default_rng(4)
        index = np.array([[source, receiver] for source in range(2) for receiver in range(3)])
        components = np.array(["a"]*3 + ["b"]*3)
        truth = rng.normal(size=(6, 5))
        pair = dict(a="a", b="b", receivers=[
            dict(a=[r], b=[3+r], receiver=r) for r in range(3)])
        pred = rng.normal(size=(6, 5))
        test = np.ones(6, bool)
        score = mayo_score(truth, pred, index, components, test, [pair])
        e = pred - truth
        diff = e[:3]-e[3:]
        brute = np.mean([(diff[i]-diff[j])**2 for i, j in itertools.combinations(range(3), 2)], axis=0)
        np.testing.assert_allclose(score["double_difference"], brute, rtol=1e-13, atol=1e-13)
        offsets = rng.normal(size=(3, 5))
        adapted = pred + np.concatenate([offsets, offsets]) + 7.
        second = mayo_score(truth, adapted, index, components, test, [pair])
        np.testing.assert_allclose(score["contrast"], second["contrast"], atol=1e-13)
        np.testing.assert_allclose(score["double_difference"], second["double_difference"], atol=1e-13)


if __name__ == "__main__":
    unittest.main()
