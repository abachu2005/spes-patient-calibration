import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

SCRIPT = Path(os.environ.get("SENSITIVITY_SCRIPT", str(
    Path(__file__).resolve().parents[1] / "scripts/ds004696_plateau_baseline.py")))
spec = importlib.util.spec_from_file_location("plateau_baseline", SCRIPT)
s = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPT.parent))
spec.loader.exec_module(s)


class SensitivityTests(unittest.TestCase):
    def data(self):
        rng = np.random.default_rng(7)
        return {"index": np.array([[i // 3, i % 3] for i in range(18)]),
                "x": rng.normal(size=(18, 10)), "y": rng.normal(size=(18, 5)),
                "baseline": rng.normal(size=18), "usable": np.ones(18, bool),
                "components": np.repeat(np.arange(6), 3)}

    def test_target_and_index_preserved(self):
        d = self.data()
        d["index"][4] = [22, 3]
        y, ix = d["y"].copy(), d["index"].copy()
        s.plateau_mask(d, "sub-08")
        self.assertEqual(d["usable"].sum(), 17)
        np.testing.assert_array_equal(d["y"], y)
        np.testing.assert_array_equal(d["index"], ix)

    def test_other_patient_not_masked(self):
        d = self.data()
        s.plateau_mask(d, "sub-01")
        self.assertTrue(d["usable"].all())

    def test_duplicate_key_refused(self):
        d = self.data()
        d["index"][:2] = [22, 3]
        with self.assertRaises(ValueError):
            s.plateau_mask(d, "sub-08")

    def test_non_strict_key_refused(self):
        d = self.data()
        d["index"][4] = [22, 3]
        d["usable"][4] = False
        with self.assertRaises(ValueError):
            s.plateau_mask(d, "sub-08")

    def bundle(self, d):
        bm = Ridge(alpha=10).fit(d["x"], np.repeat(d["baseline"][:, None], 5, 1))
        mm = Ridge(alpha=10).fit(s.mapping_features(d, d["baseline"]), d["y"])
        return bm, mm

    def test_unacquired_baseline_and_response_poison(self):
        d = self.data()
        cal = d["components"] == 0
        bundle = self.bundle(d)
        pred, baseline = s.baseline_prediction(bundle, d, cal, 10)
        poisoned = dict(d, baseline=d["baseline"].copy(), y=d["y"].copy())
        poisoned["baseline"][~cal] = np.nan
        poisoned["y"][~cal] = np.nan
        other, ob = s.baseline_prediction(bundle, poisoned, cal, 10)
        np.testing.assert_array_equal(pred, other)
        np.testing.assert_array_equal(baseline, ob)
        for kind in ("joint", "interaction"):
            np.testing.assert_array_equal(s.c.predict(pred, d, cal, kind, 10),
                                          s.c.predict(other, poisoned, cal, kind, 10))

    def test_zero_budget_needs_no_baseline(self):
        d = self.data()
        bundle = self.bundle(d)
        cal = np.zeros(18, bool)
        pred, _ = s.baseline_prediction(bundle, d, cal, 10)
        d["baseline"][:] = np.nan
        np.testing.assert_array_equal(pred, s.baseline_prediction(bundle, d, cal, 10)[0])

    def test_acquired_baseline_changes_prediction(self):
        d = self.data()
        bundle = self.bundle(d)
        cal = d["components"] == 0
        pred, _ = s.baseline_prediction(bundle, d, cal, 10)
        d["baseline"][cal] += 10
        self.assertGreater(np.max(np.abs(pred - s.baseline_prediction(bundle, d, cal, 10)[0])), .01)

    def test_common_receiver_joint_cancels_contrasts(self):
        d = self.data()
        cal, test = d["components"] == 0, d["components"] != 0
        base, _ = s.baseline_prediction(self.bundle(d), d, cal, 10)
        joint = s.c.predict(base, d, cal, "joint", 10)
        for metric in ("contrast", "double_difference"):
            np.testing.assert_allclose(s.c.score(d, base, test)[metric], s.c.score(d, joint, test)[metric])

    def test_independent_hierarchy(self):
        d = self.data()
        test = d["components"] != 0
        pred = np.zeros_like(d["y"])
        a = s.c.score(d, pred, test)
        b, counts = s.independent_metrics(d["y"], pred, d["index"], d["components"], test)
        self.assertEqual(a["denominators"], counts)
        for k in b:
            np.testing.assert_allclose(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
