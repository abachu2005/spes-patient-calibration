"""Post-discovery exploratory contracts; synthetic data only."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts/thalamocortical_exploratory_completion.py").exists():
    ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("extension", ROOT / "scripts/thalamocortical_exploratory_completion.py")
e = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e)


def fixture():
    rows, contacts = [], []
    for p in ("a", "b", "c", "d", "e"):
        for g in range(4):
            # Two overlapping physical source pairs per transitive component.
            for s in range(2):
                for r in range(4):
                    rows.append(dict(patient=p, source=f"s{g}_{s}", receiver=f"r{r}", valid_indices=[len(rows)]))
                    contacts.append({f"x{g}_{s}", f"x{g}_{s+1}"})
    rng = np.random.default_rng(2)
    d = dict(entries=rows, contacts=contacts,
             patients=np.array([r["patient"] for r in rows]),
             sources=np.array([r["source"] for r in rows]),
             receivers=np.array([r["receiver"] for r in rows]),
             raw=rng.normal(size=(len(rows), 11)),
             cats=np.array([["x", "y"] for _ in rows]),
             target=rng.normal(size=(len(rows), 5)))
    d["groups"] = e.m.b.components(rows, contacts)
    return d


class Tests(unittest.TestCase):
    def setUp(self):
        self.d = fixture()
        self.s, self.p = e.m.manifests(self.d)
        self.features = e.m.make_features(self.d["raw"])
        self.prior = np.zeros_like(self.d["target"])
        self.v = next(v for v in self.p if v["patient"] == "a" and v["budget"] == 2)

    def test_held_and_other_patient_outcomes_never_used(self):
        changed = dict(self.d)
        changed["target"] = self.d["target"].copy()
        changed["target"][self.v["test_indices"]] = 1e9
        changed["target"][self.d["patients"] != "a"] = -1e9
        for mode, setting in (("joint", (1., 100.)),
                              ("joint_source", ((10., 1.), (10., 40.))),
                              ("joint_source", ((10., 1.), None))):
            np.testing.assert_array_equal(
                e.predict(self.d, self.prior, self.v, self.features, mode, setting),
                e.predict(changed, self.prior, self.v, self.features, mode, setting))

    def test_leakage_and_budget_mismatch_fail(self):
        v = dict(self.v)
        v["cal_indices"] = v["cal_indices"] + [v["test_indices"][0]]
        with self.assertRaises(AssertionError):
            e.validate_context(self.d, v)
        v = dict(self.v)
        v["actual_budget"] = 1
        with self.assertRaises(AssertionError):
            e.validate_context(self.d, v)
        v = dict(self.v)
        v["cal_indices"] = [i for i in v["cal_indices"] if i in self.d["groups"]["a"][v["chosen"][0]]]
        with self.assertRaises(AssertionError):
            e.validate_context(self.d, v)

    def test_joint_matches_legacy_equal_penalty(self):
        cal, test = np.array(self.v["cal_indices"]), np.array(self.v["test_indices"])
        for alpha in (1., 10., 100.):
            actual = e.joint_correction(self.prior, self.d["target"], cal, test,
                                        self.d["receivers"], (alpha, alpha))
            expected = e.m.b.receiver_fit(self.d["target"][cal], cal, test, self.d["receivers"], alpha)
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_dense_penalized_joint_solution_and_fallback(self):
        rec = np.array(["r", "r", "s", "r", "z"])
        y = np.arange(25).reshape(5, 5).astype(float)
        cal, test = np.arange(3), np.array([3, 4])
        x = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 1]], float)
        xt = np.array([[1, 1, 0], [1, 0, 0]], float)
        expected = xt @ np.linalg.solve(x.T @ x + np.diag([10., 1., 1.]), x.T @ y[cal])
        actual = e.joint_correction(np.zeros_like(y), y, cal, test, rec, (10., 1.))
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_array_equal(e.joint_correction(y, y, np.array([], int), test, rec, (1., 1.)),
                                      np.zeros((2, 5)))

    def test_joint_offset_cancels_common_receivers(self):
        for setting in e.JOINT:
            pred = e.predict(self.d, self.prior, self.v, self.features, "joint", setting)
            lookup = {i: j for j, i in enumerate(self.v["test_indices"])}
            a, b = np.array(self.v["matched_rows"]).T
            np.testing.assert_allclose(pred[[lookup[i] for i in a]] - pred[[lookup[i] for i in b]], 0., atol=1e-12)

    def test_matching_equal_cost_actual_budget_and_outcome_blind(self):
        one = next(v for v in self.p if e.m.key(v) == e.m.key(self.v) and v["budget"] == 1)
        matched, failure = e.size_match(self.d, one, self.v)
        self.assertIsNone(failure)
        c1, c2 = [e.costs(self.d, v) for v in matched]
        self.assertEqual(c1["components"], 1)
        self.assertEqual(c2["components"], 2)
        for field in ("sources", "mean_waveform_rows", "receiver_ids", "test_receiver_coverage"):
            self.assertEqual(c1[field], c2[field])
        self.assertIsNone(c1["pulse_count"])
        changed = dict(self.d)
        changed["target"] = self.d["target"] * 1e9
        self.assertEqual(e.size_match(changed, one, self.v), (matched, failure))

    def test_matching_failure_not_silently_relabelled(self):
        one = next(v for v in self.p if e.m.key(v) == e.m.key(self.v) and v["budget"] == 1)
        one = dict(one)
        label = self.d["sources"][one["cal_indices"][0]]
        one["cal_indices"] = [i for i in one["cal_indices"] if self.d["sources"][i] == label]
        matched, failure = e.size_match(self.d, one, self.v)
        self.assertIsNone(matched)
        self.assertIn("fewer_than_two_sources", failure["reason"])
        # Zero common receiver support is also an explicit failure.
        changed = dict(self.d)
        changed["receivers"] = self.d["receivers"].copy()
        for i in self.v["cal_indices"]:
            changed["receivers"][i] = str(self.d["sources"][i])  # each source has no common receiver
        with self.assertRaises(AssertionError):  # duplicate directed keys must fail rather than collapse
            e.size_match(changed, one, self.v)

    def test_outer_outcomes_do_not_affect_tuning(self):
        inner = ["b", "c", "d", "e"]
        priors = {base: self.prior for base in ("ridge", "extratrees")}
        before = e.tune(self.d, "a", [(inner, priors)], self.s, self.features, 1, "ridge")
        changed = dict(self.d)
        changed["target"] = self.d["target"].copy()
        changed["target"][self.d["patients"] == "a"] = 1e9
        after = e.tune(changed, "a", [(inner, priors)], self.s, self.features, 1, "ridge")
        self.assertEqual(before, after)
        joint = before[0]["joint"]["setting"]
        self.assertEqual(before[0]["joint_source"]["setting"][0], joint)

    def test_json_manifest_roundtrip_reconstructs_exactly(self):
        import json
        roundtrip = json.loads(json.dumps(self.p))
        self.assertEqual(roundtrip, json.loads(json.dumps(e.m.manifests(self.d)[1])))
        roundtrip[0]["cal_indices"] = [999999]
        self.assertNotEqual(roundtrip, json.loads(json.dumps(e.m.manifests(self.d)[1])))

    def test_no_common_receiver_match_excluded(self):
        one = next(v for v in self.p if e.m.key(v) == e.m.key(self.v) and v["budget"] == 1)
        changed = dict(self.d)
        changed["receivers"] = self.d["receivers"].astype("U30").copy()
        second = set(self.v["cal_indices"]) - set(one["cal_indices"])
        for i in second:
            changed["receivers"][i] = "other_" + str(self.d["receivers"][i])
        matched, failure = e.size_match(changed, one, self.v)
        self.assertIsNone(matched)
        self.assertEqual(failure["reason"], "no_four_source_common_receivers")

    def test_synthetic_end_to_end_and_independent_artifact_verifier(self):
        spec = importlib.util.spec_from_file_location("verify_extension", ROOT / "scripts/thalamocortical_exploratory_verify.py")
        verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        # Ensure the verifier shares patched primitive data loader.
        verifier.e = e
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            certified = root / "certified"
            certified.mkdir()
            for name, value in (("split_manifest.json", self.s), ("pair_manifest.json", self.p),
                                ("provenance.json", {}), ("matched_budget_audit.json", {})):
                e.m.put(certified / name, value)
            for patient in self.d["groups"]:
                directory = certified / patient
                directory.mkdir()
                e.m.put(directory / "complete.json", {})
                np.savez_compressed(directory / "population_priors.npz",
                                    ridge=self.prior, extratrees=self.prior)
            def population(data, outer, inner, audit):
                ix = np.flatnonzero(~np.isin(data["patients"], [outer, *inner]))
                audit.append(dict(outer=outer, inner=inner, fit_indices=ix.tolist()))
                return dict(ridge=self.prior, extratrees=self.prior)
            output = root / "extension"
            with patch.object(e.m, "load_data", return_value=self.d), \
                    patch.object(e.m, "provenance", return_value={}), \
                    patch.object(e.m, "population", side_effect=population):
                e.run(root, certified, output)
                verifier.verify(root, output)
            summary = json.loads((output / "verification_summary.json").read_text())
            self.assertTrue(summary["reconstructed_predictions"])
            self.assertEqual(len(summary["curves"]), 10)
            self.assertTrue(all(v["denominators"]["patients"] == 5 for v in summary["curves"]))
            for curve in summary["curves"]:
                if curve["task"] == "joint":
                    np.testing.assert_allclose(curve["models"]["ridge+joint"],
                                               curve["models"]["ridge+population"], atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
