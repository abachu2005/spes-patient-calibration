"""Synthetic only; run numerical dependencies on GCP."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "scripts/ds004696_certify.py"
if not SOURCE.exists():
    SOURCE = Path(__file__).with_name("ds004696_certify.py")
spec = importlib.util.spec_from_file_location("certify", SOURCE)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def fixture():
    sources = [{"pair": [f"S{i}1", f"S{i}2"], "orientation": f"S{i}1-S{i}2",
                "samples": list(range(2048, 2048 * 9, 2048)), "component": f"C{i}",
                "receivers": [0, 1, 2], "xyz": [i * 10., 1., 2.]} for i in range(4)]
    record = {"subject": "synthetic", "sources": sources, "receivers": [["R1", "R2"], ["R2", "R3"], ["R3", "R4"]],
              "receiver_xyz": [[20., i * 10., 5.] for i in range(3)], "components": [f"C{i}" for i in range(4)]}
    index = np.array([(i, r) for i in range(4) for r in range(3)])
    x = np.array([c.feature(sources[i]["xyz"], record["receiver_xyz"][r]) for i, r in index])
    y = np.arange(60, dtype=float).reshape(12, 5) / 100
    d = dict(x=x, y=y, halves=np.stack([y, y + .1], axis=1), index=index,
             components=np.array([f"C{i}" for i, r in index]), usable=np.ones(12, bool))
    return record, d


class ContractTests(unittest.TestCase):
    def test_f1_actual_budget_and_test_support(self):
        record, d = fixture()
        d["usable"][d["index"][:, 0] == 0] = False
        parts = c.partition_records(record, d, 2)
        self.assertTrue(any(not p["valid"] and p["actual"] == 1 for p in parts))
        for p in parts:
            if p["valid"]:
                self.assertEqual(p["actual"], 2)
                self.assertGreaterEqual(p["held_components"], 2)
        d["usable"][:] = False
        d["usable"][:3] = True
        self.assertTrue(all(not p["valid"] for p in c.partition_records(record, d, 0)))

    def test_f2_equal_source_and_row_sensitivity(self):
        _, d = fixture()
        # C0 comprises a three-row zero-error source and one-row error-four source.
        d["components"][:4] = "C0"
        d["index"][:4, 0] = [0, 0, 0, 1]
        d["components"][4:] = "C1"
        pred = d["y"].copy()
        pred[3] += 4
        result = c.score(d, pred, np.ones(12, bool))
        np.testing.assert_allclose(result["magnitude"], [4.] * 5, rtol=0, atol=1e-12)  # C0=8, C1=0
        np.testing.assert_allclose(result["row_sensitivity"], [2.] * 5, rtol=0, atol=1e-12)  # C0=4, C1=0

    def test_f3_zero_contrast_and_missing_dd(self):
        _, d = fixture()
        test = np.zeros(12, bool)
        test[[0, 3]] = True
        result = c.score(d, d["y"], test)
        self.assertEqual(result["contrast"], [0.] * 5)
        self.assertTrue(any(v > 0 for v in result["zero_contrast"]))
        self.assertIsNone(result["double_difference"])
        self.assertEqual(result["undefined"]["double_difference"], "fewer_than_two_common_receivers")
        json.dumps(result, allow_nan=False)

    def test_f3_bootstrap_patient_vectors_and_empty(self):
        a = c.bootstrap({"a": [1.] * 5, "b": [3.] * 5}, 100)
        self.assertEqual(a, c.bootstrap({"b": [3.] * 5, "a": [1.] * 5}, 100))
        self.assertEqual(a["n"], 2)
        self.assertEqual(a["mean"], [2.] * 5)
        self.assertIsNone(c.bootstrap({})["mean"])

    def test_f4_halves_shared_support_undefined(self):
        _, d = fixture()
        d["halves"][:] = 0
        test = d["usable"]
        result = c.reliability(d, test, c.support(d, test))
        self.assertEqual(result["half_disagreement"]["contrast"], [0.] * 5)
        self.assertEqual(result["contrast_correlation"]["r"], [None] * 5)
        self.assertEqual(result["noise_floor"], "not_estimated")
        json.dumps(result, allow_nan=False)

    def test_f5_complete_cache_schema_feature_crc(self):
        record, d = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cache.npz"
            c.atomic_npz(p, **{k: d[k] for k in ("x", "y", "halves", "index")})
            loaded, receipt = c.stable_cache(p, record)
            self.assertTrue(receipt["complete_zip_and_stable_read"])
            np.testing.assert_array_equal(loaded["y"], d["y"])
            d["x"][0, 0] += 1
            c.atomic_npz(p, **{k: d[k] for k in ("x", "y", "halves", "index")})
            with self.assertRaisesRegex(ValueError, "feature_mismatch"):
                c.stable_cache(p, record)
            p.write_bytes(b"PK truncated")
            with self.assertRaises(Exception):
                c.stable_cache(p, record)

    def test_f5_atomic_receipts_and_reconcile(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "receipt.json"
            c.atomic_json(p, {"complete": True})
            with self.assertRaises(ValueError):
                c.atomic_json(p, {"invalid": float("nan")})
            self.assertEqual(json.loads(p.read_text()), {"complete": True})
        receipts = {"a": {"missing_rows": [[0, 1]], "rows": 2}, "b": {"missing_rows": [], "rows": 3}}
        result = c.reconcile_missingness(receipts, [{"subject": "a", "pairs": 2, "errors": [[0, 1, "missing"]]}])
        self.assertEqual(result["b"]["legacy_missingness_status"], "summary_absent_reconstructed_missing_keys_only")
        with self.assertRaisesRegex(ValueError, "disagreement"):
            c.reconcile_missingness(receipts, [{"subject": "a", "pairs": 2, "errors": []}])

    def test_f6_unique_finite_coordinates(self):
        row = {"name": "A", "x": "1", "y": "2", "z": "3"}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            c.unique_coordinates([row, row])
        with self.assertRaisesRegex(ValueError, "coordinate"):
            c.unique_coordinates([dict(row, x="nan")])

    def test_f6_native_reader_gaps_start_ragged_units(self):
        samples = list(range(4000, 12000, 1000))
        chunks = [np.ones(5120) for _ in samples]
        good = c.native_epoch(chunks, .25, 2048, "microvolts", 100, [(100, 20000)], samples)
        self.assertEqual(good.shape, (8, 5120))
        self.assertTrue((good == .25).all())
        cases = [
            (chunks, .25, 2048, "microvolts", 3500, [(3500, 20000)], samples),
            (chunks, .25, 2048, "microvolts", 0, [(0, 5000), (6000, 20000)], samples),
            (chunks[:-1] + [np.ones(3)], .25, 2048, "microvolts", 0, [(0, 20000)], samples),
            (chunks, .25, 2048, "counts", 0, [(0, 20000)], samples),
            (chunks, .25, 2048, "microvolts", 0, [(0, 20000)], [4000] * 8),
        ]
        for args in cases:
            with self.assertRaises(ValueError):
                c.native_epoch(*args)

    def test_trial_mean_energy_not_trial_energy(self):
        a = np.zeros((8, 5120))
        a[:, 1024:] = np.array([1., -1.] * 4)[:, None]
        y, halves = c.waveform_targets(a, np.zeros_like(a))
        np.testing.assert_array_equal(y, np.zeros(5))
        np.testing.assert_allclose(halves, np.log(2))

    def test_equal_gain_energy_conversion_and_unequal_block(self):
        record, d = fixture()
        gains = {name: .25 for pair in record["receivers"] for name in pair}
        original = d["y"].copy()
        c.convert_count_energies(d, record, gains)
        np.testing.assert_allclose(d["y"], np.log1p(np.expm1(original) * .25 ** 2))
        gains["R2"] = .5
        with self.assertRaisesRegex(ValueError, "unequal_channel_gains"):
            c.convert_count_energies(d, record, gains)

    def test_joint_semantics_and_unseen_receiver_fallback(self):
        _, d = fixture()
        prior = np.zeros_like(d["y"])
        cal = d["index"][:, 1] == 0
        frozen = c.predict(prior, d, cal, "interaction", 1.)
        fallback = c.predict(prior, d, cal, "interaction_joint_fallback", 1.)
        joint = c.predict(prior, d, cal, "joint_simultaneous", 1.)
        np.testing.assert_allclose(fallback[~cal], joint[~cal])
        self.assertFalse(np.allclose(frozen, fallback))
        for method in c.METHODS:
            np.testing.assert_array_equal(c.predict(prior, d, np.zeros(12, bool), method, 1.), prior)

    def test_toy_full_refit_and_independent_verify(self):
        record, d = fixture()
        data, plans = {}, {}
        for i in range(4):
            subject = f"P{i}"
            plans[subject] = dict(record, subject=subject)
            data[subject] = {k: v.copy() for k, v in d.items()}
            data[subject]["y"] += i * .01
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            for subject in data:
                c.atomic_npz(output / f"{subject}-validated.npz",
                             **{k: data[subject][k] for k in ("x", "y", "halves", "index")})
            c.atomic_json(output / "validated-plan.json", list(plans.values()))
            c.refit(data, plans, output, 100)
            c.seal(output, {"validated_patients": sorted(data), "failures": {}}, "corrected_refit_complete")
            self.assertEqual(c.verify(output)["status"], "passed_bounded_saved_prediction_rescoring")
            p = output / "patient-results.json"
            p.write_text("[]")
            with self.assertRaisesRegex(ValueError, "manifest_changed"):
                c.verify(output)


if __name__ == "__main__":
    unittest.main()
