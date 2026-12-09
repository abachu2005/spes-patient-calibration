"""Isolated synthetic regressions, plus retained native_epoch defect reproduction."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import certifier_snapshot as c
import continuity as fix
import runner


class TimingTests(unittest.TestCase):
    def test_retained_snapshot_hash(self):
        self.assertEqual(c.digest(c.__file__), runner.SNAPSHOT_SHA256)

    def test_native_epoch_defect_and_correction(self):
        chunks = [np.ones(5120)] * 8
        samples = list(range(2048, 18432, 2048))
        intervals = [(0, 3000), (3000, 50000)]
        self.assertEqual(c.native_epoch(chunks, 2., 2048, "microvolts",
                                       0, intervals, samples).shape, (8, 5120))
        with self.assertRaisesRegex(ValueError, "native_time_discontinuity"):
            fix.native_epoch(chunks, 2., 2048, "microvolts", 0, intervals, samples)

    def test_all_nine_audited_crossings(self):
        for p, s, t, sample, boundary, rows in fix.AFFECTED:
            with self.subTest(patient=p, source=s, trial=t):
                intervals = [(0, boundary), (boundary, sample + 10000)]
                with self.assertRaisesRegex(ValueError, "native_time_discontinuity"):
                    fix.epoch_checks(sample, 0, intervals, intervals)
        self.assertEqual(sum(a[-1] for a in fix.AFFECTED), 105)

    def test_supported_epoch_and_half_open_boundaries(self):
        self.assertTrue(fix.epoch_checks(2048, 0, [(0, 3000), (3000, 9000)],
                                        [(0, 9000)])["sample_coverage"])
        # Equality at either epoch endpoint is valid (half-open epoch).
        for intervals in ([(0, 1024), (1024, 6144)], [(0, 6144), (6144, 9000)]):
            fix.epoch_checks(2048, 0, [(0, 9000)], intervals)
        chunks = [np.ones(5120)] * 8
        samples = list(range(2048, 18432, 2048))
        np.testing.assert_array_equal(
            fix.native_epoch(chunks, .5, 2048, "microvolts", 0, [(0, 50000)], samples),
            c.native_epoch(chunks, .5, 2048, "microvolts", 0, [(0, 50000)], samples))

    def test_sample_coverage_and_time_checks_separate(self):
        with self.assertRaisesRegex(ValueError, "native_gap_or_end"):
            fix.epoch_checks(2048, 0, [(0, 3000), (3001, 9000)], [(0, 9000)])
        with self.assertRaisesRegex(ValueError, "native_start_sample"):
            fix.epoch_checks(100, 0, [(0, 9000)], [(0, 9000)])
        for intervals in ([(0, 3000), (2000, 9000)], [(0, 0)], [(0., 9000)]):
            with self.assertRaisesRegex(ValueError, "invalid_native_intervals"):
                fix.epoch_checks(2048, 0, intervals, intervals)

    def test_whole_source_mask_and_identity(self):
        subject, source, trial, event, _, rows = fix.AFFECTED[0]
        sources = [{"samples": list(range(8))} for _ in range(source + 1)]
        sources[source]["samples"][trial] = event
        record = {"subject": subject, "sources": sources}
        index = np.array([(source, i) for i in range(rows)] + [(0, 0), (0, 1)])
        y = np.arange(len(index) * 5).reshape(-1, 5)
        d = {"index": index.copy(), "y": y.copy(), "usable": np.ones(len(index), bool)}
        keys = fix.exclude_sources(d, record)
        self.assertEqual(len(keys), rows)
        np.testing.assert_array_equal(d["index"], index)
        np.testing.assert_array_equal(d["y"], y)
        self.assertFalse(d["usable"][:rows].any())
        self.assertTrue(d["usable"][rows:].all())
        d["usable"][:] = True
        d["index"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "audited_source_row_count"):
            fix.exclude_sources(d, record)

    def test_independent_hierarchy_matches_and_detects_support(self):
        rng = np.random.default_rng(55)
        index = np.array([(s, r) for s in range(6) for r in range(3)
                          if not (s == 5 and r == 2)])
        components = np.array([f"C{s // 2}" for s, r in index])
        y = rng.random((len(index), 5))
        pred = rng.random(y.shape)
        d = dict(index=index, components=components, y=y)
        for selected in (np.ones(len(index), bool), index[:, 1] == 0):
            independent, denominators = runner.independent_metrics(y, pred, index, components, selected)
            original = c.score(d, pred, selected)
            self.assertEqual(denominators, original["denominators"])
            for metric, actual in independent.items():
                if actual is None:
                    self.assertIsNone(original[metric])
                else:
                    np.testing.assert_allclose(actual, original[metric], rtol=1e-12, atol=1e-12)

    def test_invalid_chunk_contracts_preserved(self):
        samples = list(range(2048, 18432, 2048))
        for chunks, factor, fs, units, reason in (
                ([np.ones(5120)] * 7, 1, 2048, "microvolts", "native_chunk_count"),
                ([np.ones(5119)] * 8, 1, 2048, "microvolts", "native_missing_or_ragged"),
                ([np.ones(5120)] * 8, 0, 2048, "microvolts", "native_conversion"),
                ([np.ones(5120)] * 8, 1, 1024, "microvolts", "native_units_frequency")):
            with self.assertRaisesRegex(ValueError, reason):
                fix.native_epoch(chunks, factor, fs, units, 0, [(0, 50000)], samples)

    def test_realized_budget_and_training_mask(self):
        record = {"subject": "synthetic", "components": ["A", "B", "C", "D"]}
        index = np.array([(s, r) for s in range(4) for r in range(2)])
        components = np.array([record["components"][s] for s, r in index])
        usable = index[:, 0] != 0
        d = dict(index=index, components=components, usable=usable,
                 x=np.arange(80, dtype=float).reshape(8, 10) / 100,
                 y=np.ones((8, 5)))
        parts = c.partition_records(record, d, 2)
        self.assertTrue(any(p["actual"] == 1 and not p["valid"] for p in parts))
        self.assertTrue(all(not p["valid"] for p in parts))
        one = c.partition_records(record, d, 1)
        self.assertTrue(any(p["valid"] for p in one))
        for part in one:
            if part["valid"]:
                self.assertEqual(part["actual"], 1)
                self.assertEqual(part["held_components"], 2)
                self.assertFalse(np.any((part["cal"] | part["test"]) & ~usable))
        before = c.fit_population({"synthetic": d}, ["synthetic"], 1.).predict(d["x"])
        d["y"][~usable] = 1e12
        after = c.fit_population({"synthetic": d}, ["synthetic"], 1.).predict(d["x"])
        np.testing.assert_array_equal(before, after)


if __name__ == "__main__":
    unittest.main()
