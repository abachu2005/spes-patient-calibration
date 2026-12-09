"""Integration checks against persisted numerical deliverables, stdlib only."""
import csv
import hashlib
import json
from pathlib import Path
import math

root = Path.home() / "research/model-centered-package-20261204/performance"
output = root / "results"
verification = json.loads((output / "verification.json").read_text())
assert verification["status"] == "passed"
assert verification["prediction_refits"] == 0
assert verification["maximum_absolute_reference_error"] < 1e-9
assert verification["counts"]["mayo_prediction_target_and_support_checks"] > 600
assert verification["counts"]["discovery_target_rows_reconstructed"] == 16060
hashes = json.loads((output / "output_hashes.json").read_text())
for name, sha in hashes.items():
    assert hashlib.sha256((output/name).read_bytes()).hexdigest() == sha, name
with (output / "metrics.csv").open() as f:
    metrics = list(csv.DictReader(f))
with (output / "comparisons.csv").open() as f:
    comparisons = list(csv.DictReader(f))
for row in metrics:
    assert math.isclose(float(row["macro_rmse"])**2, float(row["macro_mse"]), rel_tol=1e-12)
for row in comparisons:
    a, b = float(row["candidate_macro_mse"]), float(row["control_macro_mse"])
    assert math.isclose(float(row["delta_macro_mse"]), a-b, abs_tol=1e-12)
    if b > 0:
        assert math.isclose(float(row["percent_macro_mse_reduction"]), 100*(b-a)/b, abs_tol=1e-10)
    assert sum(int(row[k]) for k in ["improved_patients", "worsened_patients", "tied_patients"]) == int(row["patients"])
datasets = {r["dataset"] for r in metrics}
assert datasets == {"discovery_exploratory", "discovery_certified", "discovery_exact_kernel",
                    "mayo_primary", "mayo_strict_timing", "mayo_plateau_baseline"}
for dataset in datasets:
    assert {r["window"] for r in metrics if r["dataset"] == dataset} == {"0","1","2","3","4","equal_window"}
assert any(r["design"] == "matched_cost" for r in metrics)
assert all(any(r["design"] == "leave_out_"+label for r in metrics)
           for label in ["antTH", "midTH", "pstTH"])
print(json.dumps(dict(status="passed", hashed_outputs=len(hashes),
                      macro_rows=len(metrics), paired_rows=len(comparisons),
                      datasets=sorted(datasets)), indent=2))
