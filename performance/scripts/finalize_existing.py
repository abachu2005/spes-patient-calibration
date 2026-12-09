"""Upgrade an independently rescored result into final deterministic package outputs.

Useful only after a full run of rescore.py; normal regeneration uses rescore.py.
"""
import json
from pathlib import Path
from rescore import Run

root = Path.home() / "research"
output = root / "model-centered-package-20261204/performance/results"
run = Run(root, output)
run.contexts = json.loads((output / "context_metrics.json").read_text())
run.provenance = {r["path"]: r for r in json.loads((output / "provenance_index.json").read_text())}
verification = json.loads((output / "verification.json").read_text())
run.checks.update(verification["counts"])
run.max_error = verification["maximum_absolute_reference_error"]
den = json.loads((output / "denominators.json").read_text())
for row in den["contexts"]:
    key = tuple(row[k] for k in ["dataset", "design", "task", "budget", "patient", "context"])
    run.supports[key] = {k: v for k, v in row.items()
                         if k not in ["dataset", "design", "task", "budget", "patient", "context"]}
for row in run.contexts:
    if row["dataset"] == "discovery_certified" and row["design"] == "original":
        key = tuple(row[k] for k in ["dataset", "design", "task", "budget", "patient", "context"])
        if key not in run.supports:
            manifest = root / "artifacts/thalamocortical_exact_budget_v2" / (
                "split_manifest.json" if row["task"] == "single" else "pair_manifest.json")
            records = run.read(manifest)
            v = next(v for v in records if v["patient"] == row["patient"]
                     and v["budget"] == row["budget"]
                     and "_".join(map(str, v["held"])) == row["context"])
            run.supports[key] = dict(row["denominators"], test=v["test_indices"], cal=v["cal_indices"])
run.matched_budget_support()
run.supplementary()
run.write()
