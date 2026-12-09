"""Persist selected headline rows verbatim from final comparisons."""
import json
from pathlib import Path

p = Path.home() / "research/model-centered-package-20261204/performance"
metrics = json.loads((p/"results/metrics.json").read_text())
rows = []
for r in metrics["comparisons"]:
    if r["window"] != "equal_window" or r["budget"] not in [1, 2]:
        continue
    if (r["dataset"] == "discovery_exploratory" and
        (r["candidate"], r["control"]) in [
            ("selected_joint", "selected_joint_same_base_population"),
            ("source_policy", "source_policy_same_base_joint"),
            ("ridge+joint", "ridge+population"),
            ("extratrees+joint", "extratrees+population")]):
        rows.append(r)
    if (r["dataset"] in ["mayo_primary", "mayo_strict_timing", "mayo_plateau_baseline"]
        and r["design"] == "original"
        and (r["candidate"], r["control"]) in [
            ("joint", "population"), ("patient", "population"),
            ("interaction", "joint"), ("joint", "baseline_calibration"),
            ("baseline_joint", "baseline_calibration"),
            ("baseline_interaction", "baseline_joint")]):
        rows.append(r)
result = dict(
    source="results/metrics.json", rows=rows,
    verification=json.loads((p/"results/verification.json").read_text()),
    limits=[
        "Separate target-log scales; no voltage or physiological timing extrapolation.",
        "Percentage ratio of patient-macro MSEs is not mean patient percentage.",
        "Patient bootstrap seed differs from historical report; descriptive only.",
        "Historical forced/fixed sensitivity arrays unavailable; aggregate-only files labeled separately.",
        "Mayo raw target reconstruction was not repeated here; exact saved validated target identity checked.",
        "Discovery final exploratory magnitude gains are modest on macro-ratio scale; do not call them universally substantial.",
        "No equivalence, causal mediation, clinical-time saving, literature firstness, or refits."])
(p/"headline_results.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
print("Persisted", p/"headline_results.json")
