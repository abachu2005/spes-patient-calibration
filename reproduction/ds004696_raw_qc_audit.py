"""Independent saved-QC reconciliation and descriptive diagnostics, no model fit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dist(x):
    return dict(zip(("p05", "median", "p95"), map(float, np.quantile(x, [.05, .5, .95]))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--qc", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    assert args.output.resolve() not in (args.root.resolve(), args.qc.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.qc/"manifest.json").read_text())
    assert all(sha(args.qc/name) == value for name, value in manifest.items())
    start = json.loads((args.qc/"start.json").read_text())
    assert all(sha(path) == value for path, value in start["hashes"].items())
    records = json.loads((args.root/"frozen-acquisition-plan.json").read_text())
    results = {}
    for r in records:
        subject = r["subject"]
        headers = json.loads((args.root/"producer-receipts"/f"{subject}.json").read_text())["headers"]
        with np.load(args.root/f"{subject}-targets.npz") as cache:
            expected = []
            original = dict(zip(map(tuple, cache["index"]), cache["y"]))
            for si, ri in cache["index"]:
                endpoints = r["receivers"][ri]
                if all(all(any(a <= s-1024 and s+4096 <= b for a, b in headers[c]["intervals"])
                           for s in r["sources"][si]["samples"]) for c in endpoints):
                    expected.append((si, ri))
        with np.load(args.qc/f"{subject}-qc.npz") as q:
            index = q["index"]
            assert list(map(tuple, index)) == expected
            target = np.stack([original[tuple(k)] for k in index])
            np.testing.assert_allclose(q["window_target"], target, rtol=0, atol=1e-12)
            variance = q["window_variance_mean_proxy_log_energy"]
            baseline = q["baseline_mean_log_energy"]
            assert np.isfinite(target).all()
            source_means = [baseline[index[:, 0] == s].mean() for s in sorted(set(index[:, 0]))]
            # Receiver-center only for descriptive scale decomposition, not inference.
            centered = baseline.copy()
            for receiver in set(index[:, 1]):
                m = index[:, 1] == receiver
                centered[m] -= centered[m].mean()
            source_centered = [centered[index[:, 0] == s].mean() for s in sorted(set(index[:, 0]))]
            # Fractions are descriptive sample summaries, no physiological threshold.
            results[subject] = {
                "rows": len(index), "sources": len(set(index[:, 0])),
                "source_receiver_trials": len(index)*8,
                "baseline_trial_rms_uv": dist(q["baseline_trial_rms_uv"]),
                "baseline_trial_rms_max_min_ratio": dist(q["baseline_rms_max_min_ratio"]),
                "baseline_half_shift_abs_uv": dist(np.abs(q["baseline_half_shift_uv"])),
                "baseline_slope_abs_uv_per_s": dist(np.abs(q["baseline_slope_uv_per_s"])),
                "baseline_line50_fraction": dist(q["baseline_line50_fraction"]),
                "baseline_line60_fraction": dist(q["baseline_line60_fraction"]),
                "source_baseline_mean_log_energy": dist(source_means),
                "receiver_centered_source_baseline_log_energy": dist(source_centered),
                "baseline_source_mean_p95_minus_p05": float(np.quantile(source_means,.95)-np.quantile(source_means,.05)),
                "receiver_centered_source_baseline_p95_minus_p05": float(np.quantile(source_centered,.95)-np.quantile(source_centered,.05)),
                "early_peak_uv": dist(q["early_peak_uv"]),
                "window_peak_uv": [dist(q["window_peak_uv"][:, w]) for w in range(5)],
                "window_target": [dist(target[:, w]) for w in range(5)],
                "window_target_minus_baseline_log_energy": [dist(target[:, w]-baseline) for w in range(5)],
                "window_fraction_target_below_baseline_energy": [float(np.mean(target[:, w]<baseline)) for w in range(5)],
                "window_fraction_target_below_variance_mean_proxy": [float(np.mean(target[:, w]<variance[:, w])) for w in range(5)],
                "window_variance_proxy_to_mean_energy_ratio": [dist(np.expm1(variance[:, w])/np.maximum(np.expm1(target[:, w]),1e-300)) for w in range(5)],
                "window_first_last4_abs_log_energy_difference": [dist(np.abs(q["window_first4_last4_target_difference"][:, w])) for w in range(5)],
                "trial_baseline_rms_drift_abs_r": dist(np.abs(q["trial_baseline_rms_drift_r"])[np.isfinite(q["trial_baseline_rms_drift_r"])]),
                "digital_longest_plateau_samples": dist(q["digital_longest_plateau_samples"]),
                "digital_abs_max_count": float(q["digital_abs_max_count"].max()),
                "digital_plateau_rows_over_one_sample": int(np.sum(q["digital_longest_plateau_samples"]>1)),
            }
    report = {"status": "passed_independent_index_target_and_custody_checks",
              "qc_manifest_sha256": sha(args.qc/"manifest.json"), "audit_source_sha256": sha(__file__),
              "patient_diagnostics": results,
              "limitations": ["No physiological noise floor or clinical artifact threshold.",
                  "No per-trial rejection, waveform filtering, model refitting or inference baseline normalization.",
                  "Source effects are descriptive and can combine time, stimulation and receiver selection.",
                  "Candidate mains fractions use short-baseline sinusoid fits; no attribution of generator.",
                  "Local digital extrema and plateaus cannot establish ADC saturation without rail metadata.",
                  "Variance/8 is not a validated independent-trial uncertainty model.",
                  "Baseline and endpoint metrics share signals with targets; associations are diagnostic, not causal validation."]}
    (args.output/"audit.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    import pymef.mef_session as session
    reader_hashes = {str(Path(session.__file__)): sha(session.__file__)}
    (args.output/"reader-python-hash.json").write_text(json.dumps(reader_hashes, indent=2)+"\n")
    (args.output/"manifest.json").write_text(json.dumps({p.name: sha(p) for p in args.output.iterdir() if p.is_file()}, indent=2)+"\n")
    print("AUDIT_COMPLETE", sum(v["rows"] for v in results.values()))


if __name__ == "__main__":
    main()
