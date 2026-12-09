"""Audit masks and run exploratory LOPO waveform templates on GCP.

Scores use sample indices, not an unverified physiological time axis.
No author activation, global embeddings, or test waveform values are features.
"""
import collections
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from thalamocortical_metadata_pilot import TH, NONCORTEX, eligible
from thalamocortical_model_readiness import build

ROOT = Path.home() / "research"
OUT = ROOT / "artifacts" / "waveform-pilot-v1"
OUT.mkdir(parents=True, exist_ok=False)
raw = (ROOT / "artifacts/metadata-v2/metadata.csv").read_bytes()
rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
summaries, folds = build(rows)
groups = collections.defaultdict(list)
for i, row in enumerate(rows):
    groups[row["aSubID"], row["stim_chan"], row["record_chan"]].append(i)
entries = []
for key, indices in sorted(groups.items()):
    rr = [rows[i] for i in indices]
    if not all(eligible(r) for r in rr):
        continue
    identities = {(r["umapAct"], r["JP_label_out"], r["JP_label_in"],
                   r["sc1"], r["sc2"], r["rc1"], r["rc2"]) for r in rr}
    if len(identities) != 1:
        continue
    r = rr[0]
    if r["JP_label_out"] not in TH or r["JP_label_in"] in NONCORTEX:
        continue
    entries.append({"patient": key[0], "source": key[1], "receiver": key[2],
                    "anatomy": [r["JP_label_out"], r["JP_label_in"]],
                    "indices": indices})
needed = sorted({i for e in entries for i in e["indices"]})
lookup = {i: j for j, i in enumerate(needed)}
selected = np.empty((len(needed), 2201), dtype=np.float32)
nonfinite = []
with h5py.File(Path.home() / "ccep-transfer/waveforms.mat", "r") as handle:
    wave = handle["zccep_clean"]
    if wave.shape != (2201, len(rows)):
        raise RuntimeError("Waveform/metadata dimensions differ")
    mask_raw = np.asarray(handle["badChan_new"]).reshape(-1)
    if not np.all(np.isfinite(mask_raw)) or not np.all(mask_raw == np.floor(mask_raw)):
        raise RuntimeError("Invalid exclusion indices")
    mask = set(mask_raw.astype(int).tolist())
    if not all(1 <= i <= len(rows) for i in mask):
        raise RuntimeError("Mask outside MATLAB row range")
    for start in range(0, len(rows), 4096):
        stop = min(len(rows), start + 4096)
        block = wave[:, start:stop]
        invalid = ~np.isfinite(block).all(axis=0)
        nonfinite.extend((np.flatnonzero(invalid) + start).tolist())
        take = [i for i in needed if start <= i < stop]
        if take:
            selected[[lookup[i] for i in take]] = block[:, np.array(take)-start].T
        print(f"Waveform audit: {stop}/{len(rows)} rows", flush=True)
mask_zero = {i-1 for i in mask}
nonfinite_set = set(nonfinite)
audit = {
    "metadata_sha256": hashlib.sha256(raw).hexdigest(),
    "metadata_rows": len(rows), "waveform_shape_hdf5": [2201, len(rows)],
    "final_mask_count": len(mask), "nonfinite_rows": len(nonfinite_set),
    "masked_but_finite": len(mask_zero-nonfinite_set),
    "nonfinite_but_unmasked": len(nonfinite_set-mask_zero),
    "mask_interpretation": "MATLAB 1-based indices; compare with complete finite scan",
    "eligible_directed_keys_before_mask": len(entries),
    "aggregation": "Arithmetic mean of all finite, unmasked repeat blocks; no quality ranking",
    "time_zero": "unresolved; scores use sample indices only",
    "normalization": "inherited supplied zccep_clean; not raw voltage",
}
valid_entries, targets = [], []
for entry in entries:
    valid = [i for i in entry["indices"] if i not in mask_zero and i not in nonfinite_set]
    if not valid:
        continue
    entry["valid_indices"] = valid
    valid_entries.append(entry)
    targets.append(selected[[lookup[i] for i in valid]].mean(axis=0))
targets = np.asarray(targets)
del selected
index = {(e["patient"], e["source"], e["receiver"]): i
         for i, e in enumerate(valid_entries)}
patients = np.array([e["patient"] for e in valid_entries])
anatomies = [tuple(e["anatomy"]) for e in valid_entries]
receivers = [a[1] for a in anatomies]
np.save(OUT / "targets.npy", targets)
(OUT / "entries.json").write_text(json.dumps(valid_entries))
(OUT / "splits.json").write_text(json.dumps(folds))
audit["eligible_directed_keys_after_mask"] = len(valid_entries)
audit["patients_after_mask"] = len(set(patients))
(OUT / "audit.json").write_text(json.dumps(audit, indent=2))
print("AUDIT", json.dumps(audit), flush=True)

def metric(y, pred):
    # Excludes the first 220 samples, without assigning a physiological time.
    error = y[:, 220:] - pred[:, 220:]
    return {"mse": float(np.mean(error.astype(np.float64)**2)),
            "mae": float(np.mean(np.abs(error))),
            "target_mean_square": float(np.mean(y[:, 220:].astype(np.float64)**2))}

results = []
cache = {}
for fold in folds:
    patient = fold["outer_test_patient"]
    def indices(part):
        return [index[(patient, e["source"], e["receiver"])]
                for e in fold[part] if (patient, e["source"], e["receiver"]) in index]
    test, calibration = indices("test"), indices("calibration")
    if not test:
        continue
    if patient not in cache:
        train = np.flatnonzero(patients != patient)
        global_mean = targets[train].mean(axis=0)
        grouped = collections.defaultdict(list)
        for i in train:
            grouped[anatomies[i]].append(i)
        means = {key: targets[ix].mean(axis=0) for key, ix in grouped.items()}
        cache[patient] = (global_mean, means)
    global_mean, means = cache[patient]
    pred = np.array([means.get(anatomies[i], global_mean) for i in test])
    calibrated = pred.copy()
    # Fixed, exploratory shrinkage: a receiver-region-specific residual learned
    # exclusively from permitted calibration sources. No test-dependent scaling.
    residuals = collections.defaultdict(list)
    for i in calibration:
        residuals[receivers[i]].append(targets[i]-means.get(anatomies[i], global_mean))
    for j, i in enumerate(test):
        residual = residuals.get(receivers[i], [])
        if residual:
            calibrated[j] += np.sum(residual, axis=0) / (len(residual)+10)
    models = {"zero": np.zeros_like(pred),
              "population_mean": np.broadcast_to(global_mean, pred.shape),
              "anatomy_template": pred, "calibrated_anatomy_template": calibrated}
    for model, prediction in models.items():
        results.append({"patient": patient, "budget": fold["calibration_group_budget"],
                        "model": model, "test_pairs": len(test),
                        "calibration_pairs": len(calibration),
                        **metric(targets[test], prediction)})
    print(f"Scored {patient}, budget {fold['calibration_group_budget']}", flush=True)
summary = []
for budget in (0, 1, 2):
    for model in ("zero", "population_mean", "anatomy_template", "calibrated_anatomy_template"):
        subset = [r for r in results if r["budget"] == budget and r["model"] == model]
        if subset:
            summary.append({"budget": budget, "model": model, "patients": len(subset),
                            "patient_macro_mse": float(np.mean([r["mse"] for r in subset])),
                            "patient_macro_mae": float(np.mean([r["mae"] for r in subset]))})
report = {"status": "exploratory_templates_complete", "audit": audit,
          "score_samples_zero_based": [220, 2200], "summary": summary,
          "limitations": ["No confirmed physiological timing or normalization definition",
                          "Inherited preprocessing and retrospective cohort selection",
                          "Calibration shrinkage fixed at 10, not tuned",
                          "Budget 2 has a different patient population; use paired comparisons",
                          "No low-rank or stable-state-space comparator fitted yet"],
          "results": results}
(OUT / "report.json").write_text(json.dumps(report, indent=2))
print("PILOT_COMPLETE", json.dumps(summary), flush=True)
