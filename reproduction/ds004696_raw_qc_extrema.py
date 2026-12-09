"""Explore observed repeated digital boundary candidates; no ADC rail assumption."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ds004696_raw_qc import BASE, MASKS, T, digest, longest_plateau, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--qc", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from pymef.mef_session import MefSession
    plans = json.loads((args.root/"frozen-acquisition-plan.json").read_text())
    reports, details = {}, []
    masks = [BASE, (T >= -.05)&(T<0), (T >= 0)&(T<.02), *MASKS]
    labels = ["baseline", "pre_event_last50ms", "early0_20ms", "20_100ms",
              "100_250ms", "250_500ms", "500_1000ms", "1000_2000ms"]
    # Value selected from observed QC maximum, explicitly exploratory, no outcome tuning.
    candidate = 131071
    for r in plans:
        patient = r["subject"]
        with np.load(args.qc/f"{patient}-qc.npz") as q:
            selected = q["index"][q["digital_abs_max_count"] == candidate].copy()
            targets = q["window_target"].copy()
            index = q["index"].copy()
        if not len(selected):
            continue
        receipt = json.loads((args.root/"producer-receipts"/f"{patient}.json").read_text())
        before = digest(args.root/f"{patient}-targets.npz")
        session = MefSession(str(args.root/"raw"/r["recording_dir"]), password="", read_metadata=True)
        patient_details = []
        try:
            for si in sorted(set(selected[:, 0])):
                receivers = selected[selected[:, 0] == si, 1]
                channels = sorted({c for ri in receivers for c in r["receivers"][ri]})
                counts = {c: np.stack([session.read_ts_channels_sample([c], [[s-1024, s+4096]])[0]
                                      for s in r["sources"][si]["samples"]]) for c in channels}
                for ri in receivers:
                    a, b = r["receivers"][ri]
                    digital = np.stack((counts[a], counts[b]))
                    hit = np.abs(digital) == candidate
                    regions = {}
                    for label, mask in zip(labels, masks):
                        regions[label] = {"samples": int(hit[:, :, mask].sum()),
                                          "endpoint_trials": int(np.any(hit[:, :, mask], axis=2).sum())}
                    runs = []
                    for ci, channel in enumerate((a, b)):
                        for ti in range(8):
                            for sign in (-1, 1):
                                mask = digital[ci, ti] == sign*candidate
                                changes = np.diff(np.r_[False, mask, False].astype(int))
                                for lo, hi in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
                                    runs.append({"channel": channel, "trial": ti, "value": sign*candidate,
                                                 "length_samples": int(hi-lo),
                                                 "relative_start_ms": float(T[lo]*1000),
                                                 "relative_end_ms": float((hi-1024)/2048*1000)})
                    row = {"patient": patient, "source": int(si), "receiver": int(ri),
                           "candidate_abs_count": candidate, "positive_hits": int((digital==candidate).sum()),
                           "negative_hits": int((digital==-candidate).sum()), "regions": regions,
                           "runs": runs, "raw_counts_sha256": hashlib.sha256(digital.tobytes()).hexdigest()}
                    patient_details.append(row)
        finally:
            session.close()
        assert digest(args.root/f"{patient}-targets.npz") == before
        reports[patient] = {"candidate_rows": len(selected), "candidate_sources": len(set(selected[:,0])),
            "total_rows": len(index), "region_rows_with_hit": {
                label: sum(d["regions"][label]["samples"]>0 for d in patient_details) for label in labels},
            "longest_boundary_run_samples": max(run["length_samples"] for d in patient_details for run in d["runs"]),
            "positive_hits": sum(d["positive_hits"] for d in patient_details),
            "negative_hits": sum(d["negative_hits"] for d in patient_details)}
        selected_mask = np.array([tuple(k) in set(map(tuple, selected)) for k in index])
        reports[patient]["window_target_median_candidate_rows"] = np.median(targets[selected_mask],0).tolist()
        reports[patient]["window_target_median_other_rows"] = np.median(targets[~selected_mask],0).tolist()
        details.extend(patient_details)
    save(args.output/"candidate-extrema-details.json", details)
    save(args.output/"candidate-extrema-summary.json", {"status": "exploratory_observed_boundary_localization_complete",
         "candidate": candidate, "patients": reports, "source_sha256": digest(__file__),
         "qc_manifest_sha256": digest(args.qc/"manifest.json"),
         "interpretation": "Repeated +/-131071 is a candidate digital boundary, not a certified hardware rail. "
                           "Selection from QC digital maxima, no model outcomes or thresholds tuned. "
                           "Target group differences are descriptive and receiver/source confounded."})
    save(args.output/"manifest.json", {p.name: digest(p) for p in args.output.iterdir() if p.is_file()})
    print("EXTREMA_COMPLETE", json.dumps(reports), flush=True)


if __name__ == "__main__":
    main()
