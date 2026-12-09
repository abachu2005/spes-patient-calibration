"""Supplementary independent custody/split/inference audit; sealed output read-only."""
import argparse
import json
from pathlib import Path

import numpy as np

import ds004696_plateau_baseline as s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()
    out = args.output
    s.assert_manifest(out)
    start = s.read(out / "start-receipt.json")
    for p, sha in start["hashes"].items():
        s.c.require(s.c.digest(p) == sha, "independent_input_custody")
    s.c.require(s.c.digest(s.c.__file__) == "c312b86c377268a825e97e42c47b4eff5014932421914b66795b09de9c2579ba",
                "snapshot_identity")
    data, plans = {}, {r["subject"]: r for r in s.read(out / "validated-plan.json")}
    timing = Path(next(p for p in start["hashes"] if p.endswith("/timing-amendment-receipt.json"))).parent
    qc = Path(next(p for p in start["hashes"] if p.endswith("/sub-01-qc.npz"))).parent
    data, _ = s.load_inputs(timing, qc)
    check = s.verify(out, data, plans)
    contexts = 0
    for row in s.read(out / "patient-results.json"):
        if row["status"] != "valid":
            continue
        d = data[row["patient"]]
        for method, tuning in row["tuning"].items():
            scores = {float(k): v for k, v in tuning["scores"].items()}
            s.c.require(tuple(sorted(scores)) == s.c.ALPHAS and
                        tuning["selected"] == min(scores, key=scores.get), "fixed_grid_minimum")
        for i in range(row["valid_partitions"]):
            prefix = f"{row['patient']}-b{row['budget']}-p{i}"
            support = s.read(out / (prefix + "-support.json"))
            s.c.require(support["actual"] == row["budget"] and support["held_components"] >= 2,
                        "actual_budget")
            with np.load(out / (prefix + "-predictions.npz")) as z:
                cal = z["cal"]
                poison = dict(d, y=d["y"].copy())
                poison["y"][~cal] = np.nan
                for method in s.c.METHODS:
                    pred = s.c.predict(z["population"], poison, cal, method, row["tuning"][method]["selected"])
                    s.c.require(np.allclose(pred, z[method], rtol=1e-12, atol=1e-12),
                                "original_response_methods_unacquired_label_noninterference")
                s.c.require(not np.any((z["test"] | cal) & ~d["usable"]), "masked_row_no_use")
            contexts += 1
    for audit in s.read(out / "baseline-nested-audit.json"):
        rest = sorted(set(plans) - {audit["outer"], audit["inner"]})
        s.c.require(audit["fit_patients"] == rest and audit["selection_patients"] == rest,
                    "exact_nested_training_and_selection")
    for audit in s.read(out / "nested-fit-audit.json"):
        s.c.require(audit["geometry_selection_patients"] == audit["fit_patients"], "geometry_selection_leak")
    for p, d in data.items():
        with np.load(out / f"{p}-row-mask.npz") as z:
            s.c.require(np.array_equal(z["index"], d["index"]) and np.array_equal(z["usable"], d["usable"]),
                        "mask_sidecar_binding")
    for comp in s.read(out / "paired-comparisons.json"):
        boot = s.c.bootstrap({p: np.asarray(v) for p, v in comp["patient_differences"].items()}, 10000)
        s.c.require(all(comp[k] == boot[k] for k in boot), "independent_bootstrap")
    s.c.atomic_json(args.receipt, {"status": "passed_supplementary_audit",
        "method_contexts": check["checked_method_contexts"], "partitions": contexts,
        "original_response_inference_poison": True, "fixed_grid_selection": True,
        "mask_sidecars_and_budget_identity": True, "nested_geometry_and_baseline_selection": True,
        "input_custody": True, "manifest_sha256": s.c.digest(out / "manifest.json"),
        "auditor_sha256": s.c.digest(__file__)})
    print("SUPPLEMENTARY_AUDIT_PASSED", contexts, flush=True)


if __name__ == "__main__":
    main()
