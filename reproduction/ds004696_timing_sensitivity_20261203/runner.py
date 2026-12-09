"""Research-only whole-source timing sensitivity; never executes active source."""
import argparse
import json
from pathlib import Path

import numpy as np

import certifier_snapshot as c
from continuity import AFFECTED, epoch_checks, exclude_sources

SNAPSHOT_SHA256 = "c312b86c377268a825e97e42c47b4eff5014932421914b66795b09de9c2579ba"
ORIGINAL_STABLE_CACHE = c.stable_cache
LIMITATION = ("Physical SPES timing is not established: original event conversion/"
              "trigger localization and clock-correction provenance are missing. "
              "No timestamp remapping, constituent-trial removal, manuscript change, "
              "or scientific-readiness claim is made.")


def amended_cache(path, record):
    d, receipt = ORIGINAL_STABLE_CACHE(path, record)
    exclude_sources(d, record)
    return d, receipt


def header_rejections(root, records):
    """Apply strict contract to retained per-channel producer header intervals."""
    observed, checks = set(), []
    expected = {(p, s, t) for p, s, t, _, _, _ in AFFECTED}
    for record in records:
        subject = record["subject"]
        receipt = json.loads((root / "producer-receipts" / f"{subject}.json").read_text())
        for channel in record["selected_channels"]:
            header = receipt["headers"][channel]
            intervals = [tuple(i) for i in header["intervals"]]
            for si, source in enumerate(record["sources"]):
                for ti, sample in enumerate(source["samples"]):
                    try:
                        epoch_checks(sample, header["start_sample"], intervals, intervals)
                    except ValueError as exc:
                        c.require(str(exc) == "native_time_discontinuity",
                                  "unexpected_header_epoch_failure:" + str(exc))
                        observed.add((subject, si, ti))
                        checks.append({"subject": subject, "source": si, "trial": ti,
                                       "sample": sample, "channel": channel,
                                       "sample_coverage": True, "time_continuity": False})
    c.require(observed == expected, "strict_header_rejections_not_exact_nine")
    return {"distinct_rejected_epochs": [list(k) for k in sorted(observed)],
            "per_channel_rejections": checks,
            "scope": "retained producer header intervals, not new waveform decoding"}


def independent_metrics(truth, prediction, index, components, test):
    """Independent explicit hierarchy; does not call certifier scoring helpers."""
    errors = prediction - truth
    groups = sorted(set(components[test]))
    magnitude, row, contrasts, doubles, zero_c, zero_dd = [], [], [], [], [], []
    counts = dict(test_rows=int(test.sum()), test_sources=len(set(index[test, 0])),
                  test_components=len(groups), planned_component_pairs=0,
                  valid_contrast_pairs=0, valid_dd_component_pairs=0,
                  common_receiver_observations=0, dd_receiver_pairs=0)
    for group in groups:
        rows = np.flatnonzero(test & (components == group))
        sources = sorted(set(index[rows, 0]))
        magnitude.append(np.mean([np.mean(errors[rows[index[rows, 0] == s]] ** 2, 0)
                                  for s in sources], 0))
        row.append(np.mean(errors[rows] ** 2, 0))
    for ai, a in enumerate(groups):
        for b in groups[ai + 1:]:
            counts["planned_component_pairs"] += 1
            ea, ya = [], []
            for receiver in sorted(set(index[test, 1])):
                ar = np.flatnonzero(test & (components == a) & (index[:, 1] == receiver))
                br = np.flatnonzero(test & (components == b) & (index[:, 1] == receiver))
                if len(ar) and len(br):
                    ea.append(errors[ar].mean(0) - errors[br].mean(0))
                    ya.append(truth[ar].mean(0) - truth[br].mean(0))
            counts["common_receiver_observations"] += len(ea)
            if ea:
                contrasts.append(np.mean(np.square(ea), 0))
                zero_c.append(np.mean(np.square(ya), 0))
                counts["valid_contrast_pairs"] += 1
            ed, yd = [], []
            for i in range(len(ea)):
                for j in range(i + 1, len(ea)):
                    ed.append(ea[i] - ea[j])
                    yd.append(ya[i] - ya[j])
            counts["dd_receiver_pairs"] += len(ed)
            if ed:
                doubles.append(np.mean(np.square(ed), 0))
                zero_dd.append(np.mean(np.square(yd), 0))
                counts["valid_dd_component_pairs"] += 1
    avg = lambda values: np.mean(values, 0) if values else None
    return dict(magnitude=avg(magnitude), row_sensitivity=avg(row),
                contrast=avg(contrasts), double_difference=avg(doubles),
                zero_contrast=avg(zero_c), zero_double_difference=avg(zero_dd)), counts


def independent_verify(output):
    """Rescore stored arrays and masks with an independently written hierarchy."""
    output = Path(output)
    c.stable_cache = amended_cache
    bounded = c.verify(output)
    plans = {r["subject"]: r for r in json.loads((output / "validated-plan.json").read_text())}
    data = {p: amended_cache(output / f"{p}-validated.npz", r)[0] for p, r in plans.items()}
    results = json.loads((output / "patient-results.json").read_text())
    binding = json.loads((output / "timing-amendment-receipt.json").read_text())
    for p, d in data.items():
        bound = binding["patients"][p]
        c.require(c.digest(output / f"{p}-amended-mask.npz") == bound["amended_mask_sha256"]
                  and c.digest(output / f"{p}-validated.npz") == bound["retained_cache_sha256"],
                  "independent_cache_mask_binding")
        with np.load(output / f"{p}-amended-mask.npz", allow_pickle=False) as z:
            c.require(np.array_equal(z["index"], d["index"])
                      and np.array_equal(z["usable"], d["usable"]),
                      "independent_mask_identity")
    checked = 0
    metrics = (*c.METRICS, "zero_contrast", "zero_double_difference")
    for result in results:
        if result["status"] != "valid":
            continue
        p, b = result["patient"], result["budget"]
        d = data[p]
        aggregate = {m: {k: [] for k in metrics} for m in c.METHODS}
        for pi in range(result["valid_partitions"]):
            with np.load(output / f"{p}-b{b}-p{pi}-predictions.npz", allow_pickle=False) as z:
                c.require(np.array_equal(z["index"], d["index"]), "independent_index")
                c.require(not np.any((z["cal"] | z["test"]) & ~d["usable"]),
                          "excluded_row_in_prediction_evaluation")
                for m in c.METHODS:
                    scored, counts = independent_metrics(z["truth"], z[m], z["index"],
                                                         d["components"], z["test"])
                    recorded = result["context_metrics"][m][pi]
                    c.require(counts == recorded["denominators"], "independent_denominators")
                    for metric in metrics:
                        actual, expected = scored[metric], recorded[metric]
                        c.require((actual is None and expected is None) or
                                  (actual is not None and expected is not None and
                                   np.allclose(actual, expected, rtol=1e-12, atol=1e-12)),
                                  "independent_context_metric:" + metric)
                        if actual is not None:
                            aggregate[m][metric].append(actual)
                    checked += 1
        for m in c.METHODS:
            for metric in metrics:
                values = aggregate[m][metric]
                expected = result["metrics"][m][metric]
                c.require((not values and expected is None) or
                          (bool(values) and expected is not None and
                           np.allclose(np.mean(values, 0), expected, rtol=1e-12, atol=1e-12)),
                          "independent_patient_metric")
    reconciliation = json.loads((output / "timing-amendment-receipt.json").read_text())
    c.require(sum(int((~d["usable"]).sum()) for d in data.values()) == 105,
              "independent_exclusion_total")
    c.require(sum(len(d["index"]) for d in data.values()) == reconciliation["cached_rows"],
              "independent_cached_denominator")
    receipt = {"status": "passed_independent_saved_prediction_hierarchy",
               "checked_method_contexts": checked, "excluded_rows": 105,
               "manifest_sha256": c.digest(output / "manifest.json"),
               "bounded_verification": bounded, "limitations": LIMITATION}
    c.atomic_json(output / "independent-verification.json", receipt)
    return receipt


def compare_main(output, main):
    if not (main / "manifest.json").exists() or not (main / "verification.json").exists():
        return {"status": "primary_completion_not_available"}
    main_manifest = json.loads((main / "manifest.json").read_text())
    c.require(main_manifest["status"] == "corrected_refit_complete", "primary_not_complete")
    for name, sha in main_manifest["files"].items():
        c.require(c.digest(main / name) == sha, "primary_manifest_identity")
    old = {(r["patient"], r["budget"]): r for r in
           json.loads((main / "patient-results.json").read_text()) if r["status"] == "valid"}
    new = json.loads((output / "patient-results.json").read_text())
    rows = []
    for b in (0, 1, 2):
        paired = [r for r in new if r["status"] == "valid" and r["budget"] == b
                  and (r["patient"], b) in old]
        for method in c.METHODS:
            for metric in ("magnitude", "contrast"):
                valid = [r for r in paired if r["metrics"][method][metric] is not None
                         and old[(r["patient"], b)]["metrics"][method][metric] is not None]
                if not valid:
                    continue
                before = np.mean([old[(r["patient"], b)]["metrics"][method][metric]
                                  for r in valid], 0)
                after = np.mean([r["metrics"][method][metric] for r in valid], 0)
                rows.append({"budget": b, "method": method, "metric": metric,
                             "patients": [r["patient"] for r in valid],
                             "main": before.tolist(), "sensitivity": after.tolist(),
                             "difference": (after - before).tolist(),
                             "equal_window_main": float(before.mean()),
                             "equal_window_sensitivity": float(after.mean()),
                             "interpretation": "paired patients, amended support; not identical test rows"})
    return {"status": "complete", "main_manifest_sha256": c.digest(main / "manifest.json"),
            "comparisons": rows}


def run(args):
    c.require(args.draws > 0, "positive_bootstrap_draws")
    c.require(args.amendment is not None and args.amendment.is_file(),
              "amendment_required")
    c.require(not args.output.exists(), "new_isolated_output_required")
    c.require(c.digest(Path(c.__file__)) == SNAPSHOT_SHA256, "retained_snapshot_identity")
    c.require(c.digest(args.active_source) == SNAPSHOT_SHA256, "active_source_identity")
    c.require(not args.output.resolve().is_relative_to(args.root.resolve()),
              "isolated_output_required")
    c.stable_cache = ORIGINAL_STABLE_CACHE
    data, plans, report = c.certify(args.root, args.output, args.expected_producer,
                                  args.amendment, args.producer_source, args.unit_receipt)
    c.require(not report["failures"] and len(data) == 8 and report["refit_units_ready"],
              "complete_eight_patient_units_required")
    rejection_receipt = header_rejections(args.root, list(plans.values()))
    c.atomic_json(args.output / "strict-header-continuity.json", rejection_receipt)
    receipts = {}
    for subject, d in data.items():
        before = d["usable"].copy()
        keys = exclude_sources(d, plans[subject])
        c.require(np.array_equal(before & ~d["usable"],
                                 np.array([list(k) in keys for k in d["index"]])),
                  "exclusion_mask_exact")
        mask_path = args.output / f"{subject}-amended-mask.npz"
        c.atomic_npz(mask_path, index=d["index"], usable=d["usable"])
        receipts[subject] = {"original_cache_sha256": report["patients"][subject]["sha256"],
                             "retained_cache_sha256": c.digest(args.output / f"{subject}-validated.npz"),
                             "amended_mask_sha256": c.digest(mask_path),
                             "excluded_keys": keys, "cached_rows": len(d["index"]),
                             "original_usable_rows": int(before.sum()),
                             "amended_usable_rows": int(d["usable"].sum()),
                             "excluded_rows": len(keys),
                             "original_sources": len(set(d["index"][before, 0])),
                             "amended_sources": len(set(d["index"][d["usable"], 0])),
                             "realized_components": sorted(set(d["components"][d["usable"]])),
                             "budget_support": {str(b): [{"actual": p["actual"],
                                 "held_components": p["held_components"], "valid": p["valid"],
                                 "calibration_rows": p["calibration_rows"],
                                 "reason": p["reason"]} for p in c.partition_records(plans[subject], d, b)]
                                 for b in (0, 1, 2)}}
    total = sum(r["excluded_rows"] for r in receipts.values())
    c.require(total == 105, "exact_105_row_reconciliation")
    amended_units = json.loads(args.unit_receipt.read_text())
    amended_units["original_unit_receipt_sha256"] = c.digest(args.unit_receipt)
    amended_units["original_evidence_preserved"] = True
    amended_units["timing_masks"] = {p: r["amended_mask_sha256"] for p, r in receipts.items()}
    for p, r in receipts.items():
        amended_units["patients"][p]["cache_sha256"] = r["retained_cache_sha256"]
    c.atomic_json(args.output / "amended-unit-receipt.json", amended_units)
    amendment = {"question": "whole-source exclusion of nine timestamp-discontinuous epochs",
                 "source_keys": [list(k) for k in AFFECTED], "patients": receipts,
                 "cached_rows": sum(r["cached_rows"] for r in receipts.values()),
                 "excluded_rows": total,
                 "amended_usable_rows": sum(r["amended_usable_rows"] for r in receipts.values()),
                 "snapshot_sha256": SNAPSHOT_SHA256,
                 "active_source_before_sha256": c.digest(args.active_source),
                 "runner_sha256": c.digest(__file__),
                 "continuity_sha256": c.digest(Path(__file__).with_name("continuity.py")),
                 "amendment_sha256": c.digest(args.amendment), "limitations": LIMITATION,
                 "cache_contract": "unchanged four-array cache plus hash-bound usable-mask sidecar"}
    c.atomic_json(args.output / "timing-amendment-receipt.json", amendment)
    print("EXCLUSIONS_RECONCILED", total, amendment["cached_rows"],
          amendment["amended_usable_rows"], flush=True)
    # Every outer and inner fit uses the amended usable mask, including geometry.
    c.stable_cache = amended_cache
    c.refit(data, plans, args.output, args.draws)
    c.require(c.digest(args.active_source) == SNAPSHOT_SHA256, "active_source_changed")
    c.require(all(c.digest(args.root / f"{p}-targets.npz") == r["original_cache_sha256"]
                  for p, r in receipts.items()), "original_cache_changed")
    c.atomic_json(args.output / "main-comparison.json", compare_main(args.output, args.main))
    c.atomic_json(args.output / "isolation-final-receipt.json",
                  {"active_source_after_sha256": c.digest(args.active_source),
                   "original_cache_hashes_unchanged": True,
                   "metadata_unchanged": all(c.digest(p) == h for p, h in report["metadata_hashes"].items()),
                   "plan_unchanged": c.digest(args.root / "frozen-acquisition-plan.json") == report["plan_sha256"],
                   "limitations": LIMITATION})
    c.seal(args.output, report, "corrected_refit_complete")
    print(json.dumps(independent_verify(args.output), indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("run", "verify", "compare"))
    ap.add_argument("--root", type=Path, default=Path.home() / "research/external/ds004696")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--active-source", type=Path, default=Path.home() / "research/ds004696_certify.py")
    ap.add_argument("--producer-source", type=Path, default=Path.home() / "research/ds004696_preprocess_certified.py")
    ap.add_argument("--expected-producer", default="457f8ec5535cd0618e5d1fb34cee6a155e7c7ddc71491172adcfa3e3e5778569")
    ap.add_argument("--unit-receipt", type=Path, default=Path.home() / "research/external/ds004696/unit-receipt.json")
    ap.add_argument("--amendment", type=Path)
    ap.add_argument("--main", type=Path, default=Path.home() / "research/ds004696-certified-refit-20261203-final")
    ap.add_argument("--draws", type=int, default=10000)
    args = ap.parse_args()
    if args.stage == "verify":
        print(json.dumps(independent_verify(args.output), indent=2))
    elif args.stage == "compare":
        # Separate supplemental receipt: never mutate a sealed result manifest.
        c.atomic_json(args.output.parent / (args.output.name + "-main-comparison.json"),
                      compare_main(args.output, args.main))
    else:
        try:
            run(args)
        except Exception as exc:
            if args.output.exists():
                c.atomic_json(args.output / "sensitivity-failure.json",
                              {"reason": type(exc).__name__ + ":" + str(exc), "complete": False})
            raise


if __name__ == "__main__":
    main()
