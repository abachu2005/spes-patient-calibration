"""Isolated nested plateau exclusion and prospective baseline-scale control."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent / "ds004696_timing_sensitivity"))
import certifier_snapshot as c
from continuity import exclude_sources
from runner import independent_metrics

NEW = ("baseline_population", "baseline_calibration", "baseline_joint", "baseline_interaction")
ALL = (*c.METHODS, *NEW)


def read(path):
    return json.loads(Path(path).read_text())


def assert_manifest(root):
    manifest = read(root / "manifest.json")
    entries = manifest.get("files", manifest)
    for name, sha in entries.items():
        c.require(c.digest(root / name) == sha, "input_manifest:" + name)


def plateau_mask(d, patient):
    before = d["usable"].copy()
    if patient == "sub-08":
        hit = (d["index"] == [22, 3]).all(1)
        c.require(hit.sum() == 1 and d["usable"][hit].all(), "plateau_key_not_unique_strict")
        d["usable"][hit] = False
    return before


def load_inputs(timing, qc):
    plans = {r["subject"]: r for r in read(timing / "validated-plan.json")}
    data = {}
    for p, record in plans.items():
        d, _ = c.stable_cache(timing / f"{p}-validated.npz", record)
        exclude_sources(d, record)
        before = plateau_mask(d, p)
        with np.load(qc / f"{p}-qc.npz", allow_pickle=False) as q:
            lookup = {tuple(k): i for i, k in enumerate(q["index"])}
            c.require(set(lookup) == set(map(tuple, d["index"][before])), "qc_strict_key_join")
            b = np.full(len(d["index"]), np.nan)
            for i in np.flatnonzero(before):
                j = lookup[tuple(d["index"][i])]
                c.require(np.array_equal(q["window_target"][j], d["y"][i]), "qc_target_identity")
                b[i] = q["baseline_mean_log_energy"][j]
        c.require(np.isfinite(b[d["usable"]]).all(), "baseline_finite")
        d["baseline"] = b
        data[p] = d
    c.require(sum(d["usable"].sum() for d in data.values()) == 3577, "row_reconciliation")
    return data, plans


def raw_plateau(root, extrema, out):
    record = next(r for r in read(root / "frozen-acquisition-plan.json") if r["subject"] == "sub-08")
    endpoints = record["receivers"][3]
    c.require("RC11" in endpoints, "plateau_endpoint_identity")
    receipt = read(root / "producer-receipts/sub-08.json")
    for key, sha in receipt["raw_hashes"].items():
        c.require(c.digest(root / "raw" / key.removeprefix("ds004696/")) == sha, "plateau_raw_custody")
    from pymef.mef_session import MefSession
    from ds004696_raw_qc import targets, strict
    session = MefSession(str(root / "raw" / record["recording_dir"]), password="", read_metadata=True)
    try:
        samples = record["sources"][22]["samples"]
        c.require(all(strict(samples, receipt["headers"][ch]) for ch in endpoints), "plateau_strict")
        counts = np.stack([np.stack([session.read_ts_channels_sample([ch], [[s-1024, s+4096]])[0]
                                    for s in samples]) for ch in endpoints]).astype(np.float64)
    finally:
        session.close()
    z = counts[endpoints.index("RC11"), 3]
    hit = z == 131071
    edges = np.diff(np.r_[False, hit, False].astype(int))
    runs = list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
    c.require((2776, 3712) in runs and z[2775] != 131071 and z[3712] != 131071, "plateau_exact_run")
    detail = next(d for d in read(extrema / "candidate-extrema-details.json")
                  if d["patient"] == "sub-08" and d["source"] == 22 and d["receiver"] == 3)
    sha = hashlib.sha256(counts.tobytes()).hexdigest()
    c.require(sha == detail["raw_counts_sha256"], "plateau_prior_raw_identity")
    a, b = [counts[i] * receipt["headers"][ch]["units_conversion_factor"]
            for i, ch in enumerate(endpoints)]
    _, y = targets(a, b)
    with np.load(root / "sub-08-targets.npz") as q:
        i = np.flatnonzero((q["index"] == [22, 3]).all(1)).item()
        c.require(np.array_equal(y[0], q["y"][i]) and np.array_equal(y[1:], q["halves"][i]),
                  "plateau_original_eight_trial_target")
    c.atomic_npz(out / "plateau-raw-counts.npz", counts=counts, target=y)
    return {"patient": "sub-08", "source": 22, "receiver": 3, "trial": 3,
            "endpoints": endpoints, "channel": "RC11", "value": 131071,
            "run_samples": 936, "epoch_bounds": [2776, 3712],
            "relative_ms": [855.46875, 1312.5], "raw_counts_sha256": sha,
            "targets_and_halves_exact": True, "strict": True, "original_cache_row": i}


def bdata(d):
    return dict(d, y=np.repeat(d["baseline"][:, None], 5, axis=1))


def mapping_features(d, baseline):
    return np.column_stack((d["x"][:, 3:6], baseline))


class BaselineModels:
    """Memoized training-only selections; key is the exact training patient set."""
    def __init__(self, data, plans):
        self.data, self.plans, self.cache, self.audit = data, plans, {}, []

    def get(self, patients):
        key = tuple(sorted(patients))
        if key in self.cache:
            return self.cache[key]
        data = self.data
        bd = {p: bdata(d) for p, d in data.items()}
        ba, bs = c.select_alpha(bd, list(key), self.plans)
        bm = c.fit_population(bd, list(key), ba)
        # Each mapping-validation baseline is fitted without its validation patient.
        inner_baselines = {}
        for held in key:
            rest = [p for p in key if p != held]
            ia, _ = c.select_alpha(bd, rest, self.plans)
            inner_baselines[held] = c.fit_population(bd, rest, ia).predict(data[held]["x"])[:, 0]
        scores = {}
        for alpha in c.ALPHAS:
            values = []
            for held in key:
                rest = [p for p in key if p != held]
                mm = self.fit_map(rest, alpha)
                pred = mm.predict(mapping_features(data[held], inner_baselines[held]))
                values.append(float(c.magnitude_only(data[held], pred, data[held]["usable"]).mean()))
            scores[alpha] = float(np.mean(values))
        ma = min(scores, key=scores.get)
        result = (bm, self.fit_map(key, ma))
        self.cache[key] = result
        self.audit.append({"training": list(key), "baseline_alpha": ba, "baseline_scores": bs,
                           "mapping_alpha": ma, "mapping_scores": scores,
                           "mapping_validation_baselines": "nested training-only geometry",
                           "mapping_features": "receiver_xyz,predicted_baseline_at_validation"})
        return result

    def fit_map(self, patients, alpha):
        ds = [self.data[p] for p in patients]
        return Ridge(alpha=alpha).fit(
            np.concatenate([mapping_features(d, d["baseline"])[d["usable"]] for d in ds]),
            np.concatenate([d["y"][d["usable"]] for d in ds]))


def baseline_prediction(bundle, d, cal, shrink):
    """No measured baseline outside cal is read. Test y is also never accessed."""
    bm, mm = bundle
    prior = bm.predict(d["x"])
    # Construct only acquired labels: poison all unacquired baseline entries.
    labels = np.full_like(prior, np.nan)
    labels[cal] = d["baseline"][cal, None]
    nuisance = c.predict(prior, dict(d, y=labels), cal, "joint", shrink)[:, 0]
    return mm.predict(mapping_features(d, nuisance)), nuisance


def add_baseline(data, plans, out, draws):
    models = BaselineModels(data, plans)
    results = read(out / "patient-results.json")
    audit = []
    for held in sorted(data):
        train = [p for p in sorted(data) if p != held]
        bundle = models.get(train)
        inner = {p: models.get([q for q in train if q != p]) for p in train}
        audit.extend({"outer": held, "inner": p, "fit_patients": [q for q in train if q != p],
                      "selection_patients": [q for q in train if q != p]} for p in train)
        for row in [r for r in results if r["patient"] == held and r["status"] == "valid"]:
            budget = row["budget"]
            tuning = {}
            # First select baseline calibration shrink, then response corrections.
            for method in NEW:
                scores = {}
                for shrink in c.ALPHAS:
                    per_patient = []
                    for p in train:
                        values = []
                        d = data[p]
                        for part in c.partition_records(plans[p], d, budget):
                            if not part["valid"]:
                                continue
                            cal = part["cal"] if method != "baseline_population" else np.zeros(len(d["y"]), bool)
                            bs = shrink if method in NEW[:2] else tuning["baseline_calibration"]["selected"]
                            pred, _ = baseline_prediction(inner[p], d, cal, bs)
                            if method in NEW[2:]:
                                pred = c.predict(pred, d, cal, "joint" if method == NEW[2] else "interaction", shrink)
                            values.append(float(c.magnitude_only(d, pred, part["test"]).mean()))
                        if values:
                            per_patient.append(np.mean(values))
                    scores[shrink] = float(np.mean(per_patient))
                tuning[method] = {"selected": min(scores, key=scores.get), "scores": scores}
            contexts = {m: [] for m in NEW}
            parts = [p for p in c.partition_records(plans[held], data[held], budget) if p["valid"]]
            for pi, part in enumerate(parts):
                d = data[held]
                path = out / f"{held}-b{budget}-p{pi}-predictions.npz"
                with np.load(path) as z:
                    saved = {k: z[k] for k in z.files}
                base, b = baseline_prediction(bundle, d, part["cal"], tuning["baseline_calibration"]["selected"])
                pop, _ = baseline_prediction(bundle, d, np.zeros(len(d["y"]), bool), 1.)
                predictions = {NEW[0]: pop, NEW[1]: base,
                    NEW[2]: c.predict(base, d, part["cal"], "joint", tuning[NEW[2]]["selected"]),
                    NEW[3]: c.predict(base, d, part["cal"], "interaction", tuning[NEW[3]]["selected"])}
                # Inference noninterference test for every actual partition.
                poison = dict(d, baseline=d["baseline"].copy(), y=d["y"].copy())
                poison["baseline"][~part["cal"]] = 1e99
                poison["y"][~part["cal"]] = -1e99
                alt, _ = baseline_prediction(bundle, poison, part["cal"], tuning[NEW[1]]["selected"])
                c.require(np.array_equal(alt, base), "test_baseline_inference_leak")
                for method in NEW[2:]:
                    kind = "joint" if method == NEW[2] else "interaction"
                    c.require(np.array_equal(c.predict(alt, poison, part["cal"], kind,
                              tuning[method]["selected"]), predictions[method]), "test_response_inference_leak")
                saved.update(predictions, predicted_baseline=b)
                c.atomic_npz(path, **saved)
                for m, pred in predictions.items():
                    contexts[m].append(c.score(d, pred, part["test"]))
            row["tuning"].update(tuning)
            row["context_metrics"].update(contexts)
            row["metrics"].update({m: c.patient_aggregate(v) for m, v in contexts.items()})
        print("BASELINE_PATIENT_COMPLETE", held, flush=True)
    c.atomic_json(out / "patient-results.json", results)
    c.atomic_json(out / "baseline-selection-audit.json", models.audit)
    c.atomic_json(out / "baseline-nested-audit.json", audit)
    return results


def comparisons(results, timing_results, draws):
    comparisons = []
    pairs = [("joint", "population"), ("interaction", "joint"), ("interaction_joint_fallback", "joint_simultaneous"),
             ("baseline_calibration", "baseline_population"), ("joint", "baseline_calibration"),
             ("baseline_joint", "baseline_calibration"), ("baseline_interaction", "baseline_joint"),
             ("interaction", "zero"), ("baseline_interaction", "zero")]
    for budget in (0, 1, 2):
        rows = [r for r in results if r["budget"] == budget and r["status"] == "valid"]
        for candidate, baseline in pairs:
            for metric in c.METRICS:
                if baseline == "zero" and metric not in ("contrast", "double_difference"):
                    continue
                diffs = {}
                for r in rows:
                    a = r["metrics"][candidate][metric]
                    b = r["metrics"][candidate]["zero_" + metric] if baseline == "zero" else r["metrics"][baseline][metric]
                    if a is not None and b is not None:
                        diffs[r["patient"]] = np.array(a) - b
                comparisons.append({"budget": budget, "candidate": candidate, "baseline": baseline,
                    "metric": metric, "patient_differences": {p: v.tolist() for p, v in diffs.items()},
                    **c.bootstrap(diffs, draws)})
        old = {(r["patient"], r["budget"]): r for r in timing_results if r["status"] == "valid"}
        for method in c.METHODS:
            for metric in c.METRICS:
                diffs = {r["patient"]: np.array(r["metrics"][method][metric]) -
                    old[(r["patient"], budget)]["metrics"][method][metric] for r in rows
                    if r["metrics"][method][metric] is not None}
                comparisons.append({"budget": budget, "candidate": method, "baseline": "timing_same_method",
                    "metric": metric, "support": "paired patients, one response row removed, not identical test rows",
                    "patient_differences": {p: v.tolist() for p, v in diffs.items()}, **c.bootstrap(diffs, draws)})
    return comparisons


def verify(out, data, plans):
    checked = 0
    for row in read(out / "patient-results.json"):
        if row["status"] != "valid":
            continue
        d = data[row["patient"]]
        parts = [p for p in c.partition_records(plans[row["patient"]], d, row["budget"]) if p["valid"]]
        c.require(len(parts) == row["valid_partitions"], "actual_partition_count")
        aggregate = {m: [] for m in ALL}
        for pi, part in enumerate(parts):
            prefix = f"{row['patient']}-b{row['budget']}-p{pi}"
            support = read(out / (prefix + "-support.json"))
            c.require(support["support"] == c.support(d, part["test"]), "full_support_identity")
            with np.load(out / (prefix + "-predictions.npz")) as z:
                c.require(np.array_equal(z["index"], d["index"]) and np.array_equal(z["truth"], d["y"]),
                          "original_index_targets_preserved")
                c.require(np.array_equal(z["cal"], part["cal"]) and np.array_equal(z["test"], part["test"]),
                          "exact_row_masks")
                for m in ALL:
                    scored, counts = independent_metrics(z["truth"], z[m], z["index"], d["components"], z["test"])
                    recorded = row["context_metrics"][m][pi]
                    c.require(counts == recorded["denominators"], "independent_denominators")
                    for k, v in scored.items():
                        c.require((v is None and recorded[k] is None) or
                                  (v is not None and np.allclose(v, recorded[k], rtol=1e-12, atol=1e-12)),
                                  "independent_metric")
                    aggregate[m].append(scored)
                    checked += 1
        for m, contexts in aggregate.items():
            for k, value in c.patient_aggregate(contexts).items():
                expected = row["metrics"][m][k]
                c.require((value is None and expected is None) or
                          (value is not None and np.allclose(value, expected, rtol=1e-12, atol=1e-12)),
                          "independent_patient_aggregate")
    for name in ("nested-fit-audit.json", "baseline-nested-audit.json"):
        for a in read(out / name):
            c.require(a["outer"] not in a["fit_patients"] and a["inner"] not in a["fit_patients"],
                      "nested_patient_leakage")
    return {"status": "passed", "checked_method_contexts": checked, "patients": 8,
            "usable_rows": 3577, "inference_poison_tests": "passed_every_partition",
            "nested_patient_exclusions": True, "independent_saved_prediction_rescoring": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", type=Path, required=True)
    ap.add_argument("--qc", type=Path, required=True)
    ap.add_argument("--extrema", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--amendment", type=Path, required=True)
    args = ap.parse_args()
    for directory in (args.timing, args.qc, args.extrema):
        assert_manifest(directory)
    c.require(not args.output.exists(), "new_isolated_output")
    c.require(all(not args.output.resolve().is_relative_to(p.resolve())
                  for p in (args.root, args.timing, args.qc, args.extrema)), "isolated_output")
    bound = [args.amendment, Path(__file__), Path(c.__file__),
             args.root / "frozen-acquisition-plan.json"]
    bound += [p for directory in (args.timing, args.qc, args.extrema) for p in directory.iterdir() if p.is_file()]
    bound += list((args.root / "producer-receipts").glob("*.json"))
    bound += list(args.root.glob("*-targets.npz"))
    hashes = {str(p): c.digest(p) for p in bound}
    args.output.mkdir()
    c.atomic_json(args.output / "start-receipt.json", {"hashes": hashes, "methods": ALL,
        "grid": c.ALPHAS, "draws": 10000, "target": "unchanged original log1p energy, no normalization"})
    evidence = raw_plateau(args.root, args.extrema, args.output)
    c.atomic_json(args.output / "plateau-evidence.json", evidence)
    data, plans = load_inputs(args.timing, args.qc)
    c.atomic_json(args.output / "validated-plan.json", list(plans.values()))
    for p, d in data.items():
        c.atomic_npz(args.output / f"{p}-row-mask.npz", index=d["index"], usable=d["usable"])
    c.refit(data, plans, args.output, 10000)
    results = add_baseline(data, plans, args.output, 10000)
    comps = comparisons(results, read(args.timing / "patient-results.json"), 10000)
    c.atomic_json(args.output / "paired-comparisons.json", comps)
    verification = verify(args.output, data, plans)
    # Recompute uncertainty from saved patient vectors independently of comparison construction.
    for comp in comps:
        boot = c.bootstrap({p: np.asarray(v) for p, v in comp["patient_differences"].items()}, 10000)
        c.require(all(boot[k] == comp[k] for k in boot), "bootstrap_receipt_identity")
    c.require(all(c.digest(p) == sha for p, sha in hashes.items()), "bound_input_changed")
    verification["input_hashes_unchanged"] = True
    verification["paired_uncertainty_verified"] = True
    c.atomic_json(args.output / "verification.json", verification)
    c.atomic_json(args.output / "manifest.json", {"status": "complete_verified",
        "files": {p.name: c.digest(p) for p in args.output.iterdir() if p.is_file()}})
    print("SENSITIVITY_COMPLETE", json.dumps(verification), flush=True)


if __name__ == "__main__":
    main()
