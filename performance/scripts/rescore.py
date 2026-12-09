#!/usr/bin/env python3
"""Read-only saved-prediction rescoring. Writes only the requested output directory.

Requires Python >=3.10 and numpy. No model fitting or scientific-module imports.
"""
import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
import platform
import re

import numpy as np

DISCOVERY_WINDOWS = [(220, 300), (300, 450), (450, 700), (700, 1200), (1200, 2201)]
MAYO_WINDOWS = [(.02, .10), (.10, .25), (.25, .50), (.50, 1.), (1., 2.)]
METRICS = ("magnitude", "row_sensitivity", "contrast", "double_difference",
           "zero_contrast", "zero_double_difference")


def mean(values):
    return np.mean(values, axis=0) if len(values) else None


def percentage(candidate, control):
    """Strict positive finite denominator; undefined percentages are JSON null."""
    if not np.isfinite(control) or control <= 0:
        return None
    return float(100 * (control - candidate) / control)


def mayo_score(truth, pred, index, components, test, pairs):
    """Independent implementation; DD uses the pairwise-variance identity."""
    error = np.asarray(pred) - truth
    component_means, component_rows = [], []
    for component in sorted(set(components[test])):
        rows = np.flatnonzero(test & (components == component))
        component_means.append(mean([
            mean(error[rows[index[rows, 0] == source]] ** 2)
            for source in sorted(set(index[rows, 0]))]))
        component_rows.append(mean(error[rows] ** 2))
    result = {"magnitude": mean(component_means), "row_sensitivity": mean(component_rows)}
    for prefix, values in [("", error), ("zero_", truth)]:
        contrasts, doubles = [], []
        for pair in pairs:
            differences = np.array([
                mean(values[receiver["a"]]) - mean(values[receiver["b"]])
                for receiver in pair["receivers"]])
            if len(differences):
                contrasts.append(mean(differences ** 2))
            if len(differences) > 1:
                n = len(differences)
                doubles.append(2 * n / (n - 1) * mean((differences - mean(differences)) ** 2))
        result[prefix + "contrast"] = mean(contrasts)
        result[prefix + "double_difference"] = mean(doubles)
    return result


def assert_close(a, b):
    if a is None or b is None:
        assert a is None and b is None, (a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


class Run:
    def __init__(self, root, output):
        self.root, self.output = root, output
        self.provenance = {}
        self.contexts = []
        self.checks = defaultdict(int)
        self.max_error = 0.
        self.supports = {}
        self.secondary = []

    def bind(self, path, role):
        path = Path(path)
        if str(path) not in self.provenance:
            h = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            self.provenance[str(path)] = {
                "path": str(path), "sha256": h.hexdigest(), "bytes": path.stat().st_size,
                "role": role}
        return path

    def read(self, path, role="schema_or_reference"):
        return json.loads(self.bind(path, role).read_text())

    def arrays(self, path, role="saved_predictions"):
        with np.load(self.bind(path, role), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def check(self, value, reference):
        assert_close(value, reference)
        self.checks["numerical_reference_vectors"] += 1
        if value is not None:
            self.max_error = max(self.max_error,
                                 float(np.max(np.abs(np.asarray(value) - reference))))

    def add(self, dataset, design, task, budget, patient, context, model, metric, vector,
            denominators, artifact):
        if vector is None:
            self.checks["undefined_metric_vectors"] += 1
            return
        vector = np.asarray(vector)
        assert vector.shape == (5,) and np.isfinite(vector).all() and (vector >= -1e-14).all()
        self.contexts.append(dict(
            dataset=dataset, design=design, task=task, budget=int(budget),
            patient=patient, context=context, model=model, metric=metric,
            mse=vector.tolist(), denominators=denominators, artifact=str(artifact),
            evidence="independently_rescored_saved_predictions"))

    def discovery_inputs(self):
        artifacts = self.root / "artifacts"
        certified = artifacts / "thalamocortical_exact_budget_v2"
        targets = self.arrays(certified / "targets_features.npz", "saved_discovery_targets")["target"]
        waveform = np.load(self.bind(artifacts / "waveform-pilot-v1/targets.npy",
                                    "independent_target_reconstruction"), mmap_mode="r")
        for start in range(0, len(targets), 512):
            y = np.log1p(np.column_stack([
                np.mean(waveform[start:start+512, a:b].astype(float) ** 2, axis=1)
                for a, b in DISCOVERY_WINDOWS]))
            self.check(y, targets[start:start+512])
        self.checks["discovery_target_rows_reconstructed"] = len(targets)
        self.entries = self.read(artifacts / "waveform-pilot-v1/entries.json")
        self.singles = self.read(certified / "split_manifest.json")
        self.pairs = self.read(certified / "pair_manifest.json")
        self.targets = targets
        return artifacts, certified

    def discovery(self, artifacts, certified):
        for stem, dataset in [
            ("thalamocortical_exploratory_joint_cost_20261203_v1", "discovery_exploratory"),
            ("thalamocortical_exact_kernel_capacity_20261203_v1", "discovery_exact_kernel")]:
            directory = artifacts / stem
            references = self.read(directory / "context_metrics.json", "existing_context_reference")
            lookup = {(r.get("design", "original"), r["task"], r["budget"],
                       r["patient"], tuple(r["held"]), r["model"]): r["mse"] for r in references}
            cost = self.read(directory / "cost_match_manifest.json") if dataset == "discovery_exploratory" else None
            for patient_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
                complete = self.read(patient_dir / "complete.json")
                selections = complete.get("selections", [])
                for path in sorted(patient_dir.glob("*.npz")):
                    if dataset == "discovery_exploratory":
                        m = re.fullmatch(r"(original|matched_cost)_(single|joint)_(\d+)_(.*)\.npz", path.name)
                        design, task, budget, held = m.groups()
                    else:
                        m = re.fullmatch(r"(single|joint)_(\d+)_(.*)\.npz", path.name)
                        task, budget, held = m.groups()
                        design = "original"
                    budget, held = int(budget), tuple(map(int, held.split("_")))
                    z = self.arrays(path)
                    source_manifest = (cost["single" if task == "single" else "joint"]
                                       if design == "matched_cost" else
                                       self.singles if task == "single" else self.pairs)
                    v = next(v for v in source_manifest if v["patient"] == patient_dir.name
                             and v["budget"] == budget and tuple(v["held"]) == held)
                    np.testing.assert_array_equal(z["test_indices"], v["test_indices"])
                    np.testing.assert_array_equal(z["cal_indices"], v["cal_indices"])
                    assert not set(v["test_indices"]) & set(v["cal_indices"])
                    truth = (self.targets[v["test_indices"]] if task == "single" else
                             self.targets[np.array(v["matched_rows"])[:, 0]] -
                             self.targets[np.array(v["matched_rows"])[:, 1]])
                    np.testing.assert_array_equal(z["truth"], truth)
                    self.checks["discovery_prediction_target_and_mask_checks"] += 1
                    d = dict(actual_budget=v.get("actual_budget", budget),
                             test_rows=len(v["test_indices"]), scored_rows=len(truth),
                             calibration_rows=len(v["cal_indices"]),
                             calibration_sources=len({self.entries[i]["source"] for i in v["cal_indices"]}),
                             calibration_receivers=len({self.entries[i]["receiver"] for i in v["cal_indices"]}),
                             calibration_trials=None, physical_pulse_counts=None)
                    context = "_".join(map(str, held))
                    support_key = (dataset, design, task, budget, patient_dir.name, context)
                    self.supports[support_key] = {"test": list(map(int, v["test_indices"])),
                                                 "cal": list(map(int, v["cal_indices"])), **d}
                    predictions = {k: value for k, value in z.items()
                                   if k not in ["truth", "test_indices", "cal_indices"]}
                    if task == "joint" and "zero" not in predictions:
                        predictions["zero"] = np.zeros_like(truth)
                    # Explicit same-base policy population comparator, not independently selected base.
                    if dataset == "discovery_exploratory":
                        choices = [s for s in selections if s["design"] == design and s["budget"] == budget]
                        if choices:
                            selected_base = min(choices, key=lambda s: (
                                s["selected"]["joint"]["inner_mse"], s["base"]))["base"]
                            source_base = min(choices, key=lambda s: (
                                s["selected"]["joint_source"]["inner_mse"], s["base"]))["base"]
                            predictions["selected_joint_same_base_population"] = predictions[selected_base + "+population"]
                            predictions["source_policy_same_base_population"] = predictions[source_base + "+population"]
                    for model, pred in predictions.items():
                        assert pred.shape == truth.shape and np.isfinite(pred).all()
                        vector = mean((truth - pred) ** 2)
                        key = design, task, budget, patient_dir.name, held, model
                        if key in lookup:
                            self.check(vector, lookup[key])
                        self.add(dataset, design, task, budget, patient_dir.name, context, model,
                                 "magnitude" if task == "single" else "contrast", vector, d, path)
                    if task == "joint":
                        for base in ["ridge", "extratrees"]:
                            if base + "+joint" in predictions:
                                assert_close(predictions[base + "+joint"], predictions[base + "+population"])
                                self.checks["additive_contrast_cancellation"] += 1

    def discovery_certified(self, certified):
        for patient_dir in sorted(p for p in certified.iterdir() if p.is_dir()):
            complete = self.read(patient_dir / "complete.json")
            for task, field, manifest in [
                ("single", "single_metrics", self.singles), ("joint", "pair_metrics", self.pairs)]:
                refs = {(r["budget"], tuple(r["held"]), r["model"]): r["mse"] for r in complete[field]}
                grouped = defaultdict(list)
                for budget, held, model in refs:
                    if held not in grouped[budget]:
                        grouped[budget].append(held)
                for budget, contexts in sorted(grouped.items()):
                    folds = [v for v in manifest if v["patient"] == patient_dir.name
                             and v["budget"] == budget and tuple(v["held"]) in contexts]
                    if task == "single":
                        path = patient_dir / f"single_{budget}.npz"
                        saved = self.arrays(path)
                        np.testing.assert_array_equal(saved["indices"],
                                                      np.concatenate([v["test_indices"] for v in folds]))
                    position = 0
                    for v in folds:
                        held = tuple(v["held"])
                        ix = v["test_indices"]
                        if task == "single":
                            z = {k: a[position:position + len(ix)] for k, a in saved.items() if k != "indices"}
                            truth = self.targets[ix]
                            position += len(ix)
                        else:
                            path = patient_dir / f"pair_{budget}_{held[0]}_{held[1]}.npz"
                            saved = self.arrays(path)
                            np.testing.assert_array_equal(saved["matched_rows"], v["matched_rows"])
                            a, b = np.array(v["matched_rows"]).T
                            truth = self.targets[a] - self.targets[b]
                            np.testing.assert_array_equal(saved["truth"], truth)
                            z = {k: a for k, a in saved.items() if k not in ["truth", "matched_rows", "test_indices", "cal_indices"]}
                            z["zero"] = np.zeros_like(truth)
                        d = dict(actual_budget=v.get("actual_budget", budget), test_rows=len(ix),
                                 scored_rows=len(truth), calibration_rows=len(v["cal_indices"]),
                                 calibration_trials=None)
                        context = "_".join(map(str, held))
                        self.supports["discovery_certified", "original", task, budget,
                                      patient_dir.name, context] = {
                            **d, "test": list(map(int, ix)),
                            "cal": list(map(int, v["cal_indices"]))}
                        for model, pred in z.items():
                            assert pred.shape == truth.shape
                            vec = mean((pred - truth) ** 2)
                            if model != "zero":
                                self.check(vec, refs[budget, held, model])
                            self.add("discovery_certified", "original", task, budget, patient_dir.name,
                                     context, model, "magnitude" if task == "single" else "contrast",
                                     vec, d, path)
                            # Actual saved-prediction anatomy ablations, same existing exclusion masks.
                            for label in ["antTH", "midTH", "pstTH"]:
                                mask = (np.array([self.entries[i]["anatomy"][0] != label for i in ix])
                                        if task == "single" else
                                        np.array([self.entries[i]["anatomy"][0] != label and
                                                  self.entries[j]["anatomy"][0] != label
                                                  for i, j in v["matched_rows"]]))
                                if mask.any():
                                    self.add("discovery_certified", f"leave_out_{label}", task, budget,
                                             patient_dir.name, context, model,
                                             "magnitude" if task == "single" else "contrast",
                                             mean((pred[mask] - truth[mask]) ** 2),
                                             dict(d, scored_rows=int(mask.sum())), path)
                        self.checks["certified_discovery_prediction_contexts"] += 1

    def mayo(self):
        frozen = self.read(self.root / "external/ds004696/frozen-acquisition-plan.json")
        for stem, dataset in [
            ("ds004696-certified-refit-20261203-final", "mayo_primary"),
            ("ds004696-timing-sensitivity-20261203-run01", "mayo_strict_timing"),
            ("ds004696-plateau-baseline-20261203-run01", "mayo_plateau_baseline")]:
            directory = self.root / stem
            plan_path = directory / "validated-plan.json"
            plans = {v["subject"]: v for v in (self.read(plan_path) if plan_path.exists() else frozen)}
            results = self.read(directory / "patient-results.json", "existing_patient_context_reference")
            aggregates = defaultdict(list)
            for row in results:
                if row["status"] != "valid":
                    continue
                patient, budget = row["patient"], row["budget"]
                cache_dir = directory if dataset != "mayo_plateau_baseline" else self.root / "ds004696-timing-sensitivity-20261203-run01"
                cache = self.arrays(cache_dir / f"{patient}-validated.npz", "independent_target_and_index_reference")
                for partition in range(row["valid_partitions"]):
                    prefix = f"{patient}-b{budget}-p{partition}"
                    path = directory / (prefix + "-predictions.npz")
                    z = self.arrays(path)
                    support = self.read(directory / (prefix + "-support.json"), "common_receiver_support")
                    np.testing.assert_array_equal(z["index"], cache["index"])
                    np.testing.assert_array_equal(z["truth"], cache["y"])
                    assert not np.any(z["cal"] & z["test"])
                    assert support["actual"] == budget and support["valid"]
                    assert int(z["cal"].sum()) == support["calibration_rows"]
                    components = np.array([plans[patient]["sources"][i]["component"] for i in z["index"][:, 0]])
                    assert not set(components[z["cal"]]) & set(components[z["test"]])
                    pairs = support["support"]
                    for pair in pairs:
                        for receiver in pair["receivers"]:
                            for side in ["a", "b"]:
                                ix = receiver[side]
                                assert np.all(z["test"][ix])
                                assert np.all(z["index"][ix, 1] == receiver["receiver"])
                                assert np.all(components[ix] == pair[side])
                    d = dict(actual_budget=budget, test_rows=int(z["test"].sum()),
                             test_sources=len(set(z["index"][z["test"], 0])),
                             test_components=len(set(components[z["test"]])),
                             scored_rows=int(z["test"].sum()), calibration_rows=int(z["cal"].sum()),
                             calibration_sources=support["calibration_sources"],
                             calibration_trials=support["calibration_trials"],
                             calibration_receivers=support["calibration_receivers"],
                             common_receiver_observations=sum(len(p["receivers"]) for p in pairs),
                             valid_contrast_pairs=sum(bool(p["receivers"]) for p in pairs),
                             valid_dd_component_pairs=sum(len(p["receivers"]) > 1 for p in pairs),
                             dd_receiver_pairs=sum(len(p["receivers"]) * (len(p["receivers"]) - 1) // 2 for p in pairs))
                    self.supports[dataset, "original", "all", budget, patient, str(partition)] = {
                        **d, "test": np.flatnonzero(z["test"]).tolist(),
                        "cal": np.flatnonzero(z["cal"]).tolist()}
                    for method in row["context_metrics"]:
                        pred = z[method]
                        assert pred.shape == z["truth"].shape and np.isfinite(pred).all()
                        metrics = mayo_score(z["truth"], pred, z["index"], components, z["test"], pairs)
                        for metric, vector in metrics.items():
                            self.check(vector, row["context_metrics"][method][partition][metric])
                            if vector is not None:
                                aggregates[patient, budget, method, metric].append(vector)
                            self.add(dataset, "original", "all", budget, patient, str(partition),
                                     method, metric, vector, d, path)
                    self.checks["mayo_prediction_target_and_support_checks"] += 1
                for method in row["metrics"]:
                    for metric in METRICS:
                        self.check(mean(aggregates[patient, budget, method, metric]),
                                   row["metrics"][method][metric])

    def summarize(self):
        grouped = defaultdict(lambda: defaultdict(list))
        for row in self.contexts:
            key = tuple(row[k] for k in ["dataset", "design", "task", "budget", "metric", "model"])
            grouped[key][row["patient"]].append(row)
        patient_rows, macro_rows, comparison_rows = [], [], []
        patient_vectors = {}
        for key, patients in sorted(grouped.items()):
            dataset, design, task, budget, metric, model = key
            vectors = {}
            for patient, contexts in sorted(patients.items()):
                vec = mean([c["mse"] for c in contexts])
                vectors[patient] = vec
                for window in range(6):
                    value = float(vec[window]) if window < 5 else float(vec.mean())
                    patient_rows.append(dict(
                        dataset=dataset, design=design, task=task, budget=budget,
                        metric=metric, model=model, patient=patient, window=window if window < 5 else "equal_window",
                        mse=value, rmse=float(np.sqrt(value)), contexts=len(contexts)))
            patient_vectors[key] = vectors
            matrix = np.array(list(vectors.values()))
            for window in range(6):
                values = matrix[:, window] if window < 5 else matrix.mean(1)
                macro = float(values.mean())
                macro_rows.append(dict(
                    dataset=dataset, design=design, task=task, budget=budget, metric=metric, model=model,
                    window=window if window < 5 else "equal_window", patients=len(values),
                    patient_ids="|".join(vectors), contexts=sum(len(v) for v in patients.values()),
                    macro_mse=macro, macro_rmse=float(np.sqrt(macro)),
                    mean_patient_rmse=float(np.sqrt(values).mean()),
                    patient_mse_min=float(values.min()), patient_mse_median=float(np.median(values)),
                    patient_mse_max=float(values.max()),
                    patient_mse_sd=float(values.std(ddof=1)) if len(values) > 1 else None))
        # Match contexts before patient averaging, including comparisons to policy's own population base.
        by_group = defaultdict(dict)
        for key, patients in grouped.items():
            by_group[key[:5]][key[5]] = patients
        for group, models in sorted(by_group.items()):
            dataset, design, task, budget, metric = group
            for candidate, patients in sorted(models.items()):
                controls = []
                if dataset.startswith("mayo"):
                    controls = ["population", "patient", "joint", "baseline_population",
                                "baseline_calibration", "baseline_joint"]
                elif dataset == "discovery_certified":
                    base = candidate.split("+")[0]
                    controls = [base, base + "+patient", base + "+receiver", "zero"]
                elif dataset == "discovery_exact_kernel":
                    controls = ["population", "joint", "zero"]
                else:
                    base = candidate.split("+")[0]
                    if base in ["ridge", "extratrees"]:
                        controls = [base + "+population", base + "+joint"]
                    elif candidate == "selected_joint":
                        controls = ["selected_joint_same_base_population"]
                    elif candidate.startswith("source_policy"):
                        controls = ["source_policy_same_base_population", "source_policy_same_base_joint"]
                    controls += ["zero"]
                for control in sorted(set(controls) & set(models) - {candidate}):
                    a, b, patient_ids, ncontext = [], [], [], 0
                    for patient in sorted(set(patients) & set(models[control])):
                        ca = {r["context"]: r for r in patients[patient]}
                        cb = {r["context"]: r for r in models[control][patient]}
                        common = sorted(set(ca) & set(cb))
                        if not common:
                            continue
                        for context in common:
                            assert ca[context]["denominators"] == cb[context]["denominators"]
                            assert ca[context]["artifact"] == cb[context]["artifact"]
                        a.append(mean([ca[c]["mse"] for c in common]))
                        b.append(mean([cb[c]["mse"] for c in common]))
                        patient_ids.append(patient)
                        ncontext += len(common)
                    if not a:
                        continue
                    a, b = np.array(a), np.array(b)
                    for window in range(6):
                        av = a[:, window] if window < 5 else a.mean(1)
                        bv = b[:, window] if window < 5 else b.mean(1)
                        perc = [percentage(x, y) for x, y in zip(av, bv)]
                        valid = [x for x in perc if x is not None]
                        delta = av - bv
                        rng = np.random.default_rng(20261204)
                        boot = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1)
                        ci = np.quantile(boot, [.025, .975])
                        comparison_rows.append(dict(
                            dataset=dataset, design=design, task=task, budget=budget, metric=metric,
                            candidate=candidate, control=control,
                            window=window if window < 5 else "equal_window",
                            patients=len(av), patient_ids="|".join(patient_ids), matched_contexts=ncontext,
                            candidate_macro_mse=float(av.mean()), control_macro_mse=float(bv.mean()),
                            candidate_macro_rmse=float(np.sqrt(av.mean())),
                            control_macro_rmse=float(np.sqrt(bv.mean())),
                            delta_macro_mse=float(delta.mean()),
                            delta_ci_low=float(ci[0]), delta_ci_high=float(ci[1]),
                            percent_macro_mse_reduction=percentage(av.mean(), bv.mean()),
                            mean_patient_percent_reduction=float(np.mean(valid)) if valid else None,
                            median_patient_percent_reduction=float(np.median(valid)) if valid else None,
                            min_patient_percent_reduction=float(min(valid)) if valid else None,
                            max_patient_percent_reduction=float(max(valid)) if valid else None,
                            undefined_patient_percentages=len(perc)-len(valid),
                            improved_patients=int(np.sum(delta < -1e-12)),
                            worsened_patients=int(np.sum(delta > 1e-12)),
                            tied_patients=int(np.sum(np.abs(delta) <= 1e-12))))
        return patient_rows, macro_rows, comparison_rows

    def matched_budget_support(self):
        """Additional curves on identical patient/context support across available budgets."""
        by_group = defaultdict(lambda: defaultdict(set))
        for row in self.contexts:
            if row["design"] != "original" or row["dataset"].startswith("mayo"):
                continue
            key = row["dataset"], row["task"], row["model"], row["metric"]
            by_group[key][row["budget"]].add((row["patient"], row["context"]))
        common = {key: set.intersection(*budgets.values())
                  for key, budgets in by_group.items() if len(budgets) > 1}
        extra = []
        for row in self.contexts:
            key = row["dataset"], row["task"], row["model"], row["metric"]
            if row["design"] == "original" and (row["patient"], row["context"]) in common.get(key, set()):
                extra.append(dict(row, design="matched_budgets"))
        self.contexts.extend(extra)

    def supplementary(self):
        """Aggregate-only historical sensitivities remain explicitly distinct from rescoring."""
        artifact = self.root / "artifacts/thalamocortical_publication_statistics_v1/publication_statistics.json"
        statistics = self.read(artifact, "historical_statistics_and_fixed_adapter_sensitivity")
        forced_path = self.root / "artifacts/thalamocortical_exploratory_joint_cost_20261203_v1/forced_interaction_metrics.json"
        forced = self.read(forced_path, "historical_forced_interaction_no_saved_prediction_arrays")
        rows = []
        for block in statistics.get("fixed_setting", {}).get("statistics", []):
            for model, patients in block["model_patient_mse"].items():
                for patient, vector in patients.items():
                    for window in range(6):
                        value = vector[window] if window < 5 else float(np.mean(vector))
                        rows.append(dict(
                            sensitivity="fixed_alpha10_length40", task=block["task"],
                            cohort=block["cohort"], budget=block["budget"], model=model,
                            patient=patient, window=window if window < 5 else "equal_window",
                            mse=value, rmse=float(np.sqrt(value)), artifact=str(artifact),
                            verification="historical_aggregate_only_no_saved_prediction_array",
                            refit_in_this_package=False))
        for record in forced:
            for window in range(6):
                value = record["mse"][window] if window < 5 else float(np.mean(record["mse"]))
                rows.append(dict(
                    sensitivity="forced_interaction", task=record["task"],
                    cohort=record["design"], budget=record["budget"], model=record["base"],
                    patient=record["patient"], context="_".join(map(str, record["held"])),
                    window=window if window < 5 else "equal_window",
                    mse=value, rmse=float(np.sqrt(value)), artifact=str(forced_path),
                    verification="historical_aggregate_only_no_saved_prediction_array",
                    refit_in_this_package=False))
        self.secondary = rows

    def write(self):
        self.output.mkdir(parents=True, exist_ok=True)
        patient, macro, comparisons = self.summarize()
        for item in self.provenance.values():
            h = hashlib.sha256()
            with Path(item["path"]).open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            assert h.hexdigest() == item["sha256"], "Input changed during rescoring: " + item["path"]
        self.checks["input_hashes_unchanged_after_rescoring"] = len(self.provenance)
        denominators = []
        den_group = defaultdict(list)
        for key, support in sorted(self.supports.items()):
            dataset, design, task, budget, pat, context = key
            row = dict(dataset=dataset, design=design, task=task, budget=budget,
                       patient=pat, context=context, **support)
            denominators.append(row)
            den_group[dataset, design, task, budget].append(row)
        den_summary = []
        for key, rows in sorted(den_group.items()):
            dataset, design, task, budget = key
            den_summary.append(dict(
                dataset=dataset, design=design, task=task, budget=budget,
                patients=len({r["patient"] for r in rows}), contexts=len(rows),
                test_row_uses=sum(r["test_rows"] for r in rows),
                unique_test_rows=len({(r["patient"], i) for r in rows for i in r["test"]}),
                calibration_row_uses=sum(r["calibration_rows"] for r in rows),
                unique_calibration_rows=len({(r["patient"], i) for r in rows for i in r["cal"]}),
                actual_budget_min=min(r["actual_budget"] for r in rows),
                actual_budget_max=max(r["actual_budget"] for r in rows),
                calibration_rows_min=min(r["calibration_rows"] for r in rows),
                calibration_rows_max=max(r["calibration_rows"] for r in rows),
                calibration_trials_min=min((r["calibration_trials"] for r in rows
                                            if r.get("calibration_trials") is not None), default=None),
                calibration_trials_max=max((r["calibration_trials"] for r in rows
                                            if r.get("calibration_trials") is not None), default=None)))
        def dump(name, value):
            (self.output / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        def table(name, rows):
            fields = list(dict.fromkeys(k for r in rows for k in r))
            if name == "context_metrics.csv":
                fields = sorted(fields)
            with (self.output / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fields)
                w.writeheader()
                for row in rows:
                    w.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                                for k, v in row.items()})
        dump("context_metrics.json", self.contexts)
        table("context_metrics.csv", self.contexts)
        dump("metrics.json", dict(schema_version=1, macro_metrics=macro, comparisons=comparisons))
        table("metrics.csv", macro)
        table("comparisons.csv", comparisons)
        table("patient_metrics.csv", patient)
        dump("denominators.json", dict(contexts=denominators, summary=den_summary))
        table("denominators.csv", den_summary)
        dump("supplementary_historical_sensitivities.json", self.secondary)
        table("supplementary_historical_sensitivities.csv", self.secondary)
        dump("provenance_index.json", sorted(self.provenance.values(), key=lambda x: x["path"]))
        verification = dict(
            status="passed", counts=dict(self.checks), maximum_absolute_reference_error=self.max_error,
            prediction_refits=0, python=platform.python_version(), numpy=np.__version__,
            deterministic_seed=20261204, bootstrap_draws=10000,
            interpretation="Descriptive patient bootstrap; overlapping LOPO fits, exploratory analysis, not equivalence.",
            contexts=len({tuple(r[k] for k in ["dataset", "design", "task", "budget", "patient", "context"])
                          for r in self.contexts}),
            numerical_vectors=len(self.contexts),
            discovery_windows_half_open_sample_indices=DISCOVERY_WINDOWS,
            mayo_windows_retained_native_sample_coordinate_seconds=MAYO_WINDOWS)
        dump("verification.json", verification)
        schemas = {name: list(rows[0]) for name, rows in [
            ("metrics.csv", macro), ("comparisons.csv", comparisons),
            ("patient_metrics.csv", patient), ("context_metrics.csv", self.contexts),
            ("denominators.csv", den_summary)]}
        schemas["context_metrics.csv"] = sorted(schemas["context_metrics.csv"])
        dump("schema.json", schemas)
        dump("output_hashes.json", {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(self.output.iterdir())
            if p.is_file() and p.name != "output_hashes.json"})
        print(json.dumps(verification, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.home() / "research")
    parser.add_argument("--output", type=Path, default=Path.home() / "research/model-centered-package-20261204/performance/results")
    args = parser.parse_args()
    run = Run(args.root, args.output)
    for name in ["thalamocortical-research-readiness-addendum-20261203-2135UTC.md",
                 "thalamocortical-literature-supplement-addendum-20261203-2140UTC.md"]:
        run.bind(args.root / name, "authoritative_disposition")
    artifacts, certified = run.discovery_inputs()
    run.discovery(artifacts, certified)
    run.discovery_certified(certified)
    run.mayo()
    run.matched_budget_support()
    run.supplementary()
    run.write()


if __name__ == "__main__":
    main()
