"""Independent artifact rescoring for the post-discovery exploratory extension."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thalamocortical_exploratory_completion as e


def verify(root, output):
    data = e.m.load_data(root)
    receipt = json.loads((output / "provenance.json").read_text())
    for path, expected in receipt["certified_hashes_before"].items():
        assert e.m.digest(path) == expected, "certified output changed"
    hashes = json.loads((output / "output_hashes.json").read_text())
    for name, expected in hashes.items():
        assert e.m.digest(output / name) == expected, "extension artifact changed"
    assert e.m.digest(output / "runner_source.py") == receipt["source_sha256"]
    report = json.loads((output / "report.json").read_text())
    costs = json.loads((output / "cost_match_manifest.json").read_text())
    lookup = {}
    for design in ("original", "matched_cost"):
        for task in ("single", "joint"):
            path = "split_manifest.json" if task == "single" else "pair_manifest.json"
            certified = Path(next(p for p in receipt["certified_hashes_before"] if p.endswith("/" + path)))
            contexts = json.loads(certified.read_text()) if design == "original" else costs[task]
            for v in contexts:
                lookup[design, task, v["patient"], tuple(v["held"]), v["budget"]] = v
    scored, zero = 0, []
    forced = []
    tuning = json.loads((output / "tuning_audit.json").read_text())
    forced_settings = {}
    for trace in tuning:
        candidates = [v for v in trace["candidates"]
                      if v["mode"] == "joint_source" and v["setting"][1] is not None]
        selected = min(candidates, key=lambda v: (v["inner_mse"], e.stable((v["mode"], v["setting"]))))
        forced_settings[trace["outer"], trace["design"], trace["budget"], trace["base"]] = selected["setting"]
    metrics = json.loads((output / "context_metrics.json").read_text())
    records = {}
    for row in metrics:
        key = (row["design"], row["task"], row["patient"], tuple(row["held"]), row["budget"])
        records.setdefault(key, {})[row["model"]] = row
    assert len(metrics) == len(records) * 13
    for key, models in records.items():
        design, task, patient, held, budget = key
        v = lookup[key]
        e.validate_context(data, v)
        path = output / patient / f"{design}_{task}_{budget}_{'_'.join(map(str, held))}.npz"
        with np.load(path) as z:
            assert z["test_indices"].tolist() == v["test_indices"]
            assert z["cal_indices"].tolist() == v["cal_indices"]
            if task == "joint":
                a, b = np.array(v["matched_rows"]).T
                truth = data["target"][a] - data["target"][b]
                zero.append(dict(patient=patient, held=list(held), budget=budget,
                                 design=design, task=task, mse=np.mean(truth ** 2, 0).tolist()))
            else:
                truth = data["target"][v["test_indices"]]
            np.testing.assert_array_equal(z["truth"], truth)
            for name, row in models.items():
                np.testing.assert_allclose(np.mean((truth - z[name]) ** 2, 0), row["mse"], rtol=1e-12)
                scored += 1
            if task == "joint":
                for base in ("ridge", "extratrees"):
                    np.testing.assert_allclose(z[base + "+joint"], z[base + "+population"], atol=1e-10)
        # Reconstruct predictions using the recorded settings and same priors.
        complete = json.loads((output / patient / "complete.json").read_text())
        selections = [s for s in complete["selections"] if s["design"] == design and s["budget"] == budget]
        with np.load(output / patient / path.name) as z, np.load(
                Path(next(p for p in receipt["certified_hashes_before"] if p.endswith(
                    "/" + patient + "/population_priors.npz")))) as priors:
            features = e.m.make_features(data["raw"])
            for selection in selections:
                base = selection["base"]
                for mode, config in selection["selected"].items():
                    predicted = e.predict(data, priors[base], v, features, mode, config["setting"])
                    if task == "joint":
                        positions = {i: j for j, i in enumerate(v["test_indices"])}
                        predicted = predicted[[positions[i] for i in a]] - predicted[[positions[i] for i in b]]
                    np.testing.assert_allclose(z[base + "+" + mode], predicted, atol=1e-12)
                setting = forced_settings[patient, design, budget, base]
                predicted = e.predict(data, priors[base], v, features, "joint_source", setting)
                if task == "joint":
                    predicted = predicted[[positions[i] for i in a]] - predicted[[positions[i] for i in b]]
                forced.append(dict(patient=patient, held=list(held), design=design, task=task, budget=budget,
                                   base=base, mse=np.mean((truth-predicted)**2, 0).tolist(), setting=setting))
    compact = []
    for curve in report["curves"]:
        design, task, budget = curve["design"], curve["task"], curve["budget"]
        contexts = curve["cost_contexts"]
        distributions = {}
        for field in ("sources", "mean_waveform_rows", "receivers", "covered_test_receivers",
                      "test_receiver_coverage", "retained_metadata_rows"):
            values = np.array([v["cost"][field] for v in contexts])
            distributions[field] = dict(min=float(values.min()), median=float(np.median(values)),
                                        max=float(values.max()), sum=float(values.sum()))
        item = dict(design=design, task=task, budget=budget, denominators=curve["denominators"],
                    cost_distribution=distributions, comparisons=curve["comparisons"],
                    models={name: v["mean"] for name, v in curve["models"].items()})
        item["forced_interaction"] = {}
        for base in ("ridge", "extratrees"):
            ff = [v for v in forced if v["design"] == design and v["task"] == task
                  and v["budget"] == budget and v["base"] == base]
            fm = e.m.macro(ff, "mse")
            item["forced_interaction"][base] = dict(metrics=fm, source_minus_same_base_joint=e.m.paired_bootstrap(
                curve["models"][base+"+joint"]["patient_values"], fm["patient_values"]))
        if task == "joint":
            zz = [v for v in zero if v["design"] == design and v["budget"] == budget]
            macro = e.m.macro(zz, "mse")
            item["zero_contrast"] = macro
            item["source_policy_minus_zero"] = e.m.paired_bootstrap(
                macro["patient_values"], curve["models"]["source_policy"]["patient_values"])
        compact.append(item)
    # Every matched-cost pair has equal directed-row/source/receiver acquisition.
    for task in ("single", "joint"):
        grouped = {}
        for v in costs[task]:
            grouped.setdefault(e.m.key(v), {})[v["budget"]] = e.costs(data, v)
        for pair in grouped.values():
            for field in ("sources", "mean_waveform_rows", "receiver_ids", "covered_test_receivers"):
                assert pair[1][field] == pair[2][field]
    result = dict(status="independently_rescored_post_discovery_exploratory",
                  artifacts_hashed=len(hashes), context_predictions_rescored=scored,
                  reconstructed_predictions=True, certified_unchanged=True,
                  curves=compact, matched_cost_dose=report["matched_cost_dose"],
                  excluded_reasons={task: dict(Counter(v["reason"] for v in report["exclusions"][task]))
                                    for task in ("single", "joint")})
    e.m.put(output / "verification_summary.json", result)
    e.m.put(output / "forced_interaction_metrics.json", forced)
    print(json.dumps(dict(status=result["status"], predictions=scored,
                          sha256=e.m.digest(output / "verification_summary.json"))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.home() / "research/artifacts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.root, args.output)
