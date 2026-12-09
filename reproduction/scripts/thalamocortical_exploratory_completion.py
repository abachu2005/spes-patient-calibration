"""Post-discovery exploratory joint-shrinkage and acquisition-cost controls.

Never writes certified v2 or independent R4 outputs. Run numerical commands on
the authorized GCP VM. Targets and population primitives remain unchanged.
"""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thalamocortical_matched_budget_audit as m

VERSION = "post-discovery-exploratory-joint-cost-v1"
JOINT = tuple(itertools.product((1., 10., 100.), repeat=2))
SOURCE = tuple(m.b.SETTINGS["source"])


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_context(data, v):
    """A subset may discard allowed rows, but cannot add observations/components."""
    original = m.context(data, v["patient"], v["held"], v["budget"])
    assert original["actual_budget"] == v["budget"] == v["actual_budget"]
    assert v["chosen"] == original["chosen"]
    assert v["test_indices"] == original["test_indices"]
    cal = v["cal_indices"]
    assert len(cal) == len(set(cal))
    assert set(cal) <= set(original["cal_indices"]), "extra calibration observations"
    assert not set(cal) & set(v["test_indices"])
    assert not set().union(*(data["contacts"][i] for i in cal)) & set(original["test_contacts"])
    represented = [j for j in original["chosen"] if set(cal) & set(data["groups"][v["patient"]][j])]
    assert represented == v["chosen"], "subset actual component budget mismatch"
    assert set(data["patients"][cal]) <= {v["patient"]}


def costs(data, v):
    cal, test = np.array(v["cal_indices"], int), np.array(v["test_indices"], int)
    rec = set(data["receivers"][cal])
    testrec = set(data["receivers"][test])
    return dict(components=v["actual_budget"], sources=len(set(data["sources"][cal])),
                mean_waveform_rows=len(cal), receivers=len(rec),
                receiver_ids=sorted(rec), test_receivers=len(testrec),
                covered_test_receivers=len(rec & testrec),
                test_receiver_coverage=len(rec & testrec) / len(testrec),
                retained_metadata_rows=sum(len(data["entries"][i].get("valid_indices", [])) for i in cal),
                pulse_count=None, pulse_count_status="unavailable_from_mean_waveforms")


def size_match(data, one, two):
    """Two source pairs in one versus two components, exact same receiver IDs.

    Enumerate source choices using allowed calibration inventories only. Maximize
    common receiver coverage, break ties by seeded stable hash; never read y or
    held-out response availability/values to select rows. Each selected source
    contributes one existing mean-response row per common receiver.
    """
    validate_context(data, one)
    validate_context(data, two)
    assert one["budget"] == 1 and two["budget"] == 2
    assert m.key(one) == m.key(two)
    assert one["chosen"] == two["chosen"][:1]
    source = data["sources"]
    receiver = data["receivers"]
    def inventory(ix):
        out = defaultdict(dict)
        for i in ix:
            s, r = str(source[i]), str(receiver[i])
            assert r not in out[s], "duplicate directed source-receiver key"
            out[s][r] = i
        return dict(out)
    first = inventory(one["cal_indices"])
    second_ix = set(two["cal_indices"]) - set(one["cal_indices"])
    second = inventory(sorted(second_ix))
    options = []
    for pair in itertools.combinations(sorted(first), 2):
        for a in sorted(first):
            for b in sorted(second):
                common = set(first[pair[0]]) & set(first[pair[1]]) & set(first[a]) & set(second[b])
                if common:
                    signature = (m.key(one), pair, a, b, m.b.SEED)
                    options.append((-len(common), stable(signature), pair, a, b, sorted(common)))
    if not options:
        reason = "budget_one_component_has_fewer_than_two_sources" if len(first) < 2 else "no_four_source_common_receivers"
        return None, dict(patient=one["patient"], held=one["held"], reason=reason,
                          budget_one_sources=len(first), second_component_sources=len(second))
    _, _, pair, a, b, common = min(options)
    out = []
    for v, maps, labels in ((one, (first, first), pair), (two, (first, second), (a, b))):
        row = dict(v)
        row["cal_indices"] = [maps[j][label][r] for j, label in enumerate(labels) for r in common]
        row["cal_contacts"] = sorted(set().union(*(data["contacts"][i] for i in row["cal_indices"])))
        row["cost_match"] = dict(sources=list(labels), receivers=common,
                                  rule="two_source_pairs_same_receiver_ids_max_common_coverage_then_hash")
        validate_context(data, row)
        out.append(row)
    c1, c2 = [costs(data, v) for v in out]
    for field in ("sources", "mean_waveform_rows", "receivers", "receiver_ids",
                  "covered_test_receivers", "test_receiver_coverage"):
        assert c1[field] == c2[field], "cost-size matching failed: " + field
    assert c1["sources"] == 2
    assert c1["mean_waveform_rows"] == 2 * c1["receivers"]
    return out, None


def cost_manifests(data, contexts):
    lookup = {(m.key(v), v["budget"]): v for v in contexts}
    rows, excluded = [], []
    for two in m.eligible(contexts, 2, True):
        pair, failure = size_match(data, lookup[m.key(two), 1], two)
        if failure:
            excluded.append(failure)
        else:
            rows.extend(pair)
    return rows, excluded


def joint_correction(prior, target, cal, test, receivers, setting):
    """Penalized patient intercept plus receiver effects, separate penalties.

    Empty calibration falls back to population; unseen receivers use the
    shrunk patient offset, not a new receiver/source estimate.
    """
    if not len(cal):
        return np.zeros((len(test), target.shape[1]))
    ap, ar = setting
    assert ap > 0 and ar > 0
    residual = target[cal] - prior[cal]
    keys, inverse = np.unique(receivers[cal], return_inverse=True)
    n = np.bincount(inverse).astype(float)
    sums = np.zeros((len(keys), residual.shape[1]))
    np.add.at(sums, inverse, residual)
    patient = (residual.sum(0) - (n[:, None] * sums / (n[:, None] + ar)).sum(0)) / (
        len(cal) + ap - np.sum(n * n / (n + ar)))
    effects = (sums - n[:, None] * patient) / (n[:, None] + ar)
    lookup = dict(zip(keys, effects))
    return patient + np.array([lookup.get(r, np.zeros(target.shape[1])) for r in receivers[test]])


def predict(data, prior, v, features, mode, setting):
    validate_context(data, v)
    cal, test = np.array(v["cal_indices"], int), np.array(v["test_indices"], int)
    y, rec = data["target"], data["receivers"]
    if mode == "population":
        return prior[test].copy()
    if mode in ("legacy_receiver", "legacy_source"):
        return m.b.adapt(prior, y, cal, test, rec, mode.split("_")[1], setting, features)
    joint, interaction = setting if mode == "joint_source" else (setting, None)
    correction = joint_correction(prior, y, cal, test, rec, joint)
    if mode == "joint_source" and interaction is not None and len(cal):
        alpha, length = interaction
        residual = y[cal] - prior[cal] - joint_correction(prior, y, cal, cal, rec, joint)
        f = features["source", length]
        fc = f[cal]
        correction += f[test] @ np.linalg.solve(fc.T @ fc + alpha * np.eye(fc.shape[1]), fc.T @ residual)
    return prior[test] + correction


def score(data, folds, prior, features, mode, setting):
    return float(np.mean([np.mean((data["target"][v["test_indices"]] -
                                  predict(data, prior, v, features, mode, setting)) ** 2) for v in folds]))


def tune(data, outer, inner_priors, contexts, features, budget, base):
    folds = [(p, [v for v in m.eligible(contexts, budget) if v["patient"] == p], priors[base])
             for patients, priors in inner_priors for p in patients]
    folds = [(p, vv, prior) for p, vv, prior in folds if vv]
    assert folds, "no exact-budget inner patients"
    records = []
    def evaluate(mode, setting):
        values = {p: score(data, vv, prior, features, mode, setting) for p, vv, prior in folds}
        result = dict(mode=mode, setting=setting, inner_mse=float(np.mean(list(values.values()))),
                      inner_patient_values=values, inner_patients=len(values),
                      inner_contexts=sum(len(vv) for _, vv, _ in folds))
        records.append(result)
        return result
    def choose(rows):
        return min(rows, key=lambda v: (v["inner_mse"], stable((v["mode"], v["setting"]))))
    population = evaluate("population", None)
    legacy_receiver = choose([evaluate("legacy_receiver", s) for s in m.b.SETTINGS["receiver"]])
    legacy_source = choose([evaluate("legacy_source", s) for s in SOURCE])
    joint = choose([evaluate("joint", s) for s in JOINT])
    # Same jointly tuned nuisance for every interaction setting; None allows no
    # increment. Selection uses only training patients, never outer outcomes.
    joint_source = choose([evaluate("joint_source", (joint["setting"], s)) for s in (None, *SOURCE)])
    selected = {v["mode"]: v for v in (population, legacy_receiver, legacy_source, joint, joint_source)}
    for v in selected.values():
        v.update(outer=outer, budget=budget, base=base, tuning="exact_budget_patient_equal_nested_outer")
    return selected, records


def protected_hashes(certified):
    paths = [certified / name for name in ("provenance.json", "split_manifest.json", "pair_manifest.json",
                                         "matched_budget_audit.json")]
    paths += sorted(certified.glob("*/complete.json"))
    paths += sorted(certified.glob("*/population_priors.npz"))
    return {str(p): m.digest(p) for p in paths}


def summarize(records, cost_records, single, pair, cost_single, cost_pair):
    summary = []
    for design, contexts in (("original", {"single": single, "joint": pair}),
                              ("matched_cost", {"single": cost_single, "joint": cost_pair})):
        budgets = (0, 1, 2) if design == "original" else (1, 2)
        for task, vv in contexts.items():
            for budget in budgets:
                allowed = {m.key(v) for v in m.eligible(vv, budget, True)}
                rr = [v for v in records if v["design"] == design and v["task"] == task
                      and v["budget"] == budget and m.key(v) in allowed]
                models = {name: m.macro([v for v in rr if v["model"] == name], "mse")
                          for name in sorted({v["model"] for v in rr})}
                assert len(rr) == len(allowed) * 13, "incomplete model/context grid"
                cc = [v for v in cost_records if v["design"] == design and v["task"] == task
                      and v["budget"] == budget and m.key(v) in allowed]
                assert len(cc) == len(allowed)
                denom = dict(patients=len({v["patient"] for v in cc}), contexts=len(cc),
                             test_rows=sum(v["test_rows"] for v in cc),
                             matched_contrast_rows=sum(v["matched_contrast_rows"] for v in cc),
                             unique_test_rows=len({(v["patient"], i) for v in cc for i in v["test_indices"]}),
                             calibration_row_uses=sum(v["cost"]["mean_waveform_rows"] for v in cc),
                             calibration_source_uses=sum(v["cost"]["sources"] for v in cc),
                             calibration_receiver_uses=sum(v["cost"]["receivers"] for v in cc),
                             unique_calibration_rows=len({(v["patient"], i) for v in cc for i in v["cal_indices"]}),
                             pulse_counts=None)
                comparisons = {}
                for base in ("ridge", "extratrees"):
                    for control, source in (("population", "joint"), ("legacy_receiver", "joint"),
                                             ("joint", "legacy_source"), ("joint", "joint_source")):
                        comparisons[base + ":" + source + "_minus_" + control] = m.paired_bootstrap(
                            models[base + "+" + control]["patient_values"],
                            models[base + "+" + source]["patient_values"])
                comparisons["source_policy_minus_same_base_joint"] = m.paired_bootstrap(
                    models["source_policy_same_base_joint"]["patient_values"],
                    models["source_policy"]["patient_values"])
                item = dict(design=design, task=task, budget=budget, denominators=denom, models=models,
                            comparisons=comparisons,
                            cost_contexts=cc,
                            weighting="rows within context; contexts within patient; patients equally")
                summary.append(item)
    # Paired cost-controlled component-dose comparison: identical context keys,
    # source counts, row counts and receiver IDs at one versus two components.
    dose = []
    for task in ("single", "joint"):
        one, two = [next(v for v in summary if v["design"] == "matched_cost" and
                         v["task"] == task and v["budget"] == z) for z in (1, 2)]
        for base in ("ridge", "extratrees"):
            for mode in ("joint", "joint_source", "legacy_source"):
                model = base + "+" + mode
                dose.append(dict(task=task, model=model, budget_two_minus_one=m.paired_bootstrap(
                    one["models"][model]["patient_values"], two["models"][model]["patient_values"])))
    return summary, dose


def run(root, certified, output):
    assert output.resolve() != certified.resolve()
    assert not output.exists(), "new isolated directory required; do not overwrite or silently resume"
    receipt = protected_hashes(certified)
    data = m.load_data(root)
    singles = json.loads((certified / "split_manifest.json").read_text())
    pairs = json.loads((certified / "pair_manifest.json").read_text())
    reconstructed_s, reconstructed_p = m.manifests(data)
    assert singles == json.loads(json.dumps(reconstructed_s))
    assert pairs == json.loads(json.dumps(reconstructed_p))
    m.verify_manifests(data, reconstructed_s, reconstructed_p)
    cs, es = cost_manifests(data, singles)
    cp, ep = cost_manifests(data, pairs)
    assert cs and cp, "no cost-matched contexts"
    output.mkdir(parents=True)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    features = m.make_features(data["raw"])
    provenance = dict(version=VERSION, status="post_discovery_exploratory",
                      certified_hashes_before=receipt, source_sha256=m.digest(__file__),
                      primitive_provenance=m.provenance(root), joint_grid=JOINT, source_grid=SOURCE,
                      note="legacy receiver already jointly fits patient and receiver with equal penalties",
                      pulse_counts="not available; metadata repeats are not pulses")
    m.put(output / "provenance.json", provenance)
    (output / "runner_source.py").write_bytes(Path(__file__).read_bytes())
    m.put(output / "cost_match_manifest.json", dict(single=cs, joint=cp,
                                                   excluded_single=es, excluded_joint=ep))
    records, cost_records, audits, tuning = [], [], [], []
    for outer in sorted(data["groups"]):
        training = [p for p in sorted(data["groups"]) if p != outer]
        inner_priors = [(inner, m.population(data, outer, inner, audits))
                        for inner in [training[k::4] for k in range(4)]]
        with np.load(certified / outer / "population_priors.npz") as z:
            priors = {base: z[base].copy() for base in ("ridge", "extratrees")}
        directory = output / outer
        directory.mkdir()
        patient_records, selections = [], []
        for design, ss, pp, budgets in (("original", singles, pairs, (0, 1, 2)),
                                         ("matched_cost", cs, cp, (1, 2))):
            for budget in budgets:
                chosen = {}
                for base in priors:
                    chosen[base], trace = tune(data, outer, inner_priors, ss, features, budget, base)
                    tuning.append(dict(outer=outer, design=design, budget=budget, base=base, candidates=trace))
                    selections.append(dict(design=design, budget=budget, base=base, selected=chosen[base]))
                # Select source-capable policy on training magnitude error only;
                # paired joint comparator inherits exactly that population base.
                source_base = min(priors, key=lambda base: (chosen[base]["joint_source"]["inner_mse"], base))
                joint_base = min(priors, key=lambda base: (chosen[base]["joint"]["inner_mse"], base))
                for task, contexts in (("single", ss), ("joint", pp)):
                    for v in [v for v in m.eligible(contexts, budget, True) if v["patient"] == outer]:
                        pred = {}
                        for base, modes in chosen.items():
                            for mode, selection in modes.items():
                                pred[base + "+" + mode] = predict(data, priors[base], v, features, mode, selection["setting"])
                        pred["source_policy"] = pred[source_base + "+joint_source"]
                        pred["source_policy_same_base_joint"] = pred[source_base + "+joint"]
                        pred["selected_joint"] = pred[joint_base + "+joint"]
                        test = np.array(v["test_indices"])
                        truth = data["target"][test]
                        if task == "joint":
                            a, c = np.array(v["matched_rows"], int).T
                            lookup = {i: pos for pos, i in enumerate(test)}
                            la, lc = [lookup[i] for i in a], [lookup[i] for i in c]
                            truth = data["target"][a] - data["target"][c]
                            pred = {name: value[la] - value[lc] for name, value in pred.items()}
                            for base in priors:
                                np.testing.assert_allclose(pred[base + "+joint"], pred[base + "+population"], atol=1e-10)
                        row = dict(patient=outer, held=v["held"], budget=budget, design=design, task=task)
                        for name, value in pred.items():
                            patient_records.append(dict(**row, model=name, mse=np.mean((truth - value) ** 2, 0).tolist()))
                        artifact = f"{design}_{task}_{budget}_{'_'.join(map(str, v['held']))}.npz"
                        np.savez_compressed(directory / artifact, test_indices=test, cal_indices=v["cal_indices"],
                                            truth=truth, **pred)
                        cost_records.append(dict(**row, cost=costs(data, v), test_rows=len(test),
                                                 matched_contrast_rows=len(truth) if task == "joint" else 0,
                                                 cal_indices=v["cal_indices"], test_indices=v["test_indices"],
                                                 source_policy_base=source_base, selected_joint_base=joint_base))
        records.extend(patient_records)
        m.put(directory / "complete.json", dict(records=patient_records, selections=selections))
        m.put(output / "progress.json", dict(completed_patient=outer,
                                             completed_patients=len(list(output.glob("*/complete.json")))))
        print("EXPLORATORY_OUTER_COMPLETE", outer, flush=True)
    assert receipt == protected_hashes(certified), "certified artifacts changed"
    for audit in audits:
        assert not set(data["patients"][audit["fit_indices"]]) & {audit["outer"], *audit["inner"]}
    curves, dose = summarize(records, cost_records, singles, pairs, cs, cp)
    m.put(output / "population_audit.json", audits)
    m.put(output / "tuning_audit.json", tuning)
    m.put(output / "context_metrics.json", records)
    m.put(output / "report.json", dict(version=VERSION, status="completed_post_discovery_exploratory",
                                      curves=curves, matched_cost_dose=dose,
                                      exclusions=dict(single=es, joint=ep),
                                      verification=dict(certified_unchanged=True, population_refits=len(audits),
                                                        outer_patients=len(data["groups"]),
                                                        joint_cancellation=True, manifests_reconstructed=True),
                                      limitations=["Post-discovery reuse, descriptive uncertainty only",
                                                   "Mean responses, no pulse acquisition counts or trial reliability",
                                                   "Cost match changes calibration row support and eligible cohort",
                                                   "Two source pairs matched across one versus two transitive components",
                                                   "Population and interaction still use allowed source geometry",
                                                   "No equivalence margin; no universal null"]))
    hashes = {str(p.relative_to(output)): m.digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    m.put(output / "output_hashes.json", hashes)
    print("EXPLORATORY_COMPLETE", json.dumps(dict(report_sha256=hashes["report.json"],
                                                files=len(hashes), population_refits=len(audits))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "research/artifacts")
    parser.add_argument("--certified", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.certified or args.root / "thalamocortical_exact_budget_v2", args.output)
