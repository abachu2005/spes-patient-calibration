"""Exact-budget nested discovery rerun and matched-cohort audit.

Owns only --output (never the original allsource output). Numerical primitives
are imported from the unchanged original; its source is hashed and snapshotted.
All data-intensive commands are intended for the GCP VM.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thalamocortical_allsource_benchmark as b

VERSION = "exact-budget-v2"
BUDGETS = (0, 1, 2)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def put(path, value):
    b.write(Path(path), value)


def load_data(root, targets=True):
    entries = json.loads((root / "waveform-pilot-v1/entries.json").read_text())
    needed = {i for e in entries for i in e["indices"]}
    with (root / "metadata-v2/metadata.csv").open() as f:
        rows = {i: r for i, r in enumerate(csv.DictReader(f)) if i in needed}
    contacts, raw = [], []
    for e in entries:
        rr = [rows[i] for i in e["indices"]]
        for r in rr:
            assert (r["aSubID"], r["stim_chan"], r["record_chan"]) == (
                e["patient"], e["source"], e["receiver"])
            assert r["sc1"].strip() and r["sc2"].strip()
        contacts.append(set().union(*({r["sc1"].strip(), r["sc2"].strip()} for r in rr)))
        r = rows[e["valid_indices"][0]]
        xyz = np.array([float(r[f"{d}_coord_{i}"])
                        for d in ("MNIout", "MNIin") for i in (1, 2, 3)])
        raw.append(np.r_[xyz, xyz[3:] - xyz[:3], float(r["eudDist"]),
                         np.log1p(float(r["eudDist"]))])
    raw = np.array(raw)
    assert np.isfinite(raw).all()
    data = dict(entries=entries, contacts=contacts, raw=raw,
                patients=np.array([e["patient"] for e in entries]),
                receivers=np.array([e["receiver"] for e in entries]),
                sources=np.array([e["source"] for e in entries]),
                cats=np.array([e["anatomy"] for e in entries]))
    data["groups"] = b.components(entries, contacts)
    if targets:
        waveform = np.load(root / "waveform-pilot-v1/targets.npy", mmap_mode="r")
        assert waveform.shape == (len(entries), 2201)
        data["target"] = np.log1p(np.column_stack([
            np.mean(waveform[:,a:z].astype(float)**2, 1) for a,z in b.WINDOWS]))
        assert np.isfinite(data["target"]).all()
    return data


def context(data, patient, held, budget):
    groups, contacts = data["groups"][patient], data["contacts"]
    test, cal, chosen = b.split(groups, set(held), budget, contacts)
    held = sorted(held)
    contact_sets = [set().union(*(contacts[i] for i in groups[j])) for j in held]
    for a, c in itertools.combinations(contact_sets, 2):
        assert not a & c
    return dict(patient=patient, held=held, budget=budget,
                actual_budget=len(chosen), chosen=chosen,
                test_indices=test.tolist(), cal_indices=cal.tolist(),
                test_contacts=sorted(set().union(*contact_sets)),
                cal_contacts=sorted(set().union(*(contacts[i] for i in cal))))


def manifests(data):
    singles, pairs = [], []
    rec = data["receivers"]
    for p, groups in data["groups"].items():
        for j in range(len(groups)):
            for budget in BUDGETS:
                singles.append(context(data, p, [j], budget))
        for j, k in itertools.combinations(range(len(groups)), 2):
            matched = [(int(a), int(c)) for a in groups[j] for c in groups[k]
                       if rec[a] == rec[c]]
            if not matched:
                continue
            for budget in BUDGETS:
                v = context(data, p, [j, k], budget)
                if v["actual_budget"] != budget:
                    continue
                v["matched_rows"] = matched
                pairs.append(v)
    return singles, pairs


def key(row):
    return row["patient"], tuple(row["held"])


def eligible(rows, budget, matched=False):
    common = {key(v) for v in rows
              if v["budget"] == max(BUDGETS) and v["actual_budget"] == max(BUDGETS)}
    return [v for v in rows if v["budget"] == budget
            and v["actual_budget"] == budget and (not matched or key(v) in common)]


def cohort_counts(rows):
    result = {}
    for matched in (False, True):
        result["matched" if matched else "exact"] = {
            str(z): dict(patients=len({v["patient"] for v in eligible(rows, z, matched)}),
                         contexts=len(eligible(rows, z, matched)))
            for z in BUDGETS}
    return result


def verify_manifests(data, singles, pairs):
    expected_s, expected_p = manifests(data)
    assert singles == expected_s, "single manifests differ from physical metadata reconstruction"
    assert pairs == expected_p, "pair manifests differ from physical metadata reconstruction"
    for rows in (singles, pairs):
        lookup = {(v["patient"], tuple(v["held"]), v["budget"]): v for v in rows}
        assert len(lookup) == len(rows)
        for v in rows:
            assert not set(v["test_indices"]) & set(v["cal_indices"])
            assert not set(v["test_contacts"]) & set(v["cal_contacts"])
            assert not set(v["held"]) & set(v["chosen"])
            assert v["actual_budget"] == len(v["chosen"])
            if v["budget"] == 2 and v["actual_budget"] == 2:
                one = lookup[v["patient"], tuple(v["held"]), 1]
                assert one["chosen"] == v["chosen"][:1]
                if "matched_rows" in v:
                    assert one["matched_rows"] == v["matched_rows"]


def make_features(raw):
    features = {}
    for mode in b.MODES[2:]:
        for length in (10., 40.):
            rng = np.random.default_rng(b.SEED)
            z = raw[:,3:6] if mode == "spatial" else raw[:,:6]
            f = np.sqrt(2/32)*np.cos(
                z @ (rng.normal(size=(z.shape[1],32))/length)
                + rng.uniform(0,2*np.pi,32))
            if mode == "source":
                f = np.column_stack([f, np.sqrt(2/16)*np.cos(
                    raw[:,:3] @ (rng.normal(size=(3,16))/length)
                    + rng.uniform(0,2*np.pi,16))])
            features[mode,length] = np.column_stack([np.ones(len(raw)),f])
    return features


def population(data, outer, inner, audit, trees=96):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    ix = b.train_indices(data["patients"], {outer, *inner})
    raw, cats, y = data["raw"], data["cats"], data["target"]
    audit.append(dict(outer=outer, inner=list(inner),
                      training=sorted(set(data["patients"][ix])),
                      fit_indices=ix.tolist(), scaler_fit_indices=ix.tolist(),
                      encoder_fit_indices=ix.tolist()))
    scaler = StandardScaler().fit(raw[ix])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cats[ix])
    x = np.column_stack([scaler.transform(raw), encoder.transform(cats)])
    ridge = Ridge(alpha=100).fit(x[ix], y[ix]).predict(x)
    et = ExtraTreesRegressor(n_estimators=trees, max_depth=24, min_samples_leaf=5,
                            max_features=1., random_state=b.SEED, n_jobs=1)
    return dict(ridge=ridge, extratrees=et.fit(x[ix], y[ix]).predict(x))


def candidates():
    for base in ("ridge", "extratrees"):
        yield base, "population", None
        for mode in b.MODES:
            for setting in b.SETTINGS[mode]:
                yield base, mode, setting


def predict(priors, y, v, rec, features, candidate):
    base, mode, setting = candidate
    test = np.array(v["test_indices"], int)
    if mode == "population":
        return priors[base][test].copy()
    return b.adapt(priors[base], y, np.array(v["cal_indices"], int),
                   test, rec, mode, setting, features)


def inner_scores(data, priors, inner, singles, features, budgets=BUDGETS):
    """No capped folds, no outer outcomes; component then patient macro score."""
    scores = {}
    for budget in budgets:
        folds = [v for v in eligible(singles, budget) if v["patient"] == inner]
        if not folds:
            continue
        for candidate in candidates():
            errors = []
            for v in folds:
                pred = predict(priors, data["target"], v, data["receivers"],
                               features, candidate)
                truth = data["target"][v["test_indices"]]
                errors.append(float(np.mean((truth-pred)**2)))
            scores[budget, candidate] = float(np.mean(errors))
    return scores


def select(scores, outer):
    selections = []
    for budget in BUDGETS:
        for base in ("ridge", "extratrees"):
            for mode in ("population", *b.MODES):
                allowed = [(c, float(np.mean(v))) for (z,c),v in scores.items()
                           if z == budget and c[:2] == (base,mode) and v]
                assert allowed, (outer,budget,base,mode)
                candidate, error = min(allowed, key=lambda x: (x[1], str(x[0])))
                selections.append(dict(outer=outer, budget=budget, base=base,
                                       mode=mode, setting=candidate[2], inner_mse=error,
                                       eligible_inner_patients=len(scores[budget,candidate]),
                                       tuning_policy="exact_actual_budget"))
    return selections


def model_candidates(selections, budget):
    out = {}
    for s in selections:
        if s["budget"] != budget:
            continue
        model = s["base"] if s["mode"] == "population" else s["base"]+"+"+s["mode"]
        out[model] = (s["base"], s["mode"],
                      tuple(s["setting"]) if s["setting"] is not None else None)
    return out


def selected_models(selections, budget):
    ss = [s for s in selections if s["budget"] == budget]
    def choose(source):
        pool = [s for s in ss if (s["mode"] == "source") == source]
        s = min(pool, key=lambda x: (x["inner_mse"], x["base"], x["mode"]))
        return s["base"] if s["mode"] == "population" else s["base"]+"+"+s["mode"]
    return choose(False), choose(True)


def macro(records, field):
    """Equal contexts within each patient, then equal patients."""
    groups = defaultdict(list)
    for v in records:
        groups[v["patient"]].append(v[field])
    pp = {p: np.mean(v, axis=0).tolist() for p,v in sorted(groups.items())}
    return dict(patients=len(pp), contexts=len(records), patient_values=pp,
                mean=np.mean(list(pp.values()),axis=0).tolist() if pp else None)


def paired_bootstrap(control, source, draws=5000):
    assert control.keys() == source.keys(), "bootstrap patient cohorts differ"
    patients = sorted(control)
    if not patients:
        return None
    delta = np.array([source[p] for p in patients])-np.array([control[p] for p in patients])
    ix = np.random.default_rng(b.SEED).integers(0,len(patients),(draws,len(patients)))
    return dict(patients=patients, source_minus_control=delta.mean(0).tolist(),
                bootstrap95=np.quantile(delta[ix].mean(1),[.025,.975],axis=0).tolist(),
                interpretation="descriptive patient resampling; overlapping training and discovery reuse")


def contrast_metrics(truth, delta, receivers):
    valid = np.abs(truth)>1e-12
    accuracy = np.where(np.abs(delta)<1e-12, .5, (np.sign(truth)==np.sign(delta)).astype(float))
    pooled = [b.mean(accuracy[valid[:,w],w].tolist()) for w in range(5)]
    byrec, recvalid = [], []
    for r in sorted(set(receivers)):
        ix = np.flatnonzero(receivers == r)
        byrec.append([b.mean(accuracy[ix,w][valid[ix,w]].tolist()) for w in range(5)])
        recvalid.append(np.mean((truth[ix]-delta[ix])**2,axis=0).tolist())
    return dict(mse=np.mean((truth-delta)**2,axis=0).tolist(),
                accuracy=pooled, valid_counts=valid.sum(0).tolist(),
                receiver_macro_mse=np.mean(recvalid,axis=0).tolist(),
                receiver_macro_accuracy=[b.mean([v[w] for v in byrec]) for w in range(5)])


def paired_rank(data, indices, control, source):
    """Common source and window validity, never independently averaged cohorts."""
    y = data["target"][indices]
    labels = data["sources"][indices]
    rows = []
    for label in sorted(set(labels)):
        ix = np.flatnonzero(labels == label)
        for w in range(5):
            valid = (len(ix)>=5 and np.ptp(y[ix,w])>1e-12
                     and np.ptp(control[ix,w])>1e-12 and np.ptp(source[ix,w])>1e-12)
            if valid:
                rows.append(dict(source=str(label), window=w,
                                 control=float(spearmanr(y[ix,w],control[ix,w]).statistic),
                                 source_model=float(spearmanr(y[ix,w],source[ix,w]).statistic)))
    return dict(valid_sources=[sum(v["window"]==w for v in rows) for w in range(5)],
                control=[b.mean([v["control"] for v in rows if v["window"]==w]) for w in range(5)],
                source=[b.mean([v["source_model"] for v in rows if v["window"]==w]) for w in range(5)])


def evaluate_outer(data, outer, selections, priors, features, singles, pairs, directory):
    directory.mkdir()
    np.savez_compressed(directory/"population_priors.npz", **priors)
    single_metrics, pair_metrics = [], []
    # One artifact per patient/budget contains all exact single-held predictions.
    for budget in BUDGETS:
        folds = [v for v in eligible(singles,budget) if v["patient"] == outer]
        models = model_candidates(selections,budget)
        blocks = defaultdict(list)
        for v in folds:
            for model,candidate in models.items():
                pred = predict(priors,data["target"],v,data["receivers"],features,candidate)
                blocks[model].append(pred)
                single_metrics.append(dict(patient=outer,held=v["held"],budget=budget,
                                           actual_budget=v["actual_budget"],model=model,
                                           mse=np.mean((data["target"][v["test_indices"]]-pred)**2,0).tolist()))
        if folds:
            indices = np.concatenate([v["test_indices"] for v in folds]).astype(int)
            np.savez_compressed(directory/f"single_{budget}.npz", indices=indices,
                                **{m:np.concatenate(x) for m,x in blocks.items()})
        for v in [x for x in pairs if x["patient"]==outer and x["budget"]==budget]:
            a,c = np.array(v["matched_rows"],int).T
            lookup = {i:pos for pos,i in enumerate(v["test_indices"])}
            la,lc = [lookup[i] for i in a],[lookup[i] for i in c]
            truth = data["target"][a]-data["target"][c]
            deltas = {}
            for model,candidate in models.items():
                pred = predict(priors,data["target"],v,data["receivers"],features,candidate)
                delta = pred[la]-pred[lc]
                deltas[model] = delta
                pair_metrics.append(dict(patient=outer,held=v["held"],budget=budget,
                                         actual_budget=budget,model=model,
                                         **contrast_metrics(truth,delta,data["receivers"][a])))
            for base in ("ridge","extratrees"):
                for mode in ("patient","receiver"):
                    np.testing.assert_allclose(deltas[base+"+"+mode],deltas[base],atol=1e-10,rtol=1e-10)
            j,k = v["held"]
            np.savez_compressed(directory/f"pair_{budget}_{j}_{k}.npz",
                                matched_rows=np.array(v["matched_rows"]),truth=truth,**deltas)
    result = dict(patient=outer, selections=selections, single_metrics=single_metrics,
                  pair_metrics=pair_metrics)
    return result


def summarize(data, singles, pairs, completed, output):
    selections = {v["patient"]:v["selections"] for v in completed}
    sm = [r for v in completed for r in v["single_metrics"]]
    pm = [r for v in completed for r in v["pair_metrics"]]
    curves = []
    for task,contexts,metrics in (("single",singles,sm),("joint",pairs,pm)):
        for matched in (False,True):
            for budget in BUDGETS:
                allowed = {key(v) for v in eligible(contexts,budget,matched)}
                rr = [v for v in metrics if v["budget"]==budget and key(v) in allowed]
                expected = len(allowed)*10
                assert len(rr)==expected, (task,matched,budget,len(rr),expected)
                models = {m:macro([v for v in rr if v["model"]==m],"mse")
                          for m in sorted({v["model"] for v in rr})}
                control,source = [],[]
                for p in sorted({v["patient"] for v in rr}):
                    cm,ss = selected_models(selections[p],budget)
                    control.extend(v for v in rr if v["patient"]==p and v["model"]==cm)
                    source.extend(v for v in rr if v["patient"]==p and v["model"]==ss)
                cc,sc = macro(control,"mse"),macro(source,"mse")
                item = dict(task=task,cohort="matched" if matched else "all_exact",
                            budget=budget,models=models,control=cc,source=sc,
                            paired_uncertainty=paired_bootstrap(cc["patient_values"],sc["patient_values"]))
                item["same_base_source_ablation"] = {
                    base: {
                        comparator: paired_bootstrap(
                            models[comparator]["patient_values"],
                            models[base+"+source"]["patient_values"])
                        for comparator in (base,base+"+receiver",base+"+patient",base+"+spatial")}
                    for base in ("ridge","extratrees")}
                if task == "single":
                    ranks = {}
                    for p in cc["patient_values"]:
                        cm,ss = selected_models(selections[p],budget)
                        with np.load(output/p/f"single_{budget}.npz") as z:
                            ix = z["indices"]
                            allowed_rows = {i for v in eligible(contexts,budget,matched)
                                            if v["patient"]==p for i in v["test_indices"]}
                            mask = np.array([i in allowed_rows for i in ix])
                            ranks[p] = paired_rank(data,ix[mask],z[cm][mask],z[ss][mask])
                    item["paired_within_source_rank"] = ranks
                else:
                    item["contrast_weighting"] = (
                        "matched rows within held-component context, contexts within patient, patients equally")
                    item["receiver_macro_accuracy_weighting"] = (
                        "receivers within context, contexts within patient, patients equally; "
                        "not receiver-first across all contexts")
                    # Contexts with no non-tied truth are excluded identically for both models.
                    for field in ("accuracy","receiver_macro_accuracy"):
                        valid = [{key(v) for v in rows if v[field][w] is not None}
                                 for rows in (control,source) for w in range(5)]
                        statistics = []
                        for w in range(5):
                            common = valid[w]&valid[5+w]
                            def window_values(rows):
                                pp=defaultdict(list)
                                for v in rows:
                                    if key(v) in common: pp[v["patient"]].append(v[field][w])
                                return {p:[float(np.mean(x))] for p,x in pp.items()}
                            cv,sv=window_values(control),window_values(source)
                            statistics.append(dict(valid_contexts=len(common),valid_patients=len(cv),
                                                   control=b.mean([x[0] for x in cv.values()]),
                                                   source=b.mean([x[0] for x in sv.values()]),
                                                   uncertainty=paired_bootstrap(cv,sv)))
                        item[field]=statistics
                curves.append(item)
    return curves


def provenance(root):
    import sklearn
    files = [Path(__file__),Path(b.__file__),root/"waveform-pilot-v1/entries.json",
             root/"metadata-v2/metadata.csv",root/"waveform-pilot-v1/targets.npy"]
    return dict(version=VERSION,hashes={str(p):digest(p) for p in files},
                environment=dict(python=platform.python_version(),numpy=np.__version__,
                                 sklearn=sklearn.__version__),
                windows=[list(v) for v in b.WINDOWS],seed=b.SEED,trees=96,n_jobs=1,
                tuning_policy="exact_actual_budget",control_candidates="population,patient,receiver,spatial",
                source_comparison="independently inner-selected policy; same-base models also supplied")


def audit_command(root, original, output):
    data = load_data(root,targets=False)
    singles,pairs = manifests(data)
    verify_manifests(data,singles,pairs)
    old=json.loads((original/"split_audit.json").read_text())
    lookup={(v["patient"],v["held"][0],v["budget"]):v for v in singles}
    for v in old:
        n=lookup[v["patient"],v["component"],v["budget"]]
        assert v["actual_budget"]==n["actual_budget"] and v["chosen"]==n["chosen"]
        assert v["test_contacts"]==n["test_contacts"] and v["cal_contacts"]==n["cal_contacts"]
        assert v["test_rows"]==len(n["test_indices"]) and v["cal_rows"]==len(n["cal_indices"])
    assert len(old)==len(singles)
    output.mkdir(parents=True,exist_ok=True)
    artifact=dict(status="eligibility_verified_not_final_metrics",single=cohort_counts(singles),
                  joint=cohort_counts(pairs),single_manifest=singles,pair_manifest=pairs,
                  original_audit_sha256=digest(original/"split_audit.json"),
                  original_tuning="capped; not repaired by reporting filters",
                  corrected_runner=VERSION,source_sha256=digest(__file__))
    put(output/"eligibility_audit.json",artifact)
    print(json.dumps({k:artifact[k] for k in ("status","single","joint")}),flush=True)


def verify_completed(data, singles, pairs, completed, output):
    assert {v["patient"] for v in completed}==set(data["groups"]), "run incomplete"
    audits=[]
    for v in completed:
        patient=v["patient"]
        audit=json.loads((output/patient/"population_audit.json").read_text())
        assert len(audit)==5
        for fold in audit:
            ix=np.array(fold["fit_indices"],int)
            assert fold["fit_indices"]==fold["scaler_fit_indices"]==fold["encoder_fit_indices"]
            assert not set(data["patients"][ix]) & {fold["outer"],*fold["inner"]}
        audits.extend(audit)
        for task,contexts,metrics in (("single",singles,v["single_metrics"]),
                                      ("pair",pairs,v["pair_metrics"])):
            expected={(key(x),x["budget"],m) for z in BUDGETS
                      for x in eligible(contexts,z) if x["patient"]==patient
                      for m in model_candidates(v["selections"],z)}
            actual={(key(x),x["budget"],x["model"]) for x in metrics}
            assert expected==actual and len(actual)==len(metrics), task+" metrics incomplete/duplicated"
        for x in [q for q in pairs if q["patient"]==patient]:
            j,k=x["held"]
            with np.load(output/patient/f"pair_{x['budget']}_{j}_{k}.npz") as z:
                assert z["matched_rows"].tolist()==[list(r) for r in x["matched_rows"]]
                a,c=np.array(x["matched_rows"]).T
                np.testing.assert_array_equal(z["truth"],data["target"][a]-data["target"][c])
                for base in ("ridge","extratrees"):
                    for mode in ("patient","receiver"):
                        np.testing.assert_allclose(z[base+"+"+mode],z[base],atol=1e-10,rtol=1e-10)
    verify_manifests(data,singles,pairs)
    return dict(population_fits=len(audits),completed_patients=len(completed),
                manifests_reconstructed=True,all_expected_metrics_present=True,
                joint_offset_cancellation=True,actual_data_verification="passed_no_skip")


def run_command(root, output):
    output.mkdir(parents=True,exist_ok=True)
    lock=output/"runner.lock"
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.write(fd,str(os.getpid()).encode()); os.close(fd)
    try:
        receipt=provenance(root)
        receipt_path=output/"provenance.json"
        if receipt_path.exists():
            assert json.loads(receipt_path.read_text())==receipt, "resume source/data/environment changed"
        else:
            put(receipt_path,receipt)
            (output/"runner_source.py").write_bytes(Path(__file__).read_bytes())
            (output/"benchmark_primitives.py").write_bytes(Path(b.__file__).read_bytes())
        data=load_data(root)
        features=make_features(data["raw"])
        singles,pairs=manifests(data)
        verify_manifests(data,singles,pairs)
        put(output/"split_manifest.json",singles)
        put(output/"pair_manifest.json",pairs)
        np.savez_compressed(output/"targets_features.npz",target=data["target"],raw=data["raw"])
        completed=[]
        for outer in sorted(data["groups"]):
            directory=output/outer
            if (directory/"complete.json").exists():
                completed.append(json.loads((directory/"complete.json").read_text()))
                continue
            if directory.exists():
                # Preserve failed partial artifacts; only complete receipts are reused.
                directory.rename(output/f"{outer}.partial.{time.time_ns()}")
            training=[p for p in sorted(data["groups"]) if p!=outer]
            scores=defaultdict(list); popaudit=[]
            for inner in [training[k::4] for k in range(4)]:
                priors=population(data,outer,inner,popaudit)
                for p in inner:
                    for k,v in inner_scores(data,priors,p,singles,features).items():
                        scores[k].append(v)
            selections=select(scores,outer)
            priors=population(data,outer,[],popaudit)
            result=evaluate_outer(data,outer,selections,priors,features,singles,pairs,directory)
            put(directory/"population_audit.json",popaudit)
            # completion receipt is published only after all outer artifacts exist.
            put(directory/"complete.json",result)
            completed.append(result)
            put(output/"progress.json",dict(status="running",completed_patients=[v["patient"] for v in completed]))
            print("EXACT_OUTER_COMPLETE",outer,flush=True)
        verification=verify_completed(data,singles,pairs,completed,output)
        assert provenance(root)==receipt, "input/source changed during execution"
        report=dict(status="completed_corrected_discovery",version=VERSION,
                    single=cohort_counts(singles),joint=cohort_counts(pairs),
                    verification=verification,selections=[s for v in completed for s in v["selections"]],
                    curves=summarize(data,singles,pairs,completed,output),
                    limitations=["Adaptive discovery reuse; not independent confirmation",
                                 "Index windows; timing/normalization unresolved",
                                 "Stimulation-contact disjoint, receivers may overlap",
                                 "Budget-specific policies; not a causal dose effect"])
        put(output/"matched_budget_audit.json",report)
        print("EXACT_MATCHED_COMPLETE",json.dumps(verification),flush=True)
    finally:
        lock.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("audit","run","verify"))
    parser.add_argument("--root",type=Path,default=Path.home()/"research/artifacts")
    parser.add_argument("--original",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    original=args.original or args.root/"thalamocortical_allsource_v1"
    output=args.output or args.root/"thalamocortical_exact_budget_v2"
    assert output.resolve()!=original.resolve(), "must not write original output"
    if args.command=="audit":
        audit_command(args.root,original,output)
    elif args.command=="run":
        run_command(args.root,output)
    else:
        data=load_data(args.root); singles,pairs=manifests(data)
        completed=[json.loads((output/p/"complete.json").read_text()) for p in sorted(data["groups"])]
        receipt=json.loads((output/"provenance.json").read_text())
        assert provenance(args.root)==receipt, "provenance mismatch"
        verification=verify_completed(data,singles,pairs,completed,output)
        print(json.dumps(verification),flush=True)


if __name__=="__main__":
    main()
