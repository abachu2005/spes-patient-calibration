"""Post-discovery exact-kernel capacity check; same observations and nuisance.

Exact Gaussian-process posterior mean / kernel ridge residual prediction.
No predictive noise/uncertainty interpretation is assigned to GP variance.
"""
import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thalamocortical_exploratory_completion as e

GRID = tuple(itertools.product((.1, 1., 10., 100.), (10., 40.)))


def kernel(a, b, length):
    """Infinite-RFF-limit kernel of original source features (1+RBF6+RBF3)."""
    def gaussian(x, y):
        distances = np.maximum((x*x).sum(1)[:, None] + (y*y).sum(1)[None, :] - 2*x@y.T, 0.)
        return np.exp(-distances / (2*length*length))
    return 1. + gaussian(a[:, :6], b[:, :6]) + gaussian(a[:, :3], b[:, :3])


def exact_residual(raw, residual, cal, test, setting):
    if setting is None or not len(cal):
        return np.zeros((len(test), residual.shape[1]))
    alpha, length = setting
    assert alpha > 0 and length > 0
    k = kernel(raw[cal], raw[cal], length)
    k.flat[::len(cal)+1] += alpha
    return kernel(raw[test], raw[cal], length) @ cho_solve(cho_factor(k, lower=True), residual)


def predict(data, prior, v, nuisance, setting):
    e.validate_context(data, v)
    cal, test = np.array(v["cal_indices"], int), np.array(v["test_indices"], int)
    rec, y = data["receivers"], data["target"]
    joint = e.joint_correction(prior, y, cal, test, rec, nuisance)
    residual = y[cal]-prior[cal]-e.joint_correction(prior, y, cal, cal, rec, nuisance)
    return prior[test]+joint+exact_residual(data["raw"], residual, cal, test, setting)


def predict_grid(data, prior, v, nuisance):
    """Reuse each context's kernel matrices; no held-out outcomes enter fit."""
    e.validate_context(data, v)
    cal, test = np.array(v["cal_indices"], int), np.array(v["test_indices"], int)
    y, rec = data["target"], data["receivers"]
    base = prior[test]+e.joint_correction(prior, y, cal, test, rec, nuisance)
    residual = y[cal]-prior[cal]-e.joint_correction(prior, y, cal, cal, rec, nuisance)
    predictions = {None: base}
    for length in (10., 40.):
        kk = kernel(data["raw"][cal], data["raw"][cal], length)
        tk = kernel(data["raw"][test], data["raw"][cal], length)
        for alpha in (.1, 1., 10., 100.):
            regularized = kk.copy()
            regularized.flat[::len(cal)+1] += alpha
            predictions[alpha, length] = base+tk@cho_solve(cho_factor(regularized, lower=True), residual)
    return predictions


def safe_correlation(a, b):
    if len(a)<3 or np.ptp(a)<1e-12 or np.ptp(b)<1e-12:
        return None
    return float(spearmanr(a, b).statistic)


def repeats(root, data, waveform):
    """Keyed acquisition repeats, ordered within source by declared block IDs.

    Block IDs do not establish sessions, medication state, or trial independence.
    Source comparisons use each source's earlier/later lexical block pair,
    explicitly not simultaneously recorded sources.
    """
    import h5py
    repeated = [(i, x) for i, x in enumerate(data["entries"]) if len(x["valid_indices"])>=2]
    needed = {i for _, x in repeated for i in x["valid_indices"]}
    with (root/"metadata-v2/metadata.csv").open() as f:
        rows = {i: r for i, r in enumerate(csv.DictReader(f)) if i in needed}
    acquisitions, excluded = [], []
    with h5py.File(waveform, "r") as f:
        for index, entry in repeated:
            byblock = defaultdict(list)
            for i in entry["valid_indices"]:
                r = rows[i]
                assert (r["aSubID"],r["stim_chan"],r["record_chan"]) == (
                    entry["patient"],entry["source"],entry["receiver"])
                byblock[r["block_name"]].append(i)
            if len(byblock)!=2 or any(len(ix)!=1 for ix in byblock.values()):
                excluded.append(dict(index=index, reason="not_two_unique_single_rows_per_block"))
                continue
            blocks = sorted(byblock)
            indices = [byblock[b][0] for b in blocks]
            # HDF5 fancy indices must be sorted; restore lexical block order.
            fetched = f["zccep_clean"][:, sorted(indices)].T
            values = {i: fetched[j] for j,i in enumerate(sorted(indices))}
            assert all(np.isfinite(values[i]).all() for i in indices)
            energies = [np.log1p([np.mean(values[i][a:b].astype(float)**2) for a,b in e.m.b.WINDOWS])
                        for i in indices]
            acquisitions.append(dict(index=index, patient=entry["patient"], source=entry["source"],
                                     receiver=entry["receiver"], blocks=blocks, indices=indices,
                                     first=energies[0].tolist(), second=energies[1].tolist()))
    contrasts, counts = [], []
    for patient in sorted({x["patient"] for x in acquisitions}):
        rr = [x for x in acquisitions if x["patient"]==patient]
        group = {i:j for j, ix in enumerate(data["groups"][patient]) for i in ix}
        # Do not compare a source using different acquisition pairs by receiver.
        identities = {s: {tuple(x["blocks"]) for x in rr if x["source"]==s}
                      for s in {x["source"] for x in rr}}
        consistent = {s for s,v in identities.items() if len(v)==1}
        lookup = {(x["source"],x["receiver"]):x for x in rr if x["source"] in consistent}
        for a,b in itertools.combinations(sorted(consistent), 2):
            common = sorted({r for s,r in lookup if s==a}&{r for s,r in lookup if s==b})
            for receiver in common:
                x,y = lookup[a,receiver],lookup[b,receiver]
                if group[x["index"]]==group[y["index"]]:
                    continue
                assert not data["contacts"][x["index"]]&data["contacts"][y["index"]]
                contrasts.append(dict(patient=patient, sources=[a,b], receiver=receiver,
                                      block_pairs=[x["blocks"],y["blocks"]],
                                      first=(np.array(x["first"])-y["first"]).tolist(),
                                      second=(np.array(x["second"])-y["second"]).tolist()))
        cc = [v for v in contrasts if v["patient"]==patient]
        item = dict(patient=patient, repeated_keys=len(rr), sources=len(identities),
                    acquisition_pair_consistent_sources=len(consistent),
                    contact_disjoint_source_pairs=len({tuple(v["sources"]) for v in cc}),
                    common_receiver_contrasts=len(cc), unique_receivers=len({v["receiver"] for v in cc}))
        if cc:
            a,b = np.array([v["first"] for v in cc]),np.array([v["second"] for v in cc])
            item.update(contrast_repeat_mse=np.mean((a-b)**2,0).tolist(),
                        first_contrast_mean_square=np.mean(a*a,0).tolist(),
                        second_contrast_mean_square=np.mean(b*b,0).tolist(),
                        spearman=[safe_correlation(a[:,w],b[:,w]) for w in range(5)],
                        sign_agreement=[float(np.mean(np.sign(a[:,w])==np.sign(b[:,w]))) for w in range(5)],
                        nonzero_both_counts=((np.abs(a)>1e-12)&(np.abs(b)>1e-12)).sum(0).tolist())
        counts.append(item)
    return dict(status="post_discovery_keyed_block_contrast_diagnostic", patients=counts,
                repeated_keys=acquisitions, contrasts=contrasts, excluded=excluded,
                limitations=["Acquisition blocks, not raw trial halves",
                             "Lexical block order is not verified clinical/session chronology",
                             "Different sources use different block pairs, not simultaneous repeats",
                             "Only covered contact-disjoint source pairs; no population reliability ceiling",
                             "State/drift and supplied normalization may affect differences",
                             "No independent receiver resampling confidence interval"])


def run(root, sealed, output):
    assert not output.exists(), "isolated new output required"
    seal = json.loads((sealed/"final_output_hashes.json").read_text())
    def check():
        for name,h in seal["files"].items():
            assert e.m.digest(sealed/name)==h
    check()
    certified = root/"thalamocortical_exact_budget_v2"
    old = e.protected_hashes(certified)
    data = e.m.load_data(root)
    singles,pairs = e.m.manifests(data)
    assert json.loads((certified/"split_manifest.json").read_text())==json.loads(json.dumps(singles))
    assert json.loads((certified/"pair_manifest.json").read_text())==json.loads(json.dumps(pairs))
    output.mkdir()
    features = e.m.make_features(data["raw"])
    audit, records, selections, traces, diagnostics, cost = [], [], [], [], [], []
    oldtuning = json.loads((sealed/"tuning_audit.json").read_text())
    forced_rff = {}
    for trace in oldtuning:
        if trace["design"]!="original":
            continue
        options = [v for v in trace["candidates"] if v["mode"]=="joint_source" and v["setting"][1] is not None]
        chosen = min(options,key=lambda v:(v["inner_mse"],e.stable((v["mode"],v["setting"]))))
        forced_rff[trace["outer"],trace["budget"],trace["base"]] = chosen["setting"]
    e.m.put(output/"provenance.json",dict(status="post_discovery_exploratory",grid=GRID,
                                         kernel="1+Gaussian(source,receiver)+Gaussian(source)",
                                         source_sha256=e.m.digest(__file__),certified_hashes=old,
                                         sealed_receipt_sha256=e.m.digest(sealed/"final_output_hashes.json"),
                                         primitive_provenance=e.m.provenance(root),
                                         interpretation="exact infinite-feature counterpart, not new model class"))
    (output/"runner_source.py").write_bytes(Path(__file__).read_bytes())
    for outer in sorted(data["groups"]):
        prior_selection=json.loads((sealed/outer/"complete.json").read_text())["selections"]
        chosen = {}
        for budget in (1,2):
            candidates=[v for v in prior_selection if v["design"]=="original" and v["budget"]==budget]
            selected=min(candidates,key=lambda v:(v["selected"]["joint"]["inner_mse"],v["base"]))
            chosen[budget]=(selected["base"],selected["selected"]["joint"]["setting"])
        training=[p for p in sorted(data["groups"]) if p!=outer]
        scores={z:defaultdict(list) for z in (1,2)}
        for inner in [training[k::4] for k in range(4)]:
            priors=e.m.population(data,outer,inner,audit)
            for patient in inner:
                for budget in (1,2):
                    base,nuisance=chosen[budget]
                    contexts=[v for v in e.m.eligible(singles,budget) if v["patient"]==patient]
                    if not contexts:
                        continue
                    errors=defaultdict(list)
                    for v in contexts:
                        predictions=predict_grid(data,priors[base],v,nuisance)
                        truth=data["target"][v["test_indices"]]
                        for setting,pred in predictions.items():
                            errors[setting].append(float(np.mean((truth-pred)**2)))
                    for setting,values in errors.items():
                        scores[budget][setting].append(dict(patient=patient,mse=float(np.mean(values)),
                                                           contexts=len(values)))
        directory=output/outer
        directory.mkdir()
        with np.load(certified/outer/"population_priors.npz") as z:
            priors={base:z[base].copy() for base in ("ridge","extratrees")}
        patient_rows=[]
        for budget in (1,2):
            base,nuisance=chosen[budget]
            def order(s):
                return (np.mean([v["mse"] for v in scores[budget][s]]), 0 if s is None else 1, str(s))
            selected=min(scores[budget],key=order)
            forced=min((s for s in scores[budget] if s is not None),key=order)
            selections.append(dict(patient=outer,budget=budget,base=base,nuisance=nuisance,
                                   selected=selected,forced=forced,inner_patients=len(scores[budget][selected])))
            traces.append(dict(patient=outer,budget=budget,base=base,
                               scores=[dict(setting=s,values=v) for s,v in scores[budget].items()]))
            for task,contexts in (("single",singles),("joint",pairs)):
                for v in [v for v in e.m.eligible(contexts,budget,True) if v["patient"]==outer]:
                    pred={name:predict(data,priors[base],v,nuisance,setting) for name,setting in (
                        ("joint",None),("kernel_policy",selected),("kernel_forced",forced))}
                    pred["population"]=priors[base][v["test_indices"]]
                    pred["rff_forced"]=e.predict(data,priors[base],v,features,"joint_source",
                                                forced_rff[outer,budget,base])
                    test=np.array(v["test_indices"],int)
                    truth=data["target"][test]
                    if task=="joint":
                        a,b=np.array(v["matched_rows"]).T
                        positions={i:j for j,i in enumerate(test)}
                        la,lb=[positions[i] for i in a],[positions[i] for i in b]
                        truth=data["target"][a]-data["target"][b]
                        pred={name:value[la]-value[lb] for name,value in pred.items()}
                        np.testing.assert_allclose(pred["joint"],pred["population"],atol=1e-10)
                        pred["zero"]=np.zeros_like(truth)
                    for name,value in pred.items():
                        patient_rows.append(dict(patient=outer,held=v["held"],budget=budget,task=task,
                                                 model=name,mse=np.mean((truth-value)**2,0).tolist()))
                    np.savez_compressed(directory/f"{task}_{budget}_{'_'.join(map(str,v['held']))}.npz",
                                        test_indices=test,cal_indices=v["cal_indices"],truth=truth,**pred)
                    cost.append(dict(patient=outer,held=v["held"],budget=budget,task=task,
                                     cost=e.costs(data,v),test_rows=len(test),
                                     contrast_rows=len(truth) if task=="joint" else 0))
                    if task=="single" and budget==2:
                        cal=np.array(v["cal_indices"],int)
                        for length in (10.,40.):
                            exact=kernel(data["raw"][cal],data["raw"][cal],length)
                            ff=features["source",length][cal]
                            approx=ff@ff.T
                            diagnostics.append(dict(patient=outer,held=v["held"],length=length,cal_rows=len(cal),
                                relative_frobenius=float(np.linalg.norm(exact-approx)/np.linalg.norm(exact)),
                                rff_rank=int(np.linalg.matrix_rank(ff)),
                                exact_regularized_effective_dimension=float(np.trace(cho_solve(
                                    cho_factor(exact+np.eye(len(cal)),lower=True),exact)))))
        records.extend(patient_rows)
        e.m.put(directory/"complete.json",dict(records=patient_rows,selection=[s for s in selections if s["patient"]==outer]))
        print("KERNEL_OUTER_COMPLETE",outer,flush=True)
    curves=[]
    for task in ("single","joint"):
        for budget in (1,2):
            rr=[v for v in records if v["task"]==task and v["budget"]==budget]
            models={name:e.m.macro([v for v in rr if v["model"]==name],"mse")
                    for name in sorted({v["model"] for v in rr})}
            cc=[v for v in cost if v["task"]==task and v["budget"]==budget]
            assert len(rr)==len(cc)*len(models)
            comparisons={name+"_minus_"+control:e.m.paired_bootstrap(
                models[control]["patient_values"],models[name]["patient_values"])
                for name,control in (("kernel_policy","joint"),("kernel_forced","joint"),
                                     ("kernel_forced","rff_forced"),("joint","population"))}
            curves.append(dict(task=task,budget=budget,models=models,comparisons=comparisons,cost_contexts=cc,
                               denominators=dict(patients=models["joint"]["patients"],contexts=len(cc),
                                                 test_row_uses=sum(v["test_rows"] for v in cc),
                                                 contrast_row_uses=sum(v["contrast_rows"] for v in cc))))
    repeat=repeats(root,data,Path.home()/"ccep-transfer/waveforms.mat")
    e.m.put(output/"repeat_contrast_diagnostic.json",repeat)
    e.m.put(output/"population_audit.json",audit)
    e.m.put(output/"tuning_audit.json",traces)
    e.m.put(output/"context_metrics.json",records)
    e.m.put(output/"kernel_approximation_diagnostics.json",diagnostics)
    e.m.put(output/"report.json",dict(status="completed_post_discovery_kernel_capacity",curves=curves,
                                     selections=selections,population_refits=len(audit),
                                     repeat_patients=repeat["patients"],
                                     limitations=["Exploratory discovery reuse","Same RBF model class, exact rather than 48 features",
                                                  "Training-selected base/nuisance reused, not joint kernel hyperparameter optimization",
                                                  "Original calibration costs, no added observations","No low-rank oracle claims",
                                                  "Repeat blocks not trials; no population ceiling"]))
    assert old==e.protected_hashes(certified)
    check()
    hashes={str(p.relative_to(output)):e.m.digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    e.m.put(output/"output_hashes.json",hashes)
    print("KERNEL_COMPLETE",json.dumps(dict(report_sha256=hashes["report.json"],files=len(hashes))),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"research/artifacts")
    parser.add_argument("--sealed",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.root,args.sealed,args.output)
