"""Reconstruct all exact-kernel outputs and protect earlier sealed results."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import thalamocortical_kernel_capacity as k


def verify(root,sealed,output):
    receipt=json.loads((output/"provenance.json").read_text())
    for name,h in json.loads((output/"output_hashes.json").read_text()).items():
        assert k.e.m.digest(output/name)==h
    for name,h in receipt["certified_hashes"].items():
        assert k.e.m.digest(name)==h
    assert k.e.m.digest(sealed/"final_output_hashes.json")==receipt["sealed_receipt_sha256"]
    for name,h in json.loads((sealed/"final_output_hashes.json").read_text())["files"].items():
        assert k.e.m.digest(sealed/name)==h
    data=k.e.m.load_data(root)
    singles,pairs=k.e.m.manifests(data)
    contexts={(task,v["patient"],tuple(v["held"]),v["budget"]):v
              for task,rows in (("single",singles),("joint",pairs)) for v in rows}
    report=json.loads((output/"report.json").read_text())
    selections={(v["patient"],v["budget"]):v for v in report["selections"]}
    tuning=json.loads((output/"tuning_audit.json").read_text())
    for trace in tuning:
        s=selections[trace["patient"],trace["budget"]]
        def order(v):
            return (np.mean([r["mse"] for r in v["values"]]),0 if v["setting"] is None else 1,str(v["setting"]))
        # JSON list vs tuple stringify differs only punctuation, no score ties
        # except no-adaptation, which explicitly wins.
        winner=min(trace["scores"],key=order)
        assert winner["setting"]==s["selected"]
        assert trace["patient"] not in {r["patient"] for v in trace["scores"] for r in v["values"]}
    audit=json.loads((output/"population_audit.json").read_text())
    assert len(audit)==100
    for fold in audit:
        assert not set(data["patients"][fold["fit_indices"]])&{fold["outer"],*fold["inner"]}
    metrics=json.loads((output/"context_metrics.json").read_text())
    records={}
    for row in metrics:
        key=(row["task"],row["patient"],tuple(row["held"]),row["budget"])
        assert row["model"] not in records.setdefault(key,{})
        records[key][row["model"]]=row
    forced={}
    for trace in json.loads((sealed/"tuning_audit.json").read_text()):
        if trace["design"]!="original":
            continue
        candidates=[v for v in trace["candidates"] if v["mode"]=="joint_source" and v["setting"][1] is not None]
        best=min(candidates,key=lambda v:(v["inner_mse"],k.e.stable((v["mode"],v["setting"]))))
        forced[trace["outer"],trace["budget"],trace["base"]]=best["setting"]
    features=k.e.m.make_features(data["raw"])
    count=0
    for key,models in records.items():
        task,patient,held,budget=key
        v=contexts[key]
        selection=selections[patient,budget]
        base=selection["base"]
        nuisance=selection["nuisance"]
        with np.load(root/"thalamocortical_exact_budget_v2"/patient/"population_priors.npz") as z:
            prior=z[base]
            predicted={name:k.predict(data,prior,v,nuisance,setting) for name,setting in (
                ("joint",None),("kernel_policy",selection["selected"]),("kernel_forced",selection["forced"]))}
            predicted["population"]=prior[v["test_indices"]]
            predicted["rff_forced"]=k.e.predict(data,prior,v,features,"joint_source",forced[patient,budget,base])
        truth=data["target"][v["test_indices"]]
        if task=="joint":
            a,b=np.array(v["matched_rows"]).T
            positions={i:j for j,i in enumerate(v["test_indices"])}
            truth=data["target"][a]-data["target"][b]
            predicted={name:val[[positions[i] for i in a]]-val[[positions[i] for i in b]]
                       for name,val in predicted.items()}
            predicted["zero"]=np.zeros_like(truth)
        path=output/patient/f"{task}_{budget}_{'_'.join(map(str,held))}.npz"
        with np.load(path) as z:
            assert z["cal_indices"].tolist()==v["cal_indices"]
            assert z["test_indices"].tolist()==v["test_indices"]
            np.testing.assert_array_equal(z["truth"],truth)
            for name,row in models.items():
                np.testing.assert_allclose(z[name],predicted[name],atol=1e-11)
                np.testing.assert_allclose(row["mse"],np.mean((truth-predicted[name])**2,0),atol=1e-11)
                count+=1
    compact=[]
    for curve in report["curves"]:
        item={key:curve[key] for key in ("task","budget","denominators","comparisons")}
        item["models"]={name:v["mean"] for name,v in curve["models"].items()}
        cost=curve["cost_contexts"]
        item["cost_totals"]={field:sum(v["cost"][field] for v in cost) for field in (
            "sources","mean_waveform_rows","receivers","covered_test_receivers")}
        item["cost_totals"]["pulse_counts"]=None
        compact.append(item)
    diagnostic=json.loads((output/"kernel_approximation_diagnostics.json").read_text())
    approx={str(length):{field:dict(min=float(min(v[field] for v in diagnostic if v["length"]==length)),
                                   median=float(np.median([v[field] for v in diagnostic if v["length"]==length])),
                                   max=float(max(v[field] for v in diagnostic if v["length"]==length)))
                          for field in ("relative_frobenius","rff_rank","exact_regularized_effective_dimension")}
            for length in (10.,40.)}
    result=dict(status="verified_post_discovery_exact_kernel",prediction_count=count,
                protected_outputs_unchanged=True,population_fits=100,
                curves=compact,selections=report["selections"],kernel_approximation=approx,
                repeat_patients=report["repeat_patients"])
    k.e.m.put(output/"verification_summary.json",result)
    (output/"verifier_source.py").write_bytes(Path(__file__).read_bytes())
    hashes={str(p.relative_to(output)):k.e.m.digest(p) for p in sorted(output.rglob("*"))
            if p.is_file() and p.name!="final_output_hashes.json"}
    k.e.m.put(output/"final_output_hashes.json",hashes)
    print(json.dumps(dict(verified_predictions=count,summary_sha256=k.e.m.digest(output/"verification_summary.json"),
                          final_seal_sha256=k.e.m.digest(output/"final_output_hashes.json"))),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path.home()/"research/artifacts")
    parser.add_argument("--sealed",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    verify(args.root,args.sealed,args.output)
