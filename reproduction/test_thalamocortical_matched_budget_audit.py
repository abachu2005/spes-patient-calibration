"""Ten publication-contract regressions; no research data required."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

PATH = Path(__file__).resolve().parents[1]/"scripts/thalamocortical_matched_budget_audit.py"
if not PATH.exists():  # Standalone test upload in ~/research on the VM.
    PATH = Path(__file__).resolve().parent/"scripts/thalamocortical_matched_budget_audit.py"
spec = importlib.util.spec_from_file_location("matched",PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture():
    rng=np.random.default_rng(8)
    entries=[]; contacts=[]
    for p,n in (("a",2),("b",3),("c",4),("d",4),("e",4),("f",4)):
        for j in range(n):
            for r in range(6):
                entries.append(dict(patient=p,source=f"s{j}",receiver=f"r{r}"))
                contacts.append({f"x{j}",f"y{j}"})
    size=len(entries)
    raw=rng.normal(size=(size,11))
    data=dict(entries=entries,contacts=contacts,raw=raw,
              patients=np.array([e["patient"] for e in entries]),
              receivers=np.array([e["receiver"] for e in entries]),
              sources=np.array([e["source"] for e in entries]),
              cats=np.array([["x","y"] for e in entries]),
              target=rng.normal(size=(size,5)))
    data["groups"]=m.b.components(entries,contacts)
    return data


class Tests(unittest.TestCase):
    def setUp(self):
        self.d=fixture()
        self.s,self.p=m.manifests(self.d)

    def test_01_actual_budget_never_relabelled(self):
        two=m.eligible(self.s,2)
        self.assertNotIn("a",{v["patient"] for v in two})
        self.assertEqual(sum(v["patient"]=="b" for v in two),3)
        capped=[v for v in self.s if v["budget"]==2 and v["actual_budget"]==1]
        self.assertEqual(len(capped),2)
        self.assertTrue(all(v["budget"]==1 for v in m.eligible(self.s,1)))

    def test_02_single_matching_and_macro_weights(self):
        keys=[{m.key(v) for v in m.eligible(self.s,z,True)} for z in m.BUDGETS]
        self.assertEqual(keys[0],keys[1]); self.assertEqual(keys[1],keys[2])
        result=m.macro([dict(patient="a",mse=[0]*5),
                        *[dict(patient="b",mse=[10]*5) for _ in range(4)]],"mse")
        self.assertEqual(result["mean"],[5]*5)

    def test_03_pair_matching_and_truth_cohorts(self):
        keys=[{m.key(v) for v in m.eligible(self.p,z,True)} for z in m.BUDGETS]
        self.assertEqual(keys[0],keys[1]); self.assertEqual(keys[1],keys[2])
        lookup={(m.key(v),v["budget"]):v for v in self.p}
        for k in keys[0]:
            self.assertEqual(lookup[k,0]["matched_rows"],lookup[k,2]["matched_rows"])
        truth=np.array([[0,1,1,1,1],[0,-1,-1,-1,-1]],float)
        a=m.contrast_metrics(truth,truth,np.array(["r","r"]))
        c=m.contrast_metrics(truth,-truth,np.array(["r","r"]))
        self.assertEqual(a["valid_counts"],c["valid_counts"])
        self.assertIsNone(a["accuracy"][0])

    def test_04_metadata_reconstruction_and_transitivity(self):
        m.verify_manifests(self.d,self.s,self.p)
        damaged=[dict(v) for v in self.s]
        damaged[0]["chosen"]=[999]
        with self.assertRaises(AssertionError): m.verify_manifests(self.d,damaged,self.p)
        entries=[dict(patient="a")]*3+[dict(patient="b")]
        cc=[{"x","y"},{"y","z"},{"z","w"},{"x","y"}]
        g=m.b.components(entries,cc)
        self.assertEqual(len(g["a"]),1); self.assertEqual(len(g["b"]),1)

    def test_05_joint_outcomes_and_outer_selection_blind(self):
        rng=np.random.default_rng(1)
        priors={k:rng.normal(size=self.d["target"].shape) for k in ("ridge","extratrees")}
        features=m.make_features(self.d["raw"])
        v=next(x for x in self.p if x["patient"]=="c" and x["budget"]==2)
        changed=self.d["target"].copy(); changed[v["test_indices"]]=1e9
        for candidate in m.candidates():
            np.testing.assert_allclose(m.predict(priors,self.d["target"],v,self.d["receivers"],features,candidate),
                                       m.predict(priors,changed,v,self.d["receivers"],features,candidate))
        before=m.inner_scores(self.d,priors,"b",self.s,features)
        d=dict(self.d); d["target"]=self.d["target"].copy()
        d["target"][self.d["patients"]=="a"]=1e9
        self.assertEqual(before,m.inner_scores(d,priors,"b",self.s,features))
        # Exact-two validation excludes the two-component patient entirely.
        self.assertFalse(any(z==2 for z,c in m.inner_scores(self.d,priors,"a",self.s,features)))

    def test_06_offsets_cancel_all_alpha_and_receiver_coverage(self):
        rng=np.random.default_rng(5)
        prior=rng.normal(size=(6,5)); target=rng.normal(size=(6,5))
        for rec in (np.array(["r","s","r","r","r","q"]),
                    np.array(["s","s","s","r","r","q"])):
            for alpha in (1.,10.,100.):
                for mode in ("patient","receiver"):
                    pred=m.b.adapt(prior,target,np.array([0,1,2]),np.array([3,4]),
                                   rec,mode,(alpha,40.),{})
                    np.testing.assert_allclose(pred[0]-pred[1],prior[3]-prior[4],atol=1e-12)

    def test_07_population_scaler_encoder_exclusions(self):
        audit=[]
        before=m.population(self.d,"a",["b"],audit,trees=2)
        fold=audit[0]
        self.assertEqual(fold["fit_indices"],fold["scaler_fit_indices"])
        self.assertEqual(fold["fit_indices"],fold["encoder_fit_indices"])
        self.assertFalse(set(self.d["patients"][fold["fit_indices"]])&{"a","b"})
        changed=dict(self.d); changed["target"]=self.d["target"].copy()
        changed["target"][np.isin(self.d["patients"],["a","b"])]=1e9
        after=m.population(changed,"a",["b"],[],trees=2)
        for k in before: np.testing.assert_array_equal(before[k],after[k])

    def test_08_selection_population_candidate_rank_and_bootstrap(self):
        scores={}
        for z in m.BUDGETS:
            for c in m.candidates(): scores[z,c]=[0. if c[1]=="population" else 10.]
        selections=m.select(scores,"a")
        control,source=m.selected_models(selections,2)
        self.assertIn(control,("ridge","extratrees")); self.assertIn("+source",source)
        self.assertEqual(m.paired_bootstrap({"a":[1.]},{"a":[2.]})["source_minus_control"],[1.])
        with self.assertRaises(AssertionError): m.paired_bootstrap({"a":[1.]},{"b":[2.]})
        ix=self.d["groups"]["a"][0]
        rank=m.paired_rank(self.d,ix,self.d["target"][ix],np.zeros((len(ix),5)))
        self.assertEqual(rank["valid_sources"],[0]*5)

    def test_09_incomplete_final_verification_fails_not_skips(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(AssertionError):
                m.verify_completed(self.d,self.s,self.p,[],Path(td))

    def test_10_source_hash_and_complete_pair_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"source"; p.write_text("a"); before=m.digest(p)
            p.write_text("b"); self.assertNotEqual(before,m.digest(p))
            scores={}
            for z in m.BUDGETS:
                for c in m.candidates(): scores[z,c]=[1.]
            selections=m.select(scores,"c")
            priors={base:np.zeros_like(self.d["target"]) for base in ("ridge","extratrees")}
            directory=Path(td)/"c"
            result=m.evaluate_outer(self.d,"c",selections,priors,m.make_features(self.d["raw"]),
                                    self.s,self.p,directory)
            self.assertFalse((directory/"complete.json").exists())
            self.assertEqual(len(result["pair_metrics"]),
                             sum(v["patient"]=="c" for v in self.p)*10)
            for v in [x for x in self.p if x["patient"]=="c"]:
                j,k=v["held"]
                with np.load(directory/f"pair_{v['budget']}_{j}_{k}.npz") as z:
                    self.assertEqual(z["matched_rows"].tolist(),[list(r) for r in v["matched_rows"]])
                    self.assertIn("ridge+source",z.files)

    def test_11_complete_workflow_summary_and_resume_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td); completed=[]
            scores={(z,c):[1.] for z in m.BUDGETS for c in m.candidates()}
            priors={base:np.zeros_like(self.d["target"]) for base in ("ridge","extratrees")}
            features=m.make_features(self.d["raw"])
            for outer in self.d["groups"]:
                selections=m.select(scores,outer)
                result=m.evaluate_outer(self.d,outer,selections,priors,features,self.s,self.p,output/outer)
                training=[p for p in self.d["groups"] if p!=outer]
                audit=[]
                for inner in [training[k::4] for k in range(4)]+[[]]:
                    m.population(self.d,outer,inner,audit,trees=2)
                m.put(output/outer/"population_audit.json",audit)
                m.put(output/outer/"complete.json",result)
                completed.append(result)
            verified=m.verify_completed(self.d,self.s,self.p,completed,output)
            self.assertEqual(verified["actual_data_verification"],"passed_no_skip")
            summary=m.summarize(self.d,self.s,self.p,completed,output)
            self.assertEqual(len(summary),12)
            # JSON serialization is strict; no NaN/null arithmetic leaks.
            m.put(output/"summary.json",summary)
            self.assertTrue(all(v["control"]["patients"]==v["source"]["patients"] for v in summary))
            for name in ("waveform-pilot-v1/entries.json","metadata-v2/metadata.csv",
                         "waveform-pilot-v1/targets.npy"):
                p=output/name; p.parent.mkdir(exist_ok=True); p.write_bytes(b"fixture")
            receipt=m.provenance(output)
            m.put(output/"provenance.json",receipt)
            import json
            self.assertEqual(json.loads((output/"provenance.json").read_text()),receipt)
            (output/"waveform-pilot-v1/targets.npy").write_bytes(b"changed")
            self.assertNotEqual(m.provenance(output),receipt)


if __name__=="__main__":
    unittest.main(verbosity=2)
