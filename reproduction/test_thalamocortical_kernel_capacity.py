"""Synthetic exact-kernel capacity/leakage diagnostics, no clinical oracle."""
import importlib.util
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/"scripts/thalamocortical_kernel_capacity.py").exists():
    ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("capacity",ROOT/"scripts/thalamocortical_kernel_capacity.py")
k=importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)


class Tests(unittest.TestCase):
    def test_kernel_is_infinite_rff_limit_not_new_class(self):
        rng=np.random.default_rng(9)
        raw=rng.normal(size=(20,11))*20
        exact=k.kernel(raw,raw,40.)
        approximations=[]
        for seed in range(150):
            z=np.random.default_rng(seed)
            f=np.sqrt(2/32)*np.cos(raw[:,:6]@(z.normal(size=(6,32))/40)+z.uniform(0,2*np.pi,32))
            s=np.sqrt(2/16)*np.cos(raw[:,:3]@(z.normal(size=(3,16))/40)+z.uniform(0,2*np.pi,16))
            features=np.column_stack([np.ones(len(raw)),f,s])
            approximations.append(features@features.T)
        error=np.linalg.norm(np.mean(approximations,axis=0)-exact)/np.linalg.norm(exact)
        self.assertLess(error,.04)
        np.testing.assert_allclose(np.diag(exact),3.)
        self.assertGreater(np.linalg.eigvalsh(exact).min(),-1e-10)

    def test_finite_feature_dual_equals_original_primal(self):
        rng=np.random.default_rng(3)
        raw=rng.normal(size=(35,11))*30
        f=k.e.m.make_features(raw)["source",10.]
        cal,test=np.arange(20),np.arange(20,35)
        residual=rng.normal(size=(20,5))
        for alpha in (.1,1.,100.):
            primal=f[test]@np.linalg.solve(f[cal].T@f[cal]+alpha*np.eye(f.shape[1]),f[cal].T@residual)
            dual=f[test]@f[cal].T@np.linalg.solve(f[cal]@f[cal].T+alpha*np.eye(len(cal)),residual)
            np.testing.assert_allclose(primal,dual,atol=1e-11)

    def test_exact_kernel_distinct_capacity_and_synthetic_source_pattern(self):
        # Analytic Gaussian source pattern with no access to held-out truth.
        rng=np.random.default_rng(17)
        raw=rng.normal(size=(120,11))*20
        raw[:,3:6]=0
        raw[:,:3]=rng.uniform(-30,30,(120,3))
        y=np.exp(-np.sum(raw[:,:3]**2,axis=1)/(2*10**2))[:,None]
        cal,test=np.arange(85),np.arange(85,120)
        exact=k.exact_residual(raw,y[cal],cal,test,(.1,10.))
        f=k.e.m.make_features(raw)["source",10.]
        rff=f[test]@np.linalg.solve(f[cal].T@f[cal]+.1*np.eye(f.shape[1]),f[cal].T@y[cal])
        oracle=y[test]  # Only a synthetic known-generating-function diagnostic.
        self.assertLess(np.mean((oracle-exact)**2),.2*np.mean(oracle**2))
        self.assertGreater(np.linalg.norm(k.kernel(raw[cal],raw[cal],10.)-f[cal]@f[cal].T),1.)
        self.assertGreater(np.linalg.matrix_rank(k.kernel(raw[cal],raw[cal],10.)),np.linalg.matrix_rank(f[cal]))
        self.assertLess(np.mean((oracle-exact)**2),np.mean((oracle-rff)**2))

    def test_fallback_and_gp_posterior_mean(self):
        raw=np.zeros((4,11))
        y=np.ones((2,5))*2
        cal,test=np.array([0,1]),np.array([2,3])
        np.testing.assert_allclose(k.exact_residual(raw,y,cal,test,(1.,40.)),12/7)
        np.testing.assert_array_equal(k.exact_residual(raw,y,cal,test,None),np.zeros((2,5)))
        np.testing.assert_array_equal(k.exact_residual(raw,np.empty((0,5)),np.array([],int),test,(1.,40.)),
                                      np.zeros((2,5)))

    def test_allowed_observation_leakage_and_common_receiver_cancellation(self):
        entries=[]; contacts=[]
        for g in range(4):
            for r in range(5):
                entries.append(dict(patient="a",source=f"s{g}",receiver=f"r{r}"))
                contacts.append({f"x{g}",f"y{g}"})
        rng=np.random.default_rng(1)
        d=dict(entries=entries,contacts=contacts,patients=np.array(["a"]*20),
               receivers=np.array([x["receiver"] for x in entries]),sources=np.array([x["source"] for x in entries]),
               raw=rng.normal(size=(20,11))*10,target=rng.normal(size=(20,5)))
        d["groups"]=k.e.m.b.components(entries,contacts)
        v=k.e.m.context(d,"a",[0,1],2)
        prior=np.zeros((20,5))
        before=k.predict(d,prior,v,(100.,10.),(.1,10.))
        changed=dict(d); changed["target"]=d["target"].copy()
        changed["target"][v["test_indices"]]=1e9
        np.testing.assert_array_equal(before,k.predict(changed,prior,v,(100.,10.),(.1,10.)))
        joint=k.predict(d,prior,v,(100.,10.),None)
        np.testing.assert_allclose(joint[:5]-joint[5:],0,atol=1e-12)
        damaged=dict(v); damaged["cal_indices"]=v["cal_indices"]+[v["test_indices"][0]]
        with self.assertRaises(AssertionError):
            k.predict(d,prior,damaged,(100.,10.),(.1,10.))

    def test_constant_repeat_contrast_not_fabricated_correlation(self):
        self.assertIsNone(k.safe_correlation(np.zeros(10),np.ones(10)))
        self.assertIsNone(k.safe_correlation(np.array([1,2]),np.array([2,3])))

    def test_keyed_block_source_contrast_not_row_order_pairing(self):
        import h5py
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/"metadata-v2").mkdir()
            rows=[]; entries=[]; contacts=[]; wave=[]
            for s in range(2):
                for r in range(4):
                    indices=[]
                    for block,scale in (("late",1.1),("early",1.)):
                        indices.append(len(rows))
                        rows.append(dict(aSubID="a",stim_chan=f"s{s}",record_chan=f"r{r}",
                                         block_name=f"{block}_{s}"))
                        wave.append(np.ones(2201)*(s+1)*(r+1)*scale)
                    entries.append(dict(patient="a",source=f"s{s}",receiver=f"r{r}",valid_indices=indices))
                    contacts.append({f"x{s}",f"y{s}"})
            with (root/"metadata-v2/metadata.csv").open("w") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader();writer.writerows(rows)
            waveform=root/"wave.mat"
            with h5py.File(waveform,"w") as f:
                f.create_dataset("zccep_clean",data=np.array(wave).T)
            data=dict(entries=entries,contacts=contacts)
            data["groups"]=k.e.m.b.components(entries,contacts)
            result=k.repeats(root,data,waveform)
            self.assertEqual(result["patients"][0]["contact_disjoint_source_pairs"],1)
            self.assertEqual(result["patients"][0]["common_receiver_contrasts"],4)
            self.assertEqual(result["patients"][0]["sign_agreement"],[1.]*5)
            self.assertTrue(all(x["blocks"][0].startswith("early") for x in result["repeated_keys"]))
            # Identical physical component eliminates an invalid independent-source contrast.
            data["contacts"]=[{"x","y"} for _ in entries]
            data["groups"]=k.e.m.b.components(entries,data["contacts"])
            result=k.repeats(root,data,waveform)
            self.assertEqual(result["patients"][0]["common_receiver_contrasts"],0)
            self.assertNotIn("spearman",result["patients"][0])


if __name__=="__main__":
    unittest.main(verbosity=2)
