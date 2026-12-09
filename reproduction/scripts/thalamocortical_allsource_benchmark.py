"""All-contact-component nested DISCOVERY benchmark; CPU only."""
import csv, json, hashlib, itertools, time, platform
from pathlib import Path
from collections import defaultdict
import numpy as np
import sklearn
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, OneHotEncoder

WINDOWS=[(220,300),(300,450),(450,700),(700,1200),(1200,2201)]
MODES=("patient","receiver","spatial","source")
SETTINGS={m:[(a,l) for a in (1.,10.,100.) for l in ((40.,) if m in MODES[:2] else (10.,40.))] for m in MODES}
SEED=20261203

def components(entries,contacts):
    out={}
    for p in sorted({e["patient"] for e in entries}):
        parent={}
        def root(c):
            parent.setdefault(c,c)
            if parent[c]!=c: parent[c]=root(parent[c])
            return parent[c]
        ix=[i for i,e in enumerate(entries) if e["patient"]==p]
        for i in ix:
            cc=sorted(contacts[i])
            for c in cc[1:]: parent[root(c)]=root(cc[0])
        gg=defaultdict(list)
        for i in ix: gg[root(sorted(contacts[i])[0])].append(i)
        out[p]=sorted([np.array(g,int) for g in gg.values()],key=lambda g:tuple(sorted(set().union(*(contacts[i] for i in g)))))
    return out

def split(groups,held,budget,contacts):
    test=np.concatenate([groups[j] for j in sorted(held)])
    tc=set().union(*(contacts[i] for i in test))
    candidates=[]
    for j,g in enumerate(groups):
        cc=set().union(*(contacts[i] for i in g))
        if j not in held and not cc&tc:
            candidates.append((hashlib.sha256("|".join(sorted(cc)).encode()).hexdigest(),j))
    chosen=[j for _,j in sorted(candidates)[:budget]]
    cal=np.concatenate([groups[j] for j in chosen]) if chosen else np.array([],int)
    assert not set(cal)&set(test)
    assert not set().union(*(contacts[i] for i in cal))&tc
    return test,cal,chosen

def train_indices(patients,excluded):
    ix=np.flatnonzero(~np.isin(patients,list(excluded)))
    assert len(ix) and not set(patients[ix])&set(excluded)
    return ix

def receiver_fit(residual,cal,test,receivers,alpha):
    keys=sorted(set(receivers[cal]))
    n=np.array([sum(receivers[cal]==k) for k in keys])
    s=np.array([residual[receivers[cal]==k].sum(0) for k in keys])
    offset=(residual.sum(0)-(n[:,None]*s/(n[:,None]+alpha)).sum(0))/(len(cal)+alpha-sum(n*n/(n+alpha)))
    lookup=dict(zip(keys,(s-n[:,None]*offset)/(n[:,None]+alpha)))
    return offset+np.array([lookup.get(k,np.zeros(residual.shape[1])) for k in receivers[test]])

def adapt(prior,target,cal,test,receivers,mode,setting,features):
    if not len(cal): return prior[test].copy()
    alpha,length=setting
    r=target[cal]-prior[cal]
    if mode=="patient": correction=r.sum(0)/(len(cal)+alpha)
    elif mode=="receiver": correction=receiver_fit(r,cal,test,receivers,alpha)
    else:
        base=0.
        if mode=="source":
            base=receiver_fit(r,cal,test,receivers,alpha)
            r=r-receiver_fit(r,cal,cal,receivers,alpha)
        f=features[mode,length]; fc=f[cal]
        correction=base+f[test]@np.linalg.solve(fc.T@fc+alpha*np.eye(fc.shape[1]),fc.T@r)
    return prior[test]+correction

def mean(v):
    v=[x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None

def ranks(y,pred,labels,minimum):
    vv=[[] for _ in range(5)]
    for k in sorted(set(labels)):
        ix=np.flatnonzero(labels==k)
        for w in range(5):
            v=None
            if len(ix)>=minimum and np.ptp(y[ix,w])>1e-12 and np.ptp(pred[ix,w])>1e-12:
                v=float(spearmanr(y[ix,w],pred[ix,w]).statistic)
            vv[w].append(v)
    return [mean(v) for v in vv]

def write(path,value):
    tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(value,allow_nan=False,indent=2)); tmp.replace(path)

def main():
    root=Path.home()/"research/artifacts"
    out=root/"thalamocortical_allsource_v1"; out.mkdir(exist_ok=False)
    start=time.time()
    entries=json.loads((root/"waveform-pilot-v1/entries.json").read_text())
    needed={i for e in entries for i in e["indices"]}
    with (root/"metadata-v2/metadata.csv").open() as f:
        rows={i:r for i,r in enumerate(csv.DictReader(f)) if i in needed}
    contacts=[]; raw=[]
    for e in entries:
        rr=[rows[i] for i in e["indices"]]
        for r in rr:
            assert (r["aSubID"],r["stim_chan"],r["record_chan"])==(e["patient"],e["source"],e["receiver"])
            assert r["sc1"].strip() and r["sc2"].strip()
        contacts.append(set().union(*({r["sc1"].strip(),r["sc2"].strip()} for r in rr)))
        r=rows[e["valid_indices"][0]]
        xyz=np.array([float(r[f"{d}_coord_{i}"]) for d in ("MNIout","MNIin") for i in (1,2,3)])
        raw.append(np.r_[xyz,xyz[3:]-xyz[:3],float(r["eudDist"]),np.log1p(float(r["eudDist"]))])
    raw=np.array(raw); assert np.isfinite(raw).all(); del rows
    waveform=np.load(root/"waveform-pilot-v1/targets.npy",mmap_mode="r")
    assert waveform.shape==(len(entries),2201)
    target=np.log1p(np.column_stack([np.mean(waveform[:,a:b].astype(float)**2,1) for a,b in WINDOWS]))
    assert np.isfinite(target).all()
    patients=np.array([e["patient"] for e in entries]); receivers=np.array([e["receiver"] for e in entries])
    sources=np.array([e["source"] for e in entries]); cats=np.array([e["anatomy"] for e in entries])
    groups=components(entries,contacts); folds={}; audit=[]
    for p,gg in groups.items():
        for j in range(len(gg)):
            for budget in (0,1,2):
                test,cal,chosen=split(gg,{j},budget,contacts); folds[p,j,budget]=(test,cal)
                audit.append(dict(patient=p,component=j,budget=budget,actual_budget=len(chosen),chosen=chosen,test_rows=len(test),cal_rows=len(cal),
                    test_contacts=sorted(set().union(*(contacts[i] for i in test))),cal_contacts=sorted(set().union(*(contacts[i] for i in cal)))))
    write(out/"split_audit.json",audit)
    features={}
    for m in MODES[2:]:
        for l in (10.,40.):
            rng=np.random.default_rng(SEED); z=raw[:,3:6] if m=="spatial" else raw[:,:6]
            f=np.sqrt(2/32)*np.cos(z@(rng.normal(size=(z.shape[1],32))/l)+rng.uniform(0,2*np.pi,32))
            if m=="source": f=np.column_stack([f,np.sqrt(2/16)*np.cos(raw[:,:3]@(rng.normal(size=(3,16))/l)+rng.uniform(0,2*np.pi,16))])
            features[m,l]=np.column_stack([np.ones(len(raw)),f])
    popaudit=[]
    def population(excluded,outer,inner):
        ix=train_indices(patients,excluded)
        popaudit.append(dict(outer=outer,inner=inner,training=sorted(set(patients[ix]))))
        scale=StandardScaler().fit(raw[ix]); enc=OneHotEncoder(handle_unknown="ignore",sparse_output=False).fit(cats[ix])
        x=np.column_stack([scale.transform(raw),enc.transform(cats)])
        ridge=Ridge(alpha=100).fit(x[ix],target[ix]).predict(x)
        et=ExtraTreesRegressor(n_estimators=96,max_depth=24,min_samples_leaf=5,max_features=1.,random_state=SEED,n_jobs=4)
        return dict(ridge=ridge,extratrees=et.fit(x[ix],target[ix]).predict(x))
    results=[]; pair_results=[]; selections=[]; pair_audit=[]
    for outer in sorted(groups):
        training=[p for p in sorted(groups) if p!=outer]; scores=defaultdict(list)
        for innergroup in [training[k::4] for k in range(4)]:
            priors=population({outer,*innergroup},outer,innergroup)
            for inner in innergroup:
                for b in (1,2):
                    cs=defaultdict(list)
                    for j in range(len(groups[inner])):
                        test,cal=folds[inner,j,b]
                        if not len(cal): continue
                        for base,prior in priors.items():
                            for m in MODES:
                                for s in SETTINGS[m]:
                                    pred=adapt(prior,target,cal,test,receivers,m,s,features)
                                    cs[base,m,s].append(float(np.mean((target[test]-pred)**2)))
                    for key,v in cs.items(): scores[b,*key].append(float(np.mean(v)))
        chosen={}
        for b in (1,2):
            for base in ("ridge","extratrees"):
                for m in MODES:
                    ss=[s for s in SETTINGS[m] if scores[b,base,m,s]]; assert ss
                    s=min(ss,key=lambda s:np.mean(scores[b,base,m,s])); chosen[b,base,m]=s
                    selections.append(dict(outer=outer,budget=b,base=base,mode=m,setting=s,inner_mse=float(np.mean(scores[b,base,m,s]))))
        priors=population({outer},outer,[])
        def predictions(test,cal,b):
            pp={base:prior[test] for base,prior in priors.items()}
            for base,prior in priors.items():
                for m in MODES: pp[base+"+"+m]=adapt(prior,target,cal,test,receivers,m,chosen[b or 1,base,m],features)
            return pp
        for b in (0,1,2):
            accum=defaultdict(list); errors=defaultdict(list)
            for j in range(len(groups[outer])):
                test,cal=folds[outer,j,b]
                for model,pred in predictions(test,cal,b).items():
                    accum[model].append((test,pred)); errors[model].append(np.mean((target[test]-pred)**2,0))
            for model,blocks in accum.items():
                ix=np.concatenate([t for t,_ in blocks]); pred=np.concatenate([p for _,p in blocks])
                np.savez_compressed(out/f"{outer}_{b}_{model}.npz",indices=ix,prediction=pred)
                results.append(dict(patient=outer,budget=b,model=model,mse=np.mean(errors[model],0).tolist(),
                                    component_mse=[v.tolist() for v in errors[model]],
                                    within_source=ranks(target[ix],pred,sources[ix],5)))
            ps=defaultdict(list); pe=defaultdict(list); eligible=0
            for j,k in itertools.combinations(range(len(groups[outer])),2):
                test,cal,selected=split(groups[outer],{j,k},b,contacts)
                if len(selected)<b: continue
                matched=[(a,c) for a in groups[outer][j] for c in groups[outer][k] if receivers[a]==receivers[c]]
                if not matched: continue
                pair_audit.append(dict(patient=outer,budget=b,held=[j,k],chosen=selected,matched=len(matched),
                    test_contacts=sorted(set().union(*(contacts[i] for i in test))),
                    cal_contacts=sorted(set().union(*(contacts[i] for i in cal)))))
                eligible+=1; a,c=np.array(matched).T; lookup={i:pos for pos,i in enumerate(test)}
                la=[lookup[i] for i in a]; lc=[lookup[i] for i in c]; truth=target[a]-target[c]
                for model,pred in predictions(test,cal,b).items():
                    delta=pred[la]-pred[lc]
                    correct=np.where(np.abs(delta)<1e-12,.5,(np.sign(truth)==np.sign(delta)).astype(float))
                    ps[model].append([mean(correct[np.abs(truth[:,w])>1e-12,w].tolist()) for w in range(5)])
                    pe[model].append(np.mean((truth-delta)**2,0))
            for model,v in ps.items():
                pair_results.append(dict(patient=outer,budget=b,model=model,component_pairs=eligible,
                    contrast_accuracy=[mean([r[w] for r in v]) for w in range(5)],contrast_mse=np.mean(pe[model],0).tolist()))
        write(out/"checkpoint.json",dict(results=results,pairs=pair_results,selections=selections,population_audit=popaudit))
        print("OUTER_COMPLETE",outer,round(time.time()-start),flush=True)
    summary=[]
    for b in (0,1,2):
        for model in sorted({r["model"] for r in results}):
            rr=[r for r in results if r["budget"]==b and r["model"]==model]
            pp=[r for r in pair_results if r["budget"]==b and r["model"]==model]
            summary.append(dict(budget=b,model=model,patients=len(rr),mse=np.mean([r["mse"] for r in rr],0).tolist(),
                within_source=[mean([r["within_source"][w] for r in rr]) for w in range(5)],
                paired_patients=len(pp),contrast_accuracy=[mean([r["contrast_accuracy"][w] for r in pp]) for w in range(5)],
                contrast_mse=np.mean([r["contrast_mse"] for r in pp],0).tolist() if pp else None))
    write(out/"pair_audit.json",pair_audit)
    write(out/"report.json",dict(status="completed_discovery",windows=WINDOWS,summary=summary,results=results,pairs=pair_results,
        selections=selections,population_audit=popaudit,components={p:len(g) for p,g in groups.items()},runtime_seconds=time.time()-start,
        versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),seed=SEED,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        features=["source/receiver MNI xyz","relative xyz","distance","log1p distance","source/receiver anatomy"],
        limitations=["Adaptively reused discovery cohort, not confirmation.","Averaged-waveform energy; timing/normalization unresolved.",
        "Single-component budgets cap available components; pair contrasts require full budget and common calibration.",
        "Receiver overlap permitted; common-context contrasts cancel exact patient/receiver offsets.",
        "Fixed Ridge100/ExtraTrees96 leaf5 depth24; seeded RFF approximation. Adaptation tuned in four training-patient folds on component/patient macro MSE.",
        "No author activation/test outcomes as features. Pair eligibility changes cohort with budget. No independent rank tuning."]))
    print("ALLSOURCE_COMPLETE",flush=True)

if __name__=="__main__": main()
