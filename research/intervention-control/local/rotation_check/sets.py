"""Post hoc E19 reachable-set comparison. Uses the same solver as the E17 audit."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"limit_check"))
from ellipses import np, compare, transpose, roots, norm

ROOT=HERE.parents[3]/"gram-vla-toy/runs/intervention_control/E19"
HEADS=("R0","R45","R90","U0")
PAIRS=(("R90","R45"),("R0","R90"),("U0","R90"),("U0","R0"))


def save(name,rows):
    with (HERE/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def extract():
    matrices={}
    inputs=[]
    for i in range(12):
        split=1901+i
        for seed in (441+2*i,442+2*i):
            for head in HEADS:
                source=ROOT/f"d{split}_s{seed}"/head/"E14.npz"
                with np.load(source) as data:
                    K,h,truth,idx=(data["s_"+k] for k in ("K","length","truth","ids"))
                matrices[split,seed,head]=K
                B=K@transpose(K)
                u=truth/norm(truth)[:,None]
                assert np.all(np.linalg.det(B)>0)
                for n in range(64):
                    inputs.append(dict(split=split,seed=seed,head=head,scene=int(idx[n]),
                                       ux=u[n,0],uy=u[n,1],h=h[n],xx=B[n,0,0],xy=B[n,0,1],yy=B[n,1,1]))
    assert len(inputs)==6144
    save("set_inputs.csv",inputs)
    return matrices


def parameters(rows):
    ux,uy,h,xx,xy,yy=np.array([[float(r[k]) for k in ("ux","uy","h","xx","xy","yy")] for r in rows]).T
    return np.column_stack((ux,uy)),h,np.stack((xx,xy,xy,yy),axis=1).reshape(-1,2,2)


def aggregate(pairs):
    groups=defaultdict(list)
    keys=("all_forward","all_reverse","nested_Q","nested_C","actual_forward","actual_reverse",
          "area_smaller","med_low","med_actual","med_high","area_med","area_log_mean")
    counts=keys[:7]
    for r in pairs:
        groups[r["budget"],r["contrast"],r["split"]].append(r)
    splits=[]
    for (budget,contrast,split),items in groups.items():
        assert len(items)==2
        values={k:median(r[k] for r in items)/(64 if k in counts else 1.) for k in keys}
        splits.append(dict(split=split,budget=budget,contrast=contrast,**values))
    results=[]
    for budget in ("abs2","rel05"):
        for a,b in PAIRS:
            contrast=a+"/"+b
            sample=[r for r in splits if r["budget"]==budget and r["contrast"]==contrast]
            raw=[r for r in pairs if r["budget"]==budget and r["contrast"]==contrast]
            assert len(sample)==12 and len(raw)==24
            total={k+"_total":sum(r[k] for r in raw) for k in counts}
            results.append(dict(budget=budget,contrast=contrast,**total,
                                **{k:median(r[k] for r in sample) for k in keys}))
    return splits,results


def run(refresh):
    K=extract() if refresh else None
    rows=defaultdict(list)
    with (HERE/"set_inputs.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            rows[int(r["split"]),int(r["seed"]),r["head"]].append(r)
    assert len(rows)==96
    pairs=[]
    for split,seed in sorted({k[:2] for k in rows}):
        for a,b in PAIRS:
            ra,rb=rows[split,seed,a],rows[split,seed,b]
            assert len(ra)==len(rb)==64 and [r["scene"] for r in ra]==[r["scene"] for r in rb]
            ua,ha,Ma=parameters(ra)
            ub,hb,Mb=parameters(rb)
            np.testing.assert_array_equal(ua,ub)
            base=np.sqrt(np.linalg.det(Ma)/np.linalg.det(Mb))
            for budget in ("abs2","rel05"):
                sa,sb=(.05*ha,.05*hb) if budget=="rel05" else (np.full_like(ha,2.),np.full_like(hb,2.))
                A=Ma*sa[:,None,None]**2
                B=Mb*sb[:,None,None]**2
                ops=None if not refresh else (K[split,seed,b]*sb[:,None,None],K[split,seed,a]*sa[:,None,None])
                values,_=compare(B,A,ua,ops)
                area=np.sqrt(np.linalg.det(A)/np.linalg.det(B))
                np.testing.assert_allclose(area,base*(sa/sb)**2,rtol=1.e-11,atol=1.e-12)
                np.testing.assert_allclose(area,np.sqrt(roots(B,A).prod(-1)),rtol=1.e-11,atol=1.e-12)
                pairs.append(dict(split=split,seed=seed,budget=budget,contrast=a+"/"+b,**values,
                                  area_smaller=int((area<1.).sum()),area_med=float(np.median(area)),
                                  area_log_mean=float(np.log(area).mean())))
    assert len(pairs)==192
    splits,summary=aggregate(pairs)
    for name,values in (("set_pairs.csv",pairs),("set_splits.csv",splits),("set_summary.csv",summary)):
        if refresh:
            save(name,values)
        else:
            with (HERE/name).open() as f:
                saved=list(csv.DictReader(f))
            assert len(saved)==len(values)
            for x,y in zip(values,saved):
                for k,v in x.items():
                    if isinstance(v,str):
                        assert v==y[k]
                    else:
                        assert abs(v-float(y[k]))<1.e-9
    for key in ("extremum_error","direction_error","grid_error"):
        print(key,max(r[key] for r in pairs))
    for r in summary:
        print(r["budget"],r["contrast"],r["all_forward_total"],r["all_reverse_total"],
              "median cost ratio",r["med_actual"],"area ratio",r["area_med"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--refresh",action="store_true",help="Regenerate from E19 archives.")
    run(parser.parse_args().refresh)
