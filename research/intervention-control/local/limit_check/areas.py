"""Post hoc E17b sensitivity. Recomputable from CSV with the standard library."""
import argparse
from collections import defaultdict
import csv
from math import fsum, isclose, log, sqrt
import os
from pathlib import Path
from statistics import median, mean

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[3] / "gram-vla-toy/runs/intervention_control"
SCALES = {"absolute": (.005, .01, .02), "relative": (.125, .25, .5)}


def read(file):
    with (HERE / file).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(file, rows):
    with (HERE / file).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def extract(folder):
    import numpy as np
    with np.load(folder/"E14.npz") as arrays:
        k, khat, truth, u, h, ids = (arrays["s_"+key] for key in
                                      ("K","mean","truth","swap","length","ids"))
    # Direct analytic inverse of the 2 x 2 Gram matrix.
    a = (k[:,0]**2).sum(1)
    d = (k[:,1]**2).sum(1)
    cross = (k[:,0]*k[:,1]).sum(1)
    det = a*d - cross**2
    assert np.all(det>0)
    x,y = (truth/np.linalg.norm(truth, axis=1)[:,None]).T
    cost = np.sqrt((d*x*x - 2*cross*x*y + a*y*y)/det)
    def gain(op):
        return np.linalg.norm((op*u[:,None,:]).sum(2), axis=1)
    ae = gain(k-khat)
    re = ae/gain(k)
    with np.load(folder/"E17.npz") as archive:
        for unit, scales in SCALES.items():
            factor = h if unit == "relative" else 1.
            for scale in scales:
                for key,val in (("cost",cost*scale/factor),("ae",ae*factor),("relative",re)):
                    np.testing.assert_allclose(val, archive[f"{unit}_{scale}_{key}"],atol=1.e-10,rtol=1.e-10)
    return ids,truth,dict(cost=cost, h=h, ae=ae, re=re)


def generate():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    rows = []
    for suite, parent, start, seed0, step in (("point","E13",1301,241,3),("rgb","E16",1601,341,2)):
        for i in range(12):
            split,seed = start+i,seed0+step*i
            folder = SOURCE/parent/f"d{split}_s{seed}"
            ids, truth, c = extract(folder/"C2")
            for head in (("Q0.25","Qbase") if suite=="point" else ("Q0.25",)):
                qids, qtruth, q = extract(folder/head)
                assert (ids==qids).all() and (truth==qtruth).all()
                for j, scene in enumerate(ids):
                    fields = {name+"_"+key:float(value[j]) for name,data in (("c",c),("q",q))
                              for key,value in data.items()}
                    rows.append(dict(suite=suite,split=split,seed=seed,head=head,scene=int(scene),**fields))
    assert len(rows) == 2304
    save("area_inputs.csv",rows)


def parameters(row, head, unit):
    cost,h,ae,re = [float(row[head+"_"+k]) for k in ("cost","h","ae","re")]
    s = h if unit == "relative" else 1.
    assert min(cost,s) > 0 and min(ae,re) >= 0
    return cost/s,ae*s,re


def bounds(row, unit):
    mc,ac,rc = parameters(row,"c",unit)
    mq,aq,rq = parameters(row,"q",unit)
    filt = {"all": True, "Q_better": aq<ac and rq<rc, "C_better": ac<aq and rc<rq}
    return dict(forward=(1.01/mq,.99/mc), reverse=(1.01/mc,.99/mq)), filt


def integrate(segments, span=None):
    # Independent piecewise summation of occupancy between sorted endpoints.
    points = {x for pair in segments for x in pair}
    if span:
        points.update(span)
    nodes = sorted(points)
    values = []
    for left,right in zip(nodes,nodes[1:]):
        k = sqrt(left*right)
        if span and not (span[0]<k<span[1]):
            continue
        count = sum(lo<k<hi for lo,hi in segments)
        values.append(count*(log(right)-log(left)))
    return fsum(values)


def measure(segments, n, unit):
    # The denominator is the full split size even for masked intervals.
    lower,_,upper = SCALES[unit]
    raw = fsum(max(0.,log(hi/lo)) for lo,hi in segments)
    clipped = fsum(max(0.,log(min(hi,upper)/max(lo,lower))) for lo,hi in segments)
    assert isclose(raw,integrate(segments),abs_tol=1.e-11,rel_tol=1.e-12)
    assert isclose(clipped,integrate(segments,(lower,upper)),abs_tol=1.e-11,rel_tol=1.e-12)
    assert 0. <= clipped <= raw + 1.e-12
    return dict(area=raw/n, positive=sum(hi>lo for lo,hi in segments)/n,
                window=clipped/(n*log(upper/lower)))


def run():
    raw = defaultdict(list)
    for row in read("area_inputs.csv"):
        raw[row["suite"],row["split"],row["seed"],row["head"]].append(row)
    assert len(raw)==36
    for suite in ("point","rgb"):
        rows = [r for key,group in raw.items() if key[0]==suite and key[3]=="Q0.25" for r in group]
        ratios = [float(r["q_cost"])/float(r["c_cost"]) for r in rows]
        intervals = [bounds(r,"absolute")[0]["forward"] for r in rows]
        print(suite, "min Q/C", min(ratios), "intersection lower", max(x for x,y in intervals),
              "intersection upper", min(y for x,y in intervals))
    refs = {(r["suite"],r["split"],r["seed"],r["head"],r["budget"],float(r["scale"])): r
            for suite in ("point","rgb") for r in read(suite+"_pairs.csv")}
    assert len(refs)==216
    splits = []
    groups = defaultdict(list)
    for key,rows in sorted(raw.items()):
        assert len(rows)==len({r["scene"] for r in rows})==64
        suite,split,seed,head = key
        for unit,scales in SCALES.items():
            entries = [bounds(r,unit) for r in rows]
            def count(name,mask,scale):
                return sum(f[mask] and e[name][0]<scale<e[name][1] for e,f in entries)
            for scale in scales:
                reference = refs.pop((*key,unit,scale))
                for name in ("forward","reverse"):
                    assert count(name,"all",scale) == int(reference[name])
                assert count("forward","Q_better",scale) == int(reference["joint"])
                assert sum(f["Q_better"] for _,f in entries) == int(reference["both_pred"])
            for name in ("forward","reverse"):
                for mask in ("all","Q_better","C_better"):
                    segments = [e[name] for e,f in entries if f[mask]]
                    result = measure(segments,len(rows),unit)
                    splits.append(dict(suite=suite,split=split,seed=seed,head=head,budget=unit,
                                       order=name,mask=mask,**result))
                    groups[suite,head,unit,name,mask].append(result)
    assert not refs
    summary = []
    for (suite,head,unit,name,mask),items in sorted(groups.items()):
        assert len(items)==12
        fields = {}
        for key in ("area","positive","window"):
            values = [r[key] for r in items]
            for reducer in (median,mean,min,max):
                fields[key+"_"+reducer.__name__] = reducer(values)
        summary.append(dict(suite=suite,head=head,budget=unit,order=name,mask=mask,**fields))
    assert len(splits)==432 and len(summary)==36
    save("area_splits.csv",splits)
    save("area_summary.csv",summary)
    print("Verified all 216 fixed-scale comparisons and 432 split-level integrals.")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--refresh", action="store_true", help="Regenerate inputs from E14 and E17 arrays.")
    if args.parse_args().refresh:
        generate()
    run()
