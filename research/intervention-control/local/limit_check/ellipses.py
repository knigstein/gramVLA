"""Post hoc comparison of the full two-dimensional linear reachable sets."""
import argparse
import csv
import os
from collections import defaultdict
from statistics import median

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from areas import read, save, SOURCE

UNITS = ("absolute","relative","swap","state")
MARGIN = 1.01/.99
N_GRID = 4096
ANGLES = np.arange(N_GRID)*np.pi/N_GRID
GRID = np.stack((np.cos(ANGLES),np.sin(ANGLES)))


def transpose(a):
    return np.swapaxes(a,-1,-2)


def norm(a):
    return np.linalg.norm(a,axis=-1)


def generate():
    rows = []
    matrices = {}
    for suite,parent,start,seed0,step in (("point","E13",1301,241,3),("rgb","E16",1601,341,2)):
        for i in range(12):
            split,seed = start+i, seed0+i*step
            for head in (("C2","Q0.25","Qbase") if suite=="point" else ("C2","Q0.25")):
                path = SOURCE/parent/f"d{split}_s{seed}"/head
                with np.load(path/"E14.npz") as data:
                    ids, K, h, truth = (data["s_"+k] for k in ("ids","K","length","truth"))
                slope = truth/norm(truth)[:,None]
                ops = {"absolute":K,"relative":K*h[:,None,None]}
                with (path/"metric_checks.csv").open() as f:
                    scales = {r["metric"]:float(r["cal_rms"]) for r in csv.DictReader(f)}
                assert abs(scales["swap"]-8.) < 1.e-6
                with np.load(path/"E15.npz") as data:
                    for name in ("swap","state"):
                        effective = K @ data[name+"_L"]
                        expected = data[name+"_minimum_linear"]
                        recovered = np.linalg.pinv(effective) @ (.1*truth[...,None])
                        np.testing.assert_allclose(norm(recovered[...,0]),expected,atol=1.e-9,rtol=1.e-9)
                        ops[name] = scales[name]*effective
                matrices[suite,split,head] = ops
                blocks = {k:a@transpose(a) for k,a in ops.items() if k != "relative"}
                for j,idx in enumerate(ids):
                    settings = {key+label:float(v[j,p,q]) for key,v in blocks.items()
                                for label,p,q in (("_xx",0,0),("_xy",0,1),("_yy",1,1))}
                    rows.append(dict(suite=suite,split=split,seed=seed,head=head,scene=int(idx),
                                     ux=float(slope[j,0]),uy=float(slope[j,1]),h=float(h[j]),**settings))
    assert len(rows)==3840
    save("ellipse_inputs.csv",rows)
    return matrices


def command(rows):
    return np.array([[float(r["ux"]),float(r["uy"])] for r in rows])


def gram(rows,name):
    base = "absolute" if name=="relative" else name
    xx,xy,yy = np.array([[float(r[base+s]) for s in ("_xx","_xy","_yy")] for r in rows]).T
    out = np.stack((xx,xy,xy,yy),axis=1).reshape(-1,2,2)
    if name=="relative":
        out *= np.square([float(r["h"]) for r in rows])[:,None,None]
    return out


def roots(c,q):
    # det(q-lambda*c)=0 in closed form, stable smaller root by the product.
    a = c[:,0,0]*c[:,1,1]-c[:,0,1]**2
    d = q[:,0,0]*q[:,1,1]-q[:,0,1]**2
    cross = c[:,0,0]*q[:,1,1] + c[:,1,1]*q[:,0,0] - 2*c[:,0,1]*q[:,0,1]
    assert (a>0).all() and (d>0).all()
    high = (cross+np.sqrt(np.maximum(0.,cross**2-4*a*d)))/(2*a)
    return np.column_stack((d/(a*high),high))


def grid_cost(B):
    inverse = np.linalg.inv(B)
    x,y = GRID
    return np.sqrt(inverse[:,0,0,None]*x*x + 2*inverse[:,0,1,None]*x*y + inverse[:,1,1,None]*y*y)


def costs(matrix,directions):
    step = np.linalg.pinv(matrix) @ directions
    np.testing.assert_allclose(matrix@step,directions,rtol=1.e-10,atol=1.e-10)
    return norm(transpose(step))


def compare(c,q,u,A):
    inv = np.linalg.inv(np.linalg.cholesky(c))
    eigenvalues, vectors = np.linalg.eigh(inv@q@transpose(inv))
    assert np.all(eigenvalues>0.)
    p = transpose(inv) @ vectors
    np.testing.assert_allclose(q @ p, (c @ p)*eigenvalues[:,None,:],rtol=1.e-10,atol=1.e-10)
    roots_error = float(np.max(np.abs(roots(c,q)/eigenvalues-1.)))
    assert roots_error < 1.e-9
    low,high = (1./np.sqrt(eigenvalues[:,::-1])).T
    # p's are dual covectors. The primal extremizers are c @ p, not p.
    extrema = c @ p[:,:,::-1]
    extrema /= np.linalg.norm(extrema,axis=1,keepdims=True)
    directions = np.concatenate((extrema,u[...,None]),axis=-1)
    if A is None:
        A = (np.linalg.cholesky(c),np.linalg.cholesky(q))
    cm,qm = (costs(op,directions) for op in A)
    observed = qm/cm
    extremum_error = float(np.max(np.abs(observed[:,:2]/np.column_stack((low,high))-1.)))
    assert extremum_error < 1.e-9
    actual = observed[:,2]
    assert (actual>=low-1.e-10).all() and (actual<=high+1.e-10).all()
    # Express the actual task in the C-orthonormal generalized basis.
    coeff = (transpose(p)@u[...,None])[...,0]
    energy = coeff**2
    reconstructed = np.sqrt((energy/eigenvalues).sum(-1)/energy.sum(-1))
    direction_error = float(np.max(np.abs(actual/reconstructed-1.)))
    assert direction_error < 1.e-9
    grid = grid_cost(q)/grid_cost(c)
    gap = np.stack((grid.min(1)/low-1.,1.-grid.max(1)/high),axis=1)
    assert float(gap.min()) > -1.e-9
    assert float(gap.max()) < 1.e-3
    stats = dict(all_forward=int((low>MARGIN).sum()), all_reverse=int((high<1./MARGIN).sum()),
                 nested_Q=int((low>1.).sum()), nested_C=int((high<1.).sum()),
                 actual_forward=int((actual>MARGIN).sum()), actual_reverse=int((actual<1./MARGIN).sum()),
                 min_low=float(low.min()), med_low=float(np.median(low)),
                 med_actual=float(np.median(actual)),med_high=float(np.median(high)), max_high=float(high.max()),
                 roots_error=roots_error,extremum_error=extremum_error,direction_error=direction_error,
                 grid_error=float(gap.max()))
    return stats,actual


def run(refresh):
    ops = generate() if refresh else None
    groups = defaultdict(list)
    for r in read("ellipse_inputs.csv"):
        groups[r["suite"],int(r["split"]),r["head"]].append(r)
    assert len(groups)==60
    ref = {(r["suite"],int(r["split"]),r["head"],int(r["scene"])): r for r in read("area_inputs.csv")}
    splits, summary = [], []
    totals = defaultdict(list)
    for (suite,split,head),rows in sorted(groups.items()):
        if head=="C2":
            continue
        origin = groups[suite,split,"C2"]
        assert len(rows)==len(origin)==64
        assert [r["scene"] for r in rows] == [r["scene"] for r in origin]
        u = command(rows)
        np.testing.assert_array_equal(command(origin),u)
        source = [ref[suite,split,head,int(r["scene"])] for r in rows]
        for metric in UNITS:
            c,q = gram(origin,metric),gram(rows,metric)
            A = None if not refresh else (ops[suite,split,"C2"][metric],ops[suite,split,head][metric])
            stats,actual = compare(c,q,u,A)
            if metric in ("absolute","relative"):
                other = [float(r["q_cost"])/float(r["c_cost"])*
                         (float(r["c_h"])/float(r["q_h"]) if metric=="relative" else 1.) for r in source]
                np.testing.assert_allclose(actual, other, rtol=1.e-9,atol=1.e-10)
            info = dict(suite=suite,split=split,head=head,metric=metric)
            splits.append(dict(**info,**stats))
            totals[suite,head,metric].append(stats)
    for (suite,head,metric),items in sorted(totals.items()):
        assert len(items)==12
        stats = {}
        for k in items[0]:
            values = [r[k] for r in items]
            if isinstance(values[0],int):
                stats[k+"_total"] = sum(values)
                stats[k+"_median"] = median(values)/64
            else:
                reducer = median if k.startswith("med_") else min if k=="min_low" else max
                stats[k] = reducer(values)
        summary.append(dict(suite=suite,head=head,metric=metric,**stats))
    assert len(summary)==12 and len(splits)==144
    if refresh:
        save("ellipse_splits.csv",splits)
        save("ellipse_summary.csv",summary)
    else:
        for filename,actual in (("ellipse_splits.csv",splits),("ellipse_summary.csv",summary)):
            expected = read(filename)
            assert len(actual)==len(expected)
            for cur,saved in zip(actual,expected):
                for k,v in cur.items():
                    if isinstance(v,str):
                        assert v==saved[k]
                    else:
                        assert abs(v-float(saved[k])) < 1.e-9
    print("Verified",len(splits)*64,"scene/metric/comparison combinations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh",action="store_true",help="Read E14/E15 and recheck original 2x64 operators.")
    run(parser.parse_args().refresh)
