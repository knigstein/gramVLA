"""E18. Decision errors on one fixed finite menu, no real rollouts to rank actions."""
import argparse
from collections import defaultdict
from common import jobs, load, data, path, torch, np, read, write, HERE, digest, run_pool
from control import norm, calibration, Tail, sample, rel, rms
from vision import visual_jobs, load_rgb, bundles, folder
from aggregate import interval

DEST = HERE/"results/E18"
SCALES = (.1, .5, 1.)
METHODS = ("L","S")


def score(actual, forecasts, g):
    rows = torch.arange(len(g))
    target = g[:, None]
    distances = norm(actual-target)
    optimum, idx = distances.min(1)
    gt = norm(g)
    out = dict(oracle=float(optimum.norm()/g.norm()),
               oracle_success=float((optimum<=.1*gt).double().mean()))
    stats = []
    for label, pred in zip(METHODS, forecasts):
        choice = norm(pred-target).argmin(1)
        realized = distances[rows,choice]
        regret = realized-optimum
        error = norm(pred-actual)
        worst = error.max(1).values
        assert (regret>=0.).all() and (regret<=2*worst+1e-12).all()
        local = error.square().mean(1).sqrt()
        stats.append((choice,realized,local))
        record = dict(pred=rel(actual,pred),rmse=rms((actual-pred).flatten(0,1)),
                      worst=float(worst.mean()), goal=float(realized.norm()/g.norm()),
                      regret=float(regret.mean()), success=float((realized<=.1*gt).double().mean()),
                      oracle_choice=float((choice==idx).double().mean()),
                      mean_dose=float(choice.double().mean()/16),
                      tightness=float((regret/(2*worst).clamp_min(1e-12)).max()))
        out.update({label+"_"+k:v for k,v in record.items()})
    for k in ("pred","rmse","worst","goal","regret"):
        a,b = out["L_"+k],out["S_"+k]
        out[k] = 1. if max(a,b)<1.e-9 else b/max(a,1.e-15)
    out["success_diff"] = out["S_success"]-out["L_success"]
    (i,y,p),(j,z,q) = stats
    better = q < p-1.e-9
    out.update(same=int((i==j).sum()),better=int(better.sum()),
               hurt=int((better & (z>y+1.e-9)).sum()),help=int((better & (z<y-1.e-9)).sum()),
               n=len(g))
    return out


def one(task):
    suite,job = task
    split, seed, head = job
    rgb = suite=="rgb"
    root = (folder if rgb else path)(job)
    m = (load_rgb if rgb else load)(job)
    get = bundles if rgb else data
    j = calibration(m,get(split)["calibration"])
    s = sample(m,get(split+40000)["test"],n=128)
    t = Tail(m,s,j)
    # Calculate the forecasts without calling the patched network.
    candidates = [s["donor"]*(k/16) for k in range(17)]
    forecasts = [torch.stack(ff,1) for ff in zip(*(t.predicted(x) for x in candidates))]
    actual = torch.stack([t(x) for x in candidates],1)
    assert max(float(y[:,0].abs().max()) for y in [*forecasts,actual])<1e-10
    rows = [dict(suite=suite,split=split,seed=seed,head=head,alpha=scale,
                 **score(actual,forecasts,s["truth"]*scale)) for scale in SCALES]
    write(root/"E18.csv",rows)
    np.savez_compressed(root/"E18.npz",truth=s["truth"].numpy(),L=forecasts[0].numpy(),
                        S=forecasts[1].numpy(),actual=actual.numpy())
    return task


def tasks():
    return [("point",j) for j in jobs() if j[2]!="Qbase"]+[("rgb",j) for j in visual_jobs()]


def collect():
    models, groups = [], defaultdict(list)
    for suite,job in tasks():
        root = (folder if suite=="rgb" else path)(job)
        rows = read(root/"E18.csv")
        assert len(rows)==3
        for r in rows:
            assert (int(r["split"]),int(r["seed"]),r["head"])==job and r["suite"]==suite
            models.append(r)
            groups[suite,r["head"],r["alpha"],job[0]].append(r)
    write(DEST/"models.csv",models)
    cluster, splits = defaultdict(list), []
    fields = list(models[0])[5:]
    for (suite,h,a,d),rows in sorted(groups.items()):
        assert len(rows)==(3 if suite=="point" else 2)
        block = {k:np.median([float(r[k]) for r in rows]) for k in fields}
        r = dict(suite=suite,head=h,alpha=a,split=d,**block)
        cluster[suite,h,a].append(r)
        splits.append(r)
    write(DEST/"splits.csv",splits)
    summary = []
    for (suite,h,a),rows in sorted(cluster.items()):
        assert len(rows)==12
        block = {k:np.median([r[k] for r in rows]) for k in fields}
        for k in ("pred","goal","regret"):
            block[k+"_lo"],block[k+"_hi"] = interval(np.array([r[k] for r in rows]))
        for f in ("same","better","hurt","help","n"):
            block[f+"_count"] = sum(int(r[f]) for r in models
                                    if (r["suite"],r["head"],r["alpha"])==(suite,h,a))
        summary.append(dict(suite=suite,head=h,alpha=a,**block,
                            better_pred=sum(r["pred"]<1 for r in rows),
                            worse_goal=sum(r["goal"]>1 for r in rows),
                            opposite=sum(r["pred"]<1 and r["goal"]>1 for r in rows),
                            gate=sum(r["pred"]<=.95 and r["goal"]>=1.05 for r in rows)))
    write(DEST/"summary.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--collect-only",action="store_true")
    args=p.parse_args()
    assert digest(HERE/"protocol_choice.md")== (HERE/"protocol_choice.sha256").read_text().split()[0]
    if not args.collect_only:
        run_pool(one,tasks(),args.workers)
    collect()
