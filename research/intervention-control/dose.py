"""E22b. Sweep the last MLP response while preserving the clean forward pass."""
import argparse
from common import torch, np, HERE, digest, read, write, load, data, path, run_pool
from control import sample, unit, mv, rel, rms
from vision import load_rgb, bundles, folder
from paths import tasks, Frozen, DEST, FIELDS

DOSES=(0.,.25,.5,.75,1.)


def one(task):
    suite,job=task
    split,seed,h=job
    rgb=suite=="rgb"
    m=(load_rgb if rgb else load)(job)
    root=(folder if rgb else path)(job)
    sets=(bundles if rgb else data)(split)
    s=sample(m,sets["test"],n=64)
    test=Frozen(m,s["h"])
    cal=sets["calibration"]
    c=Frozen(m,m.forward_to(cal.xy.double(),cal.instr))
    d=2*unit(s["donor"])
    g=.1*s["truth"]
    p=s["logits"].softmax(-1)
    w=torch.einsum("nab,abr->nar",p*(m.centers-s["a"][...,None]),m.factor_codes())
    # Interpolation is exact in pre-readout features and calibration Jacobian.
    masks=(7,15)
    z0,z1=[test(d,i) for i in masks]
    J0,J1=[test.jacobian(i) for i in masks]
    M0,M1=[c.jacobian(i,True) for i in masks]
    endpoints=read(root/"E22.csv")
    rows=[]
    for alpha in DOSES:
        y=test.m.readout(z0+alpha*(z1-z0))["action"]-s["a"]
        K=(w[...,None,:]@(J0+alpha*(J1-J0))).squeeze(-2)
        avg=(w[...,None,:]@(M0+alpha*(M1-M0))).squeeze(-2)
        f=mv(avg,d)
        row=dict(suite=suite,split=split,seed=seed,head=h,dose=alpha,
                 log_radius=float(torch.linalg.svdvals(K).log().mean()),
                 pred=rel(y,f),goal=rel(g,y),rms=rms(y),rmse=rms(y-f))
        if alpha in (0.,1.):
            ref=endpoints[masks[int(alpha)]]
            assert max(abs(float(ref[name])-row[name]) for name in FIELDS)<1.e-9
        rows.append(row)
    write(root/"dose.csv",rows)
    return task


def collect():
    allrows=[]
    for suite,job in tasks():
        root=(folder if suite=="rgb" else path)(job)
        allrows.extend(read(root/"dose.csv"))
    write(DEST/"dose_models.csv",allrows)
    splits,summary,checks=[],[],[]
    for suite in ("point","rgb"):
        rs=[r for r in allrows if r["suite"]==suite]
        for split in sorted({r["split"] for r in rs}):
            test=[]
            for alpha in DOSES:
                out=dict(suite=suite,split=split,dose=alpha)
                for code,h in (("C","C2"),("Q","Q0.25")):
                    batch=[r for r in rs if r["split"]==split and r["head"]==h and float(r["dose"])==alpha]
                    assert len(batch)==(3 if suite=="point" else 2)
                    for k in FIELDS:
                        out[code+"_"+k]=np.mean([float(r[k]) for r in batch])
                for k in FIELDS:
                    out["diff_"+k]=out["Q_"+k]-out["C_"+k]
                splits.append(out)
                test.append(out)
            checks.append(dict(suite=suite,split=split,
                               increasing_goal_gap=int(all(y["diff_goal"]>x["diff_goal"]
                                   for x,y in zip(test,test[1:]))),
                               lower_pred=int(all(r["diff_pred"]<0 for r in test))))
        for alpha in DOSES:
            group=[r for r in splits if r["suite"]==suite and r["dose"]==alpha]
            assert len(group)==12
            row=dict(suite=suite,dose=alpha,**{k:np.mean([r[k] for r in group]) for k in list(group[0])[3:]})
            summary.append(row)
    write(DEST/"dose_splits.csv",splits)
    write(DEST/"dose_summary.csv",summary)
    write(DEST/"dose_checks.csv",checks)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    assert digest(HERE/"protocol_dose.md")== (HERE/"protocol_dose.sha256").read_text().split()[0]
    run_pool(one,tasks(),args.workers)
    collect()
