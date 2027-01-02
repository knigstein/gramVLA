"""Verify the reported snapshot from published tables. No trained weights or dependencies."""
from collections import defaultdict
from hashlib import sha256
from math import isclose, prod
from pathlib import Path
from statistics import median, mean
import csv
import sys

HERE=Path(__file__).resolve().parent


def read(p,**cond):
    with (HERE/p).open(newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in cond.items())]


def check(x,y):
    assert isclose(x,y,rel_tol=1.e-9,abs_tol=1.e-10),(x,y)


def main():
    if not __debug__:
        sys.exit("Run without -O")
    for p in HERE.glob("protocol*.sha256"):
        assert sha256(p.with_suffix(".md").read_bytes()).hexdigest()==p.read_text().split()[0]
    hashes=set()
    for folder,n in (("",108),("E16/",48),("E19/",96)):
        training=read("results/"+folder+"training.csv")
        assert len(training)==n
        paired={}
        for r in training:
            k=r["split"],r["seed"]
            ident=r["trunk"],r["batches"]
            assert paired.setdefault(k,ident)==ident
            hashes.add(r["weights"])
    assert len(hashes)==252
    assert sum(int(r["n"]) for r in read("results/scenes.csv"))==507776
    print("252 checkpoints, protocols and training pairs OK")
    for root,reps,flips in (("results/",3,11),("results/E16/",2,12)):
        labels=("pred","rmse","goal")
        for exp,budget in (("E13","abs2"),("E14","absolute"),("E14","relative")):
            filters=dict(budget=budget)
            filters.update(dict(direction="AB") if exp=="E13" else dict(target="tenth",method="search"))
            base=root+exp+"/"
            q=read(base+"models.csv",head="Q0.25",**filters)
            c={(r["split"],r["seed"]):r for r in read(base+"models.csv",head="C2",**filters)}
            assert len(q)==len(c)==reps*12
            groups=defaultdict(list)
            for r in q:
                ref=c[r["split"],r["seed"]]
                groups[r["split"]].append([float(r[k])/float(ref[k]) for k in labels])
            assert len(groups)==12 and all(len(g)==reps for g in groups.values())
            per_split={s:list(map(median,zip(*rr))) for s,rr in groups.items()}
            if exp=="E13":
                assert all(p<=.9 and r<1. and g>=1.1 for p,r,g in per_split.values())
            gate={r["split"]:r for r in read(root+"gates.csv")}
            assert sum(int(g["sign_change"]) for g in gate.values())==flips
            assert not any(int(g["h14"]) for g in gate.values())
            if exp=="E14":
                for s,x in per_split.items():
                    check(float(gate[s]["search_abs" if budget=="absolute" else "search_rel"]),x[2])
            effect,=read(base+"effects.csv",comparison="heads",head="Q0.25",**filters)
            values=list(map(median,zip(*per_split.values())))
            for k,v in zip(labels,values):
                check(float(effect[k]),v)
            print(root,exp,budget,"P, RMSE, E ratios",*[round(v,5) for v in values])
    for method,n in (("A",0),("B",6086),("full",49),("mean_abs",0),("mean_rel",0),
                     ("local_abs",0),("local_rel",0)):
        block=read("results/E16/feedback.csv",method=method)
        assert len(block)==48 and sum(round(128*float(r["success"])) for r in block)==n
    for suite,n in (("point",612),("rgb",640)):
        block=read("results/E20/splits.csv",suite=suite,b="0.01",scale="0.01")
        assert len(block)==12 and sum(int(r["joint"]) for r in block)==n
        assert all(float(r["lower_rms"])>float(r["upper_rms"])+.01 for r in block)
        assert sum(int(r["separated"]) for r in read("results/E20/splits.csv",suite=suite,b="2.0"))==0
    for folder in ("point","rgb"):
        assert all(float(r["ratio"])>.99 for r in read("results/E17/"+folder+"/search.csv"))
    assert [int(r["gate"]) for r in read("results/E18/summary.csv",alpha="0.5")]==[0,0,1,1]
    replication=read("menu_check/replication.csv")
    assert [sum(int(r[k]) for r in replication) for k in ("n","S_hurt","S_help","S_strong_hurt","S_strong_help")]==[61440,264,2453,22,168]
    rotation=read("results/E19/gates.csv",budget="abs2",head="R90",reference="R45")
    assert len(rotation)==12 and sum(int(r["theory"]) for r in rotation)==0
    assert sum(int(r["training"]) for r in rotation)==3
    for r in read("results/E21/summary.csv"):
        check(float(r["radius"]),prod(float(r[k]) for k in ("gain","angle","transport")))
        check(float(r["transport"]),float(r["norm_J"])*float(r["alignment"]))
    assert len(read("results/E22/models.csv"))==1920
    assert len(read("results/E22/dose_models.csv"))==600
    for suite in ("point","rgb"):
        dd=read("results/E22/dose_splits.csv",suite=suite)
        assert len(dd)==60
        for s in {r["split"] for r in dd}:
            rr=sorted([r for r in dd if r["split"]==s],key=lambda r:float(r["dose"]))
            assert len(rr)==5 and all(float(r["diff_pred"])<0 for r in rr)
            assert all(float(a["diff_goal"])<float(b["diff_goal"]) for a,b in zip(rr,rr[1:]))
        table={r["term"]:r for r in read("results/E22/summary.csv",suite=suite)}
        for f in ("log_radius","goal","pred","rmse","rms"):
            check(float(table["full"][f]),sum(float(table[k][f]) for k in ("base","attn3","mlp3","attn4","mlp4")))
        for dose,mask in (("0.0","7"),("1.0","15")):
            for h in ("C2","Q0.25"):
                rs=read("results/E22/models.csv",suite=suite,mask=mask,head=h)
                for f in ("pred","goal"):
                    v=mean(float(r[f]) for r in rs)
                    check(v,mean(float(r[h[0]+"_"+f]) for r in dd if r["dose"]==dose))
    print("E13–E22 published checks passed")


if __name__=="__main__":
    main()
