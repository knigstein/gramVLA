"""Second pass over fresh scenes with original E13/E16 modules, compared to replicate.py."""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import data, load, torch as t
from control import calibration, norm, Tail, sample
from vision import bundles, load_rgb


def read(name):
    with (HERE / (name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def run():
    rows = read("replication_splits")
    ex = read("replication_example")
    checked = 0
    total = 0
    for suite, offset, seed, trials in (("point",1301,241,3),("rgb",1601,341,2)):
        generate, build = (data,load) if suite=="point" else (bundles,load_rgb)
        for i in range(12):
            split = i+offset
            cal = generate(split)["calibration"]
            test = generate(split+70000)["test"]
            for head in ("C2","Q0.25"):
                expected, = [row for row in rows if row["suite"]==suite and
                             row["head"]==head and int(row["split"])==split]
                counter = {k:0 for k in list(expected)[3:-2]}
                for j in range(seed+trials*i,seed+trials*(i+1)):
                    model = build((split,j,head))
                    s = sample(model, test, n=512)
                    tmodel = Tail(model, s, calibration(model, cal))
                    probes = [s["donor"]*(i/16) for i in range(17)]
                    L,S = [t.stack(y,dim=1) for y in zip(*(tmodel.predicted(p) for p in probes))]
                    D = t.stack([tmodel(p) for p in probes],dim=1)
                    G = .5*s["truth"][:,None]
                    if (int(ex[0]["split"]),int(ex[0]["seed"]),ex[0]["head"])==(split,j,head):
                        checked += 1
                        idx = int(ex[0]["row"])
                        for name, x in (("D",D),("L",L),("S",S),("G",G.expand_as(D))):
                            values = t.tensor([[int(r[name+a]) for a in "xy"] for r in ex],dtype=t.double)
                            assert abs(values-1.e9*x[idx]).max()<.501
                    D[:,0]=L[:,0]=S[:,0]=0.
                    truth = norm(D-G)
                    for label, a, b in (("S",S,L),("L",L,S)):
                        fa,fb = norm(a-G), norm(b-G)
                        loss_a = truth.gather(1,fa.argmin(1,keepdim=True)).flatten()
                        loss_b = truth.gather(1,fb.argmin(1,keepdim=True)).flatten()
                        worse = loss_a-loss_b >= .05*norm(G[:,0])
                        better = loss_b-loss_a >= .05*norm(G[:,0])
                        valid = (norm(a-D)[:,1:] + 1e-9 < norm(b-D)[:,1:]).all(1)
                        stronger = valid & ((fa-truth).abs()[:,1:]+1e-9 < (fb-truth).abs()[:,1:]).all(1)
                        for lab, mask in ((label,valid),(label+"_strong",stronger)):
                            counter[lab] += int(mask.sum())
                            counter[lab+"_hurt"] += int((mask&worse).sum())
                            counter[lab+"_help"] += int((mask&better).sum())
                    counter["n"] += len(G)
                    total += len(G)
                for k,v in counter.items():
                    assert int(expected[k])==v, (split,head,k,v,expected[k])
            print(suite,split,"verified",flush=True)
    assert total==61440 and checked==1
    print("All model-scene comparisons checked",total)


if __name__=="__main__":
    run()
