"""E13 and E14. Store compact per-model tables plus arrays for independent checks."""
import argparse
import json
from common import (jobs, data, path, load, torch, np, HERE, read, write, run_pool,
                    verify_protocol, digest)
from control import Tail, calibration, sample, norm, control, stats, mv, rel

def store(arrays, prefix, **values):
    for k, t in values.items():
        arrays[prefix + "_" + k] = t.detach().numpy()


def e13(m, test, j, key):
    rows, arrays = [], {}
    for rev, label in enumerate(("AB", "BA")):
        s = sample(m, test, reverse=rev)
        t = Tail(m, s, j)
        store(arrays, label, truth=s["truth"], model=s["b"]-s["a"], base=s["base"],
              length=t.length, donor_length=norm(s["donor"]), ids=s["ids"])
        probes = dict(abs2=(2*t.swap, .1), rel05=(.05*t.length[:,None]*t.swap, .1),
                      tenth=(.1*s["donor"], .1), full=(s["donor"], 1.))
        for name, (d, amount) in probes.items():
            g = amount*s["truth"]
            f, h = t.predicted(d)
            y = t(d)
            row = dict(**key, direction=label, budget=name, n=len(y), mae=s["mae"],
                       **stats(t, d, y, g, s["base"]))
            rows.append(row)
            store(arrays, label+"_"+name, pred=f, head=h, actual=y, goal=g, size=norm(d))
    return rows, arrays


def e14(m, test, j, key):
    rows, arrays = [], {}
    s = sample(m, test, n=64)
    t = Tail(m, s, j)
    zero, K = t.grad(t.zero)
    assert zero.abs().max() < 1e-10
    store(arrays, "s", K=K, mean=t.mean, swap=t.swap, ids=s["ids"],
          length=t.length, base=s["base"], truth=s["truth"], model=s["b"]-s["a"])
    for target, g in (("tenth", .1*s["truth"]), ("model", s["b"]-s["a"]),
                      ("endpoint", s["truth"]-s["base"])):
        absolute, relative = (2., .05) if target == "tenth" else (8., .20)
        # For these full targets, g already refers to a displacement from model(A).
        base = s["base"] if target == "tenth" else torch.zeros_like(s["base"])
        for budget, b in (("absolute", torch.full_like(t.length, absolute)),
                          ("relative", t.length * relative)):
            record = target + "_" + budget
            store(arrays, record, target=g, budget=b)
            methods = control(t, K, g, b)
            for method, (d, y) in methods.items():
                row = dict(**key, target=target, budget=budget, method=method, n=len(y),
                           budget_mean=float(b.mean()), linear_gap=rel(g, mv(K,d)),
                           **stats(t, d, y, g, base))
                rows.append(row)
                store(arrays, record+"_"+method, x=d, y=y)
    return rows, arrays


def evaluate(task):
    job, phases = task
    verify_protocol()
    split, seed, head = job
    key = dict(split=split, seed=seed, head=head)
    root = path(job)
    rec = json.loads((root/"run.json").read_text())
    assert rec["weights"] == digest(root/"5000.pt")
    m = load(job)
    sets = data(split)
    j = calibration(m, sets["calibration"])
    for phase in phases:
        rows, arrays = {"E13": e13, "E14": e14}[phase](m, sets["test"], j, key)
        assert all(np.isfinite(v).all() for v in arrays.values())
        np.savez_compressed(root / (phase+".npz"), **arrays)
        write(root / (phase+".csv"), rows)
    return job


def collect(phases):
    for phase in phases:
        rows = []
        for job in sorted(jobs()):
            group = read(path(job) / (phase+".csv"))
            assert len(group) == {"E13":8, "E14":30}[phase]
            assert all((int(r["split"]),int(r["seed"]),r["head"]) == job for r in group)
            rows.extend(group)
        write(HERE / "results" / phase / "models.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--phases", nargs="+", choices=("E13", "E14"), default=["E13","E14"])
    p.add_argument("--available", action="store_true", help="Evaluate only existing models, defer collection")
    p.add_argument("--resume", action="store_true", help="Skip already complete jobs in this code version")
    opt = p.parse_args()
    todo = []
    for job in jobs():
        if opt.available and not (path(job)/"run.json").exists():
            continue
        parts = [phase for phase in opt.phases if not opt.resume or not (path(job)/(phase+".csv")).exists()]
        if parts:
            todo.append((job, parts))
    run_pool(evaluate, todo, opt.workers)
    if not opt.available:
        collect(opt.phases)
