"""Fresh implementation of the E18 ranking and checks with alternative grids."""
from pathlib import Path
import sys
from statistics import median
import csv
from collections import defaultdict
import argparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "visual_check"))
from replay import Policy, RUNS, err, draw, generate, find, np, t


def save(name, rows):
    with (HERE / (name+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check_row(name, key, values):
    ref = find("../E18/"+name, **key)
    assert set(ref) == set(key) | set(values)
    return max(err(float(x), float(ref[k]), 1e-8) for k,x in values.items())


def inputs(model, seed, point, calibration):
    rows = slice(4608, 4736) if calibration else slice(4736, 4864)
    if point:
        rng = np.random.default_rng(seed)
        xyz = rng.uniform(-1, 1, (3, 10496, 2)).transpose(1, 0, 2)
        xyz = xyz[((xyz[:, 1]-xyz[:, 2])**2).sum(1) >= (.2/.45)**2]
        assert len(xyz) >= 5248
        p = xyz[rng.permutation(5248)[rows]]
        a = t.tensor(.45*(p[:, 1:]-p[:, :1]), dtype=t.float32)
        h = model.prefix(t.tensor(p, dtype=t.float32).double(), None)
    else:
        p, speed, gain, grey = [a[rows] for a in generate(seed, 5248)]
        h = model.prefix(model.locate(draw(p, gain, grey)), speed)
        a = .32*(p[:, 1:]-p[:, :1]) - .45*speed[:, None]
    return h, (a[:, 1].double()-a[:, 0].double()).numpy()


def menus(root, split, key, point):
    model = Policy(root, key, point=point)
    model.calibrate(inputs(model, split, point, True)[0])
    h, truth = inputs(model, split+40000, point, False)
    a, b = h.chunk(2)
    base, K, z = model.predictor(a)
    donor = b[:, 3]-a[:, 3]
    dose = t.tensor([*range(33), *range(34, 65, 2)], dtype=t.double)/32
    slope = t.einsum("nid,nd->ni", K, donor)
    logits = t.einsum("iqd,nd->niq", model.transfer, donor) @ model.codes.T
    linear = dose[:, None, None]*slope
    nonlinear = (z+dose[:, None, None, None]*logits).softmax(-1) @ model.c-base
    y = t.stack([model.patch(a, donor*r)-base for r in dose])
    data = [x.transpose(0, 1).numpy() for x in (y, linear, nonlinear)]
    with np.load(root / "E18.npz") as archive:
        deviation = max(err(x[:, :33:2], archive[name]) for name, x in
                        zip(("actual", "L", "S"), data))
        err(truth, archive["truth"])
    return truth, data, dose.numpy(), deviation


def scores(goal, data, doses):
    def length(x):
        return np.linalg.norm(x, axis=-1)
    m = np.arange(len(goal))
    actual, linear, readout = data
    size = length(goal)
    distances = [length(y-goal[:, None]) for y in data]
    oracle, first, second = [x.argmin(1) for x in distances]
    minimum = distances[0][m, oracle]
    total = np.linalg.norm(goal)
    fields = dict(oracle=np.linalg.norm(minimum)/total, oracle_success=(minimum<=.1*size).mean())
    diag = dict(oracle_top=(oracle==len(doses)-1).mean(), both_top=((first==second)&
                (first==len(doses)-1)).mean(), same_frac=(first==second).mean())
    outcomes = []
    for label, forecast, costs, chosen in (("L", linear, distances[1], first),
                                            ("S", readout, distances[2], second)):
        realized = distances[0][m, chosen]
        regret = realized-minimum
        errors = length(forecast-actual)
        worst = errors.max(1)
        assert (regret>=0).all() and (regret <= 2*worst+1e-12).all()
        per_scene = np.sqrt((errors**2).mean(1))
        values = dict(pred=np.linalg.norm(errors)/np.linalg.norm(actual),
                      rmse=np.sqrt((errors**2).mean()), worst=worst.mean(),
                      goal=np.linalg.norm(realized)/total, regret=regret.mean(),
                      oracle_choice=(chosen==oracle).mean(), mean_dose=doses[chosen].mean(),
                      success=(realized<=.1*size).mean(),
                      tightness=(regret/np.maximum(2*worst, 1.e-12)).max())
        fields.update({label+"_"+k:v for k, v in values.items()})
        margin = np.sort(costs, axis=1)[:, 1]-costs[m, chosen]
        diag[label+"_margin"] = np.median(margin/size)
        diag[label+"_top"] = (chosen==len(doses)-1).mean()
        if label=="L":
            # Sufficient ranking-stability checks for the change L -> S.
            shift = distances[2]-costs
            stable = margin > np.ptp(shift, axis=1)+1e-12
            slope = costs-costs[m, first, None]
            gap = np.abs(first[:, None]-np.arange(len(doses)))
            slope = np.divide(slope, gap, out=np.full_like(slope, np.inf), where=gap>0)
            drift = np.abs(np.diff(shift, axis=1)).max(1)
            smooth = slope.min(1) > drift+1e-12
            assert (first[stable|smooth] == second[stable|smooth]).all()
            diag.update(stable=stable.mean(), slope_stable=smooth.mean())
        outcomes.append((realized, per_scene))
    for field in ("pred", "rmse", "worst", "goal", "regret"):
        before, after = fields["L_"+field], fields["S_"+field]
        fields[field] = 1. if max(before,after)<1e-9 else after/max(before,1e-15)
    (l_gap, l_err), (s_gap, s_err) = outcomes
    better = l_err-s_err > 1e-9
    fields.update(success_diff=fields["S_success"]-fields["L_success"],
                  same=(first==second).sum(), better=better.sum(),
                  hurt=(better&(s_gap-l_gap>1e-9)).sum(), help=(better&(l_gap-s_gap>1e-9)).sum(),
                  n=len(m))
    return fields, diag


def model_rows(suite, split, seed, head):
    point = suite=="point"
    key = dict(split=split, seed=seed, head=head)
    base = RUNS.parent/"E13" if point else RUNS
    root = base / f"d{split}_s{seed}" / head
    truth, arrays, doses, diff = menus(root, split, key, point)
    rows, row_diffs = [], []
    for name, indices in (("main", np.arange(0,33,2)), ("fine", np.arange(33)),
                          ("wide", np.r_[0:33:2, 33:49])):
        for scale in (.1,.5,1.):
            if name=="fine":
                assert np.all(np.diff(doses[indices])==1/32)
            else:
                assert np.all(np.diff(doses[indices])==1/16)
            tags = dict(suite=suite, **key, alpha=scale)
            fields, diag = scores(scale*truth, [x[:,indices] for x in arrays], doses[indices])
            if name=="main":
                row_diffs.append(check_row("models", tags, fields))
            rows.append((dict(**tags, menu=name), fields, diag))
    return rows, dict(suite=suite, **key, array_diff=diff, score_diff=max(row_diffs))


def by_metric(rows):
    return {k:median([float(row[k]) for row in rows]) for k in rows[0]}


def run(quick):
    checks, groups = [], defaultdict(list)
    for suite, first, initial, repeats in (("point", 1301, 241, 3), ("rgb", 1601, 341, 2)):
        for i in range(1 if quick else 12):
            for seed in range(initial+i*repeats, initial+(i+1)*repeats):
                for head in ("C2", "Q0.25"):
                    rows, report = model_rows(suite, first+i, seed, head)
                    checks.append(report)
                    for tags, fields, extra in rows:
                        groups[suite, head, tags["alpha"], tags["menu"], first+i].append((fields,extra))
            print(suite, first+i, "verified", flush=True)
    details, summaries, pooled = [], [], defaultdict(list)
    split_diff = summary_diff = 0.
    kept = ("pred", "goal", "oracle", "L_goal", "S_goal", "L_regret", "S_regret",
            "L_success", "S_success", "oracle_success")
    for (suite,h,scale,menu,split), rows in sorted(groups.items()):
        fields = by_metric([r[0] for r in rows])
        extra = by_metric([r[1] for r in rows])
        tags = dict(suite=suite, head=h, alpha=scale, split=split)
        counts = {k:sum(int(r[0][k]) for r in rows) for k in ("same","better","hurt","help","n")}
        if menu=="main":
            split_diff = max(split_diff, check_row("splits", tags, fields))
        details.append(dict(**tags, menu=menu, **{k:fields[k] for k in kept}, **extra))
        pooled[suite, h, scale, menu].append((fields, extra, counts))
    for (suite,h,scale,menu), rows in sorted(pooled.items()):
        tags = dict(suite=suite, head=h, alpha=scale)
        block = [row[0] for row in rows]
        fields = by_metric(block)
        extra = by_metric([row[1] for row in rows])
        for k in rows[0][2]:
            fields[k+"_count"] = sum(row[2][k] for row in rows)
        fields["better_pred"] = sum(r["pred"]<1 for r in block)
        fields["worse_goal"] = sum(r["goal"]>1 for r in block)
        fields["opposite"] = sum(r["pred"]<1 and r["goal"]>1 for r in block)
        fields["gate"] = sum(r["pred"]<=.95 and r["goal"]>=1.05 for r in block)
        if not quick and menu=="main":
            for k in ("pred", "goal", "regret"):
                samples = np.random.default_rng(20270102).choice(
                    np.array([r[k] for r in block]), size=(20000,12))
                lo, hi = np.percentile(np.median(samples, axis=1), [2.5,97.5])
                fields[k+"_lo"], fields[k+"_hi"] = lo,hi
            summary_diff = max(summary_diff, check_row("summary", tags, fields))
        summaries.append(dict(**tags, menu=menu, **{k:fields[k] for k in kept}, **extra))
    print("Maximum deviations", max(r["array_diff"] for r in checks),
          max(r["score_diff"] for r in checks), split_diff, summary_diff)
    if not quick:
        save("agreement", checks)
        save("splits", details)
        save("summary", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="One split per suite, no CSV output")
    run(p.parse_args().quick)
