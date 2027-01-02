"""Post-hoc, simultaneous improvements on every nonzero option in the original E18."""
from collections import defaultdict
from check import HERE, RUNS, save, np

EPS = 1.e-9


def length(x):
    return np.linalg.norm(x, axis=-1)


def test(archive, alpha, key):
    goal = archive["truth"]*alpha
    actual, l, s = [archive[x] for x in ("actual", "L", "S")]
    for x in (actual, l, s):
        assert np.max(np.abs(x[:, 0])) < 1e-12
        x[:, 0] = 0
    gaps = [length(x-goal[:, None]) for x in (actual, l, s)]
    votes = np.arange(len(goal))
    idx_l, idx_s = [g.argmin(1) for g in gaps[1:]]
    delta = (gaps[0][votes, idx_s] - gaps[0][votes, idx_l])/length(goal)
    gain = (length(l-actual)-length(s-actual))[:, 1:]
    price_gain = (np.abs(gaps[1]-gaps[0])-np.abs(gaps[2]-gaps[0]))[:, 1:]
    cases = dict(n=len(goal))
    examples = []
    # For each direction of dominance, count outcomes of the more accurate method.
    for name, sign in (("S", 1), ("L", -1)):
        dominates = (gain*sign > EPS).all(axis=1)
        strong = dominates & (price_gain*sign > EPS).all(axis=1)
        worse, better = sign*delta>=.05, sign*delta<=-.05
        for label, group in ((name, dominates), (name+"_strong", strong)):
            cases[label] = int(group.sum())
            cases[label+"_hurt"] = int((group & worse).sum())
            cases[label+"_help"] = int((group & better).sum())
        if name=="S":
            for i in np.flatnonzero(dominates & worse):
                rank = (alpha==.5, bool(strong[i]), float(delta[i]))
                tags = dict(**key, alpha=alpha, row=i)
                values = (goal[i], actual[i], l[i], s[i])
                examples.append((rank, tags, values))
    return cases, examples


def main():
    import csv
    splits = defaultdict(list)
    candidates = []
    with (HERE / "agreement.csv").open(newline="") as f:
        models = list(csv.DictReader(f))
    assert len(models)==120
    for row in models:
        key = {k:row[k] for k in ("suite", "split", "seed", "head")}
        root = RUNS if key["suite"]=="rgb" else RUNS.parent/"E13"
        path = root / ("d{split}_s{seed}/{head}/E18.npz".format(**key))
        with np.load(path) as arc:
            for alpha in (.1, .5, 1.):
                counts, examples = test(arc, alpha, key)
                splits[key["suite"],key["head"],alpha,key["split"]].append(counts)
                candidates.extend(examples)
    group_rows, split_rows = [], []
    groups = defaultdict(list)
    for (suite,head,a,split), rows in sorted(splits.items()):
        packed = {k:sum(r[k] for r in rows) for k in rows[0]}
        split_rows.append(dict(suite=suite,head=head,alpha=a,split=split,**packed))
        groups[suite,head,a].append(packed)
    for (suite,h,a), rows in sorted(groups.items()):
        assert len(rows)==12
        totals = {k:sum(r[k] for r in rows) for k in rows[0]}
        info = dict(suite=suite, head=h, alpha=a, **totals,
                    splits_with_S_hurt=sum(r["S_hurt"]>0 for r in rows),
                    splits_with_S_strong_hurt=sum(r["S_strong_hurt"]>0 for r in rows))
        group_rows.append(info)
    save("pointwise_splits", split_rows)
    save("pointwise", group_rows)
    print("Examples", len(candidates))
    if candidates:
        rank, tags, values = max(candidates, key=lambda ex:ex[0])
        print("Selected", rank, tags)
        def scaled_xy(v, label):
            return {label+k:int(round(float(u)*1.e9)) for k,u in zip(("x", "y"),v)}
        goal, d, l, s = values
        table = [dict(**tags, k=k, **scaled_xy(goal,"G"), **scaled_xy(d[k],"D"),
                      **scaled_xy(l[k],"L"), **scaled_xy(s[k],"S")) for k in range(17)]
        save("example", table)


if __name__ == "__main__":
    main()
