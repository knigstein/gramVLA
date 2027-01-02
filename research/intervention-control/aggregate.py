"""Aggregate coupled observations by initialization, then resample entire data splits."""
from collections import defaultdict
import argparse
from common import HERE, np, read, write

SCHEMAS = {"E13": ("direction", "budget"), "E14": ("target", "budget", "method"),
           "E15": ("metric", "pct", "method")}
FIELDS = ("mae", "pred", "rmse", "head_pred", "head_rmse", "goal", "endpoint", "rms",
          "success", "size", "relative_size", "linear_gap", "used", "budget_mean",
          "required_med", "op_error", "cost_check", "delta_check", "output_check")
SEED = 20270102


def interval(x):
    rng = np.random.default_rng(SEED)
    stats = np.median(x[rng.integers(len(x), size=(20000, len(x)))], axis=1)
    return np.quantile(stats, [.025, .975])


def ratio(v, c, field):
    return v-c if field == "success" else v / max(c, 1.e-12)


def h13(r):
    return int(r["pred"] <= .90 and r["rmse"] < 1 and r["goal"] >= 1.10)


def combine(rows, schema, expected=None, repeats=3, reference="C2"):
    """No division of marginal medians. Bootstrap over splits, not checkpoints."""
    index = {}
    names = [k for k in FIELDS if k in rows[0]]
    conds = set()
    ids = set()
    heads = set()
    for r in rows:
        cond = tuple(r[k] for k in schema)
        key = (int(r["split"]), int(r["seed"]))
        head = r["head"]
        assert (cond, key, head) not in index
        index[cond, key, head] = {f: float(r[f]) for f in names}
        conds.add(cond)
        ids.add(key)
        heads.add(head)
    assert len(index) == len(conds)*len(ids)*len(heads)
    if expected is not None:
        assert len({s for s, _ in ids}) == expected
    pairs, clusters, effects, raw = [], [], [], []
    for cond in sorted(conds):
        attrs = dict(zip(schema, cond))
        for head in sorted(heads):
            by_split = defaultdict(list)
            for key in sorted(ids):
                by_split[key[0]].append(index[cond, key, head])
            assert all(len(block) == repeats for block in by_split.values())
            raw.append(dict(**attrs, head=head, **{k:np.median([
                np.median([r[k] for r in batch]) for batch in by_split.values()]) for k in names}))
            refs = []
            if head != reference:
                refs.append((reference, cond, "heads"))
            if "method" in schema and attrs["method"] != "swap":
                baseline = list(cond)
                baseline[schema.index("method")] = "swap"
                refs.append((head, tuple(baseline), "vs_swap"))
            for ref, c0, test in refs:
                tag = dict(**attrs, head=head, reference=ref, comparison=test)
                by_split = defaultdict(list)
                pp = []
                for key in sorted(ids):
                    v, c = index[cond, key, head], index[c0, key, ref]
                    x = {f:ratio(v[f],c[f],f) for f in names}
                    if min(v["goal"],c["goal"]) < 1.e-5 and max(v["goal"],c["goal"]) < 1.e-5:
                        x["goal"] = 1.
                    row = dict(**tag, split=key[0], seed=key[1], **x)
                    pp.append(row)
                    pairs.append(row)
                    by_split[key[0]].append(row)
                block = []
                for split, vals in by_split.items():
                    row = dict(**tag, split=split, **{k:np.median([r[k] for r in vals]) for k in names})
                    clusters.append(row)
                    block.append(row)
                vals = {k:np.array([r[k] for r in block]) for k in names}
                result = dict(**tag, **{k:np.median(x) for k,x in vals.items()})
                for name in ("pred", "goal", "rmse", "success"):
                    result[name + "_lo"], result[name + "_hi"] = interval(vals[name])
                for label, group in [("pairs", pp), ("splits", block)]:
                    result[label] = len(group)
                    result[label+"_prediction_better"] = sum(r["pred"]<1 and r["rmse"]<1 for r in group)
                    result[label+"_opposite"] = sum(r["pred"]<1 and r["rmse"]<1 and r["goal"]>1 for r in group)
                    result[label+"_threshold"] = sum(map(h13,group))
                    result[label+"_goal_worse10"] = sum(r["goal"]>=1.1 for r in group)
                    result[label+"_goal_better25"] = sum(r["goal"]<=.75 for r in group)
                    if "mae" in names:
                        result[label+"_mae_worse5"] = sum(r["mae"]>1.05 for r in group)
                effects.append(result)
    return dict(pairs=pairs, splits=clusters, effects=effects, heads=raw)


def h14_counts(clusters, heads=("C2","Q0.25")):
    groups = defaultdict(dict)
    for row in clusters:
        if row["comparison"]=="vs_swap" and row["method"]=="search":
            groups[row["target"], row["budget"], row["split"]][row["head"]] = row["goal"]
    return [dict(target=target, budget=budget, split=split, **group,
                 joint=int(all(group[h]<=.75 for h in heads)))
            for (target, budget, split),group in groups.items()]


def summarize(directory, phase, splits=12, repeats=3):
    rows = read(directory/"models.csv")
    summary = combine(rows, SCHEMAS[phase], splits, repeats)
    if phase == "E14":
        summary["joint"] = h14_counts(summary["splits"])
    for filename, table in summary.items():
        write(directory / (filename+".csv"),table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phases", choices=tuple(SCHEMAS), nargs="+")
    for phase in p.parse_args().phases:
        summarize(HERE/"results"/phase,phase)
