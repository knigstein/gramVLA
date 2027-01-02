"""Read-only evaluation of archived E9 networks, with output in this directory only."""
from pathlib import Path
import argparse
import csv
from functools import cache
from hashlib import sha256
import json
import os
import sys
from collections import defaultdict
from statistics import median

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import torch
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
HERE = Path(__file__).resolve().parent
TOY = HERE.parents[2] / "gram-vla-toy"
RUNS = TOY / "runs/geometry/E9"
RESTORED = TOY / "runs/intervention_control/E9"
EVIDENCE = HERE.parents[1] / "predictability-vs-controllability/evidence/e9.csv"
sys.path.insert(0, str(TOY))
from gram_vla.data import generate_bundles

HEADS = ("C2_open", "Q0.25_open")
BUDGETS = {"abs": (.25, .5, 1., 2., 4., 8., 16.),
           "rel": (.005, .01, .02, .05, .1, .2, .5)}
MAIN = (("abs", 2.), ("rel", .05))
EPSILON = 1.e-4


def write(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            assert row.keys() == rows[0].keys()
            assert all(np.isfinite(x) for x in row.values() if isinstance(x, float))
            writer.writerow(row)


def med(x):
    return float(np.median(x.detach().numpy()))


def mul(m, x):
    return (m @ x.unsqueeze(-1)).squeeze(-1)


def dot(a, b):
    return (a*b).sum(-1)


def norm(x):
    return x.norm(dim=-1)


def relative(error, target):
    return float(error.norm() / target.norm())


def check(a, b, atol=1.e-10):
    err = float((a - b).abs().max())
    if not err < atol:
        raise ValueError(f"Maximum error {err} exceeds {atol}")
    return err


def folder(data, seed, head, source="auto"):
    key = f"d{data}_s{seed}"
    archived = RUNS / key / head
    rebuilt = RESTORED / key / head.removesuffix("_open")
    if source == "restored" or (source == "auto" and not (archived / "5000.pt").is_file()):
        return rebuilt
    return archived


@cache
def evidence():
    with EVIDENCE.open(newline="") as stream:
        return {(int(row["data"]), int(row["seed"]), row["head"], row["probe"]): row
                for row in csv.DictReader(stream)}


class Net:
    """Explicit Q/K/V attention and readout. Never uses E9 model or evaluation helpers."""
    def __init__(self, root, key):
        self.meta = json.loads((root / "run.json").read_text())
        self.key = key
        if "cfg" in self.meta:
            assert self.meta["job"] == ["E9", *key]
            cfg = self.meta["cfg"]
        else:
            cfg = self.meta["config"]
            assert (cfg["data_seed"],cfg["seed"],cfg["arm"]+"_open") == key
            assert self.meta["weights"] == sha256((root/"5000.pt").read_bytes()).hexdigest()
        assert (cfg["n_heads"], cfg["n_layers"], cfg["width"], cfg["rank"],
                cfg["intervene_after"], cfg["steps"]) == (4, 4, 64, 2, 2, 5000)
        self.w = {k: v.double() for k, v in torch.load(
            root / "5000.pt", map_location="cpu", weights_only=True).items()}
        self.basis = torch.stack((self.w["P_x"], self.w["P_y"]))
        self.codes = self.w["psi"][:, :2]
        self.bins = self.w["centers"]
        if "codes" in self.meta:
            check(self.codes, torch.tensor(self.meta["codes"], dtype=torch.double))
        check(self.bins, torch.linspace(-1., 1., 33, dtype=torch.double))

    def block(self, h, i):
        w = self.w
        prefix = f"blocks.{i}."
        def ln(x, name):
            return F.layer_norm(x, (64,), w[prefix+name+".weight"], w[prefix+name+".bias"])
        def linear(x, name):
            return F.linear(x, w[prefix+name+".weight"], w[prefix+name+".bias"])
        values = F.linear(ln(h, "norm1"), w[prefix+"attn.in_proj_weight"],
                          w[prefix+"attn.in_proj_bias"])
        q, k, v = values.view(len(h), 4, 3, 4, 16).permute(2, 0, 3, 1, 4)
        attention = ((q @ k.transpose(-1, -2)) * .25).softmax(-1)
        m = (attention @ v).transpose(1, 2).reshape(len(h), 4, 64)
        x = h + linear(m, "attn.out_proj")
        return x + linear(F.gelu(linear(ln(x, "norm2"), "mlp.0")), "mlp.2")

    def prefix(self, bundle):
        h = self.w["type_embed.weight"].expand(len(bundle.xy), -1, -1).clone()
        h[:, :3] += bundle.xy[:, :3].double() @ self.w["coord.weight"].T
        h[:, 3] += self.w["instr_embed.weight"][bundle.instr]
        return self.block(self.block(h, 0), 1)

    def features(self, h, perturb):
        x = torch.cat([h[:, :3], (h[:, 3] + perturb).unsqueeze(1)], dim=1)
        last = self.block(self.block(x, 2), 3)[:, 3]
        return torch.einsum("nd,adr->nar", last, self.basis)

    def action(self, h, perturb):
        return ((self.features(h, perturb) @ self.codes.T).softmax(-1) @ self.bins)

    def derivatives(self, cal, a):
        # Joint offset in calibration gives the mean transfer; independent offsets
        # in test give the action Jacobian of each scene without averaging.
        t = torch.zeros(64, dtype=torch.double)
        transfer = torch.autograd.functional.jacobian(
            lambda z: self.features(cal, z).mean(0), t)
        v = torch.zeros_like(a[:, 3], requires_grad=True)
        logits = self.features(a, v) @ self.codes.T
        p = logits.softmax(-1)
        output = p @ self.bins
        full = torch.stack([torch.autograd.grad(output[:, j].sum(), v, retain_graph=j == 0)[0]
                            for j in (0, 1)], dim=1)
        y = (p.detach() * (self.bins - output.detach().unsqueeze(-1))) @ self.codes
        approx = torch.einsum("nar,ard->nad", y, transfer)
        return output.detach(), full, approx


class Ellipse:
    """Exact local trust-region solution, via the two eigenvalues of K K^T."""
    def __init__(self, K):
        self.K = K
        self.B = K @ K.transpose(-1, -2)
        self.e, self.U = torch.linalg.eigh(self.B)
        assert bool((self.e[:, 0] > self.e[:, 1] * 1.e-12).all())

    def coords(self, goal):
        return mul(self.U.transpose(-1, -2), goal)

    def minimum(self, goal):
        return (self.coords(goal).square() / self.e).sum(1).sqrt()

    def solve(self, goal, r):
        if bool((r <= 0).any()):
            raise ValueError("Positive radii required")
        z = self.coords(goal)
        c = self.e * z.square()
        def sq(lam):
            return (c / (self.e + lam[:, None]).square()).sum(1)
        lo = torch.zeros_like(r)
        active = sq(lo) > r.square()
        # ||K^T g|| / lambda is an upper bound for the step length.
        hi = torch.where(active, c.sum(1).sqrt()/r, 0.)
        for _ in range(52):
            mid = (lo+hi)/2
            exterior = sq(mid) > r.square()
            lo = torch.where(exterior, mid, lo)
            hi = torch.where(exterior, hi, mid)
        dual = mul(self.U, z/(self.e + hi[:, None]))
        step = mul(self.K.transpose(-1, -2), dual)
        residual = goal - mul(self.K, step)
        # Convex optimality checked using stationarity, feasibility and complementarity.
        check(hi[:, None]*step, mul(self.K.transpose(-1, -2), residual), 3.e-9)
        assert float((norm(step)-r).max()) < 3.e-9
        if bool(active.any()):
            check(norm(step)[active], r[active], 3.e-9)
        return step


def validate(net, root, a, b, start, J, Jhat, patch, u, target, seed):
    pred = mul(Jhat, patch)
    replay = {pct:net.action(a, (pct/100)*patch)-start for pct in (10,100)}
    for pct, inc in replay.items():
        row = evidence()[*net.key, f"open-AB-{pct}"]
        g = (pct/100)*target
        f = (pct/100)*pred
        metrics = dict(rel=relative(inc-f,inc), goal=relative(inc-g,g),
                       rms=float(inc.norm())/np.sqrt(len(inc)),
                       rmse=float((inc-f).norm())/np.sqrt(len(inc)))
        for field, observed in metrics.items():
            assert abs(observed-float(row[field])) < 1.e-8, (net.key, pct, field, observed)
    pred_err = change_err = ""
    if (root / "angle.npz").exists():
        with np.load(root / "angle.npz") as archive:
            check(torch.from_numpy(archive["AB_truth"]), target)
            pred_err = check(pred, torch.from_numpy(archive["AB_pred"]))
            change_err = max(check(y, torch.from_numpy(archive[f"AB_{pct}"]))
                             for pct, y in replay.items())
            check(net.action(b, torch.zeros_like(patch)) - net.action(a, torch.zeros_like(patch)),
                  target + torch.from_numpy(archive["BA_base"] - archive["AB_base"]))
    z = torch.randn(patch.shape, dtype=torch.double, generator=torch.Generator().manual_seed(seed))
    errors = dict(pred_max=pred_err, change_max=change_err)
    for label, v in (("swap", u), ("random", z/norm(z)[:, None])):
        fd = (net.action(a, EPSILON*v) - net.action(a, -EPSILON*v))/(2*EPSILON)
        truth = mul(J, v)
        errors[label+"_fd_max"] = check(fd, truth, 1.e-8)
        errors[label+"_fd_rel"] = relative(fd-truth, truth)
        assert errors[label+"_fd_rel"] < 1.e-6
    return errors


def score(g, response, label):
    gap = response-g
    return {label+"_gap": relative(gap, g),
            label+"_success": float((norm(gap) <= .1*norm(g)).double().mean())}


def evaluate(data, seed, head, test, cal, source="auto"):
    root = folder(data, seed, head, source)
    ids = dict(data=data, seed=seed, head=head)
    net = Net(root, (data, seed, head))
    h = net.prefix(test)
    a, b = h[::2], h[1::2]
    patch = b[:, 3] - a[:, 3]
    u = patch/norm(patch)[:, None]
    target_a, target_b = test.action[::2].double(), test.action[1::2].double()
    target = target_b - target_a
    length = norm(a[:, 3])
    start, J, Jhat = net.derivatives(net.prefix(cal), a)
    donor = net.action(b, torch.zeros_like(patch))
    truth = Ellipse(J)
    forecast = Ellipse(Jhat)
    checks = validate(net, root, a, b, start, J, Jhat, patch, u, target, seed)
    du = mul(J, u)
    proj = truth.minimum(du)
    assert float(proj.max()) <= 1. + 1.e-10
    s = truth.e.sqrt()
    model = dict(**ids, n=len(a), h_norm_med=med(length), delta_norm_med=med(norm(patch)),
                 sigma_min_med=med(s[:, 0]), sigma_max_med=med(s[:, 1]),
                 sigma_min_min=float(s[:, 0].min()), cond_med=med(s[:, 1]/s[:, 0]),
                 cond_max=float((s[:, 1]/s[:, 0]).max()),
                 sigma_min_rel_med=med(length*s[:, 0]), sigma_max_rel_med=med(length*s[:, 1]),
                 row_projection_med=med(proj), row_fraction_med=med(proj.square()),
                 rel_pred_swap=relative(mul(Jhat-J, u), du),
                 rel_pred_operator=relative(Jhat-J, J),
                 rel_pred_fraction=relative(mul(Jhat-J, patch), mul(J, patch)),
                 **checks)
    costs, curves, actual = [], [], []
    for name, g in (("task", target), ("tenth", .1*target), ("model", donor-start),
                    ("endpoint", target_b-start)):
        assert float(norm(g).min()) > 0.
        item = dict(**ids, goal=name)
        minimum = truth.minimum(g)
        steep = mul(J.transpose(-1, -2), g)
        efficiency = dot(steep, u)/norm(steep)
        ray_length = (dot(g, du) / dot(du, du)).clamp_min(0.)
        costs.append(dict(**item, min_abs_med=med(minimum), min_rel_med=med(minimum/length),
                          min_abs_p90=float(minimum.quantile(.9)),
                          min_rel_p90=float((minimum/length).quantile(.9)),
                          projection_med=med(efficiency),
                          cosine_med=med(dot(g, du)/norm(g)/norm(du)),
                          gain_free_med=med(norm(steep)/norm(g)),
                          gain_patch_med=med(dot(g, du)/norm(g)),
                          ray_length_med=med(ray_length),
                          ray_length_over_min_med=med(ray_length/minimum),
                          free_per_unit_med=med(norm(g)/minimum)))
        for metric, values in BUDGETS.items():
            for budget in values:
                r = budget*(length if metric == "rel" else torch.ones_like(length))
                free = truth.solve(g, r)
                pred = forecast.solve(g, r)
                ray = torch.minimum(r, ray_length)[:, None] * u
                step = r[:, None] * u
                moves = {"free": free, "ray": ray, "step": step, "pred": pred}
                stats = dict(**item, metric=metric, budget=budget)
                row = dict(**stats, coverage=float((minimum <= r).double().mean()))
                nonlinear = dict(**stats)
                res = norm(mul(J, free)-g)
                for direction, v in moves.items():
                    inc = mul(J, v)
                    row.update(score(g, inc, direction))
                    assert float((res-norm(inc-g)).max()) < 1.e-9
                    if (metric, budget) in MAIN:
                        response = net.action(a, v) - start
                        nonlinear.update(score(g, response, direction))
                        nonlinear[direction+"_remainder"] = relative(response-inc, g)
                assert row["ray_gap"] <= row["step_gap"] + 1.e-10
                curves.append(row)
                if (metric, budget) in MAIN:
                    actual.append(nonlinear)
    attrs = net.meta["trunk"], net.meta["batches"], net.basis
    return (model, costs, curves, actual), attrs


def aggregate(name, rows, conditions, fields):
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in (*conditions, "data", "seed"))
        assert row["head"] not in groups[key]
        groups[key][row["head"]] = row
    summaries = []
    splits = []
    for config in sorted({key[:-2] for key in groups}):
        config_map = dict(zip(conditions, config))
        runs = {key[-2:]: pair for key, pair in groups.items() if key[:-2] == config}
        assert len(runs) == 24
        for field in fields:
            ids = dict(**config_map, field=field)
            chunks = defaultdict(list)
            for (data, seed), pair in sorted(runs.items()):
                c, q = [pair[h][field] for h in HEADS]
                chunks[data].append((c, q, q-c, q/c if c > 1.e-10 else None))
            mr = []
            for data, chunk in chunks.items():
                assert len(chunk) == 3
                c, q, diff, ratio = zip(*chunk)
                entry = dict(**ids, data=data, c=median(c), q=median(q),
                             difference=median(diff), ratio=median(ratio) if None not in ratio else "")
                splits.append(entry)
                mr.append(entry)
            valid = all(r["ratio"] != "" for r in mr)
            summaries.append(dict(**ids, c=median(r["c"] for r in mr), q=median(r["q"] for r in mr),
                                  difference=median(r["difference"] for r in mr),
                                  ratio=median(r["ratio"] for r in mr) if valid else "",
                                  diff_min=min(r["difference"] for r in mr),
                                  diff_max=max(r["difference"] for r in mr),
                                  pairs_lower=sum(row[2] < -1.e-10 for rows_ in chunks.values()
                                                  for row in rows_),
                                  splits_lower=sum(r["difference"] < -1.e-10 for r in mr),
                                  splits_higher=sum(r["difference"] > 1.e-10 for r in mr)))
    write(name+"_summary.csv", summaries)
    write(name+"_splits.csv", splits)


def run(source="auto"):
    models, costs, curves, actual = [], [], [], []
    for i in range(8):
        data = 801+i
        sets = generate_bundles(4096, 512, 128, 512, data)
        test, cal = sets["test"], sets["calibration"]
        assert bool((test.instr[::2] == 0).all()) and bool((test.instr[1::2] == 1).all())
        for seed in range(141+3*i, 144+3*i):
            for head in HEADS:
                result, attrs = evaluate(data, seed, head, test, cal, source)
                model, cost, curve, nonlinear = result
                if head == HEADS[0]:
                    ref = attrs
                else:
                    assert attrs[:2] == ref[:2] and torch.equal(attrs[2], ref[2])
                models.append(model)
                costs.extend(cost)
                curves.extend(curve)
                actual.extend(nonlinear)
        print("completed", data, flush=True)
    for name, rows in (("models", models), ("cost", costs), ("budgets", curves), ("nonlinear", actual)):
        write(name+".csv", rows)
    aggregate("models", models, [], list(models[0])[4:-6])
    aggregate("cost", costs, ["goal"], list(costs[0])[4:])
    aggregate("budgets", curves, ["goal","metric","budget"], list(curves[0])[6:])
    aggregate("nonlinear", actual, ["goal","metric","budget"], list(actual[0])[6:])
    print("models", len(models), "costs", len(costs), "budgets", len(curves), "nonlinear", len(actual))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--source", choices=("auto","archive","restored"), default="auto")
    run(args.parse_args().source)
