"""Reconstruct E16 from state dictionaries. No imports of project modules."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from statistics import median

for variable in ("VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import torch as t

t.set_num_threads(1)
HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "gram-vla-toy/runs/intervention_control/E16"
REPORT = HERE.parent / "results/E16"
METHODS = ("A", "B", "full", "mean_abs", "mean_rel", "local_abs", "local_rel")
AXIS = t.linspace(-1.25, 1.25, 16, dtype=t.float32)
GRID = t.stack(t.meshgrid(AXIS, AXIS, indexing="ij"), dim=-1).reshape(-1, 2)


@lru_cache(None)
def table(name):
    with (REPORT / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def find(name, **key):
    row, = [r for r in table(name) if all(r[k] == str(v) for k, v in key.items())]
    return row


def write(name, rows):
    with (HERE / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def err(a, b, tol=1e-9):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    m = float(np.abs(a-b).max())
    assert m < tol, (m, tol)
    return m


def check_row(name, key, values):
    row = find(name, **key)
    return max(err(float(v), float(row[k])) for k, v in values.items())


def norm(a):
    return t.linalg.vector_norm(a, dim=-1)


def rms(a):
    return float(norm(a).square().mean().sqrt())


def fraction(mask):
    return float(mask.double().mean())


def generate(seed, n):
    r = np.random.default_rng(seed)
    candidates = 2*r.random((3*n, 3, 2)) - 1
    eligible = ((candidates[:, 2]-candidates[:, 1])**2).sum(-1) >= .25
    pos = candidates[eligible][:n]
    assert len(pos) == n
    v = r.uniform(-.2, .2, size=(n, 2))
    rgb = r.uniform(.72, .98, size=(n, 3))
    noise = r.uniform(-1., 1., size=(n, 2))
    return tuple(t.as_tensor(a, dtype=t.float32) for a in (pos, v, rgb, noise))


def draw(pos, light, distractor):
    # Four Gaussians on the same lattice. RGB = targets A/B and robot, plus grey.
    xy = t.cat((pos[:, 1:], pos[:, :1], distractor.unsqueeze(1)), dim=1)
    d2 = (xy[:, :, None, :]-GRID.to(xy)).square().sum(-1)
    colors = (-d2[:, :3] / (2*.113**2)).exp() * light[:, :, None]
    bg = .02 + .13*(-d2[:, 3:] / (2*.14**2)).exp()
    return (colors + bg).clip(0, 1).double()


class Policy:
    def __init__(self, root, key, *, point=False):
        path = root / "5000.pt"
        training = "../training" if point else "training"
        assert sha256(path.read_bytes()).hexdigest() == find(training, **key)["weights"]
        self.w = {k.removeprefix("policy."): v.double() for k, v in
                  t.load(path, weights_only=True, map_location="cpu").items()}
        if not point:
            err(self.w["pixels"], GRID)
        self.c = self.w["centers"]
        err(self.c, t.arange(-16, 17)/16)
        self.basis = t.cat((self.w["P_x"], self.w["P_y"]), dim=1)
        err(self.basis.T @ self.basis, t.eye(4), 1e-6)
        self.codes = self.w["psi"][:, :2]
        angle = np.pi*(self.c+1)/2
        ref = t.stack((angle.cos(), angle.sin()), dim=-1) / (1+.25+.0625)**.5
        if key["head"] == "Q0.25":
            quad = t.stack((-self.c, -.25*self.c**2), dim=-1)
            ref = quad * (ref-ref.mean(0)).norm() / (quad-quad.mean(0)).norm()
        err(self.codes, ref, 1e-6)

    def locate(self, frame):
        z = self.w["colour.weight"] @ frame + self.w["colour.bias"][:, None]
        weights = z.clamp_min(0).square()
        total = weights.sum(-1, keepdim=True)
        assert (total > 1e-8).all()
        return ((weights/total) @ GRID.double()).roll(1, dims=1)

    def block(self, x, i):
        prefix = f"blocks.{i}."
        def get(k):
            return self.w[prefix+k]

        def layernorm(name, y):
            z = y - y.mean(-1, keepdim=True)
            normed = z / (z.square().mean(-1, keepdim=True)+1e-5).sqrt()
            return normed * get(name+".weight") + get(name+".bias")

        def affine(name, y):
            return y @ get(name+".weight").T + get(name+".bias")

        proj = layernorm("norm1", x) @ get("attn.in_proj_weight").T + get("attn.in_proj_bias")
        q, k, v = proj.view(-1, 4, 3, 4, 16).permute(2, 0, 3, 1, 4)
        a = t.softmax((q*.25) @ k.mT, dim=3)
        z = (a @ v).transpose(1, 2).reshape(-1, 4, 64)
        y = x + affine("attn.out_proj", z)
        v = affine("mlp.0", layernorm("norm2", y))
        return y + affine("mlp.2", .5*v*(1+t.erf(v/2**.5)))

    def prefix(self, xy, v):
        coords = xy @ self.w["coord.weight"].T
        if v is not None:
            coords[:, 0] += v.double() @ self.w["velocity.weight"].T
        # Instruction-major order, not interleaved.
        choices = self.w["instr_embed.weight"].repeat_interleave(len(xy), 0)
        slots = t.cat((coords.repeat(2, 1, 1), choices[:, None]), dim=1)
        h = slots + self.w["type_embed.weight"]
        return self.block(self.block(h, 0), 1)

    def features(self, h):
        return self.block(self.block(h, 2), 3)[:, 3] @ self.basis

    def output(self, h):
        features = self.features(h).reshape(-1, 2, 2)
        p = (features @ self.codes.T).softmax(dim=-1)
        return p @ self.c

    def calibrate(self, h):
        # Distinct gradients for all 256 instruction tokens before averaging.
        x = h.detach().requires_grad_(True)
        f = self.features(x).sum(0)
        gradients = [t.autograd.grad(y, x, retain_graph=True)[0][:, 3] for y in f]
        self.transfer = t.stack(gradients).mean(1).view(2, 2, 64)

    def predictor(self, h):
        f = self.features(h).view(-1, 2, 2)
        logits = f @ self.codes.T
        p = logits.softmax(-1)
        a = p @ self.c
        # Sensitivity = covariance between centers and the two bin codes.
        cov = p @ (self.c[:, None]*self.codes) - a.unsqueeze(2) * (p @ self.codes)
        matrix = t.einsum("niq,iqd->nid", cov, self.transfer)
        return a, matrix, logits

    def local(self, h):
        x = h.detach().requires_grad_(True)
        p = self.output(x)
        gradients = [t.autograd.grad(y, x, retain_graph=True)[0][:, 3] for y in p.sum(0)]
        return p.detach(), t.stack(gradients, 1)

    def patch(self, h, d):
        x = h.clone()
        x[:, 3] += d
        return self.output(x)


def solve(k, goal, b):
    """Direct adjugate of the two-dimensional dual matrix. No SVD or eigensolver."""
    g, h = goal.unbind(1)
    m = k @ k.mT
    a, c, d = m[:, 0, 0], m[:, 1, 1], m[:, 0, 1]
    assert (a*c > d*d).all()

    def dual(z):
        det = (a+z)*(c+z)-d.square()
        return ((c+z)*g-d*h)/det, ((a+z)*h-d*g)/det

    def outside(z):
        p, q = dual(z)
        return a*p*p + 2*d*p*q + c*q*q > b*b

    lo = t.zeros_like(b)
    hi = ((a+c).sqrt()*norm(goal)/b) * outside(lo)
    for _ in range(54):
        mid = (lo+hi)*.5
        too_far = outside(mid)
        lo = t.where(too_far, mid, lo)
        hi = t.where(too_far, hi, mid)
    p, q = dual(hi)
    x = k[:, 0]*p[:, None] + k[:, 1]*q[:, None]
    assert (norm(x) <= b + 1e-9).all()
    residual = (k @ x.unsqueeze(2)).squeeze(2) - goal
    stationarity = (k.mT @ residual.unsqueeze(2)).squeeze(2) + hi[:, None]*x
    err(stationarity, t.zeros_like(x))
    return x


def static(model, split, key, root):
    p, v, gain, noise = [u[-640:] for u in generate(split, 5248)]
    xy = model.locate(draw(p, gain, noise))
    h = model.prefix(xy, v)
    a, b = h.chunk(2)
    model.calibrate(t.cat((a[:128], b[:128])))
    a, b = a[128:], b[128:]
    xy, v, p = xy[128:], v[128:], p[128:]
    targets = .32*(p[:, 1:] - p[:, 0:1]) - .45*v[:, None]
    truth = t.cat(targets.double().unbind(1))
    assert (norm(truth[:512]-truth[512:]) >= .16).all()
    out = model.output(t.cat((a, b)))
    position = float((xy-p).abs().mean())
    mae = float((truth-out).abs().mean())
    shuffled = model.output(model.prefix(xy.roll(1, dims=0), v))
    still = model.output(model.prefix(xy, t.zeros_like(v)))
    inputs = dict(position_mae=position, ordinary_mae=mae, instr_rms=rms(out[:512]-out[512:]),
                  shuffled_mae=float((truth-shuffled).abs().mean()),
                  zero_vel_mae=float((truth-still).abs().mean()))
    diffs = dict(input_diff=check_row("inputs", key, inputs),
                 pred_diff=0., output_diff=0., score_diff=0., search_diff=0.)
    summary, indiv = {}, {}
    y_a, y_b = truth.chunk(2)
    with np.load(root/"E13.npz") as cache:
        for direction, start, end, goal_a, goal_b in (("AB", a, b, y_a, y_b), ("BA", b, a, y_b, y_a)):
            baseline, matrix, z = model.predictor(start)
            delta = end[:, 3]-start[:, 3]
            token_len = norm(start[:, 3])
            for budget in ("abs2", "rel05", "tenth", "full"):
                x = delta
                if budget in ("abs2", "rel05"):
                    x = x/norm(x)[:, None]
                    x *= 2 if budget == "abs2" else .05*token_len[:, None]
                elif budget == "tenth":
                    x = x*.1
                g = (goal_b-goal_a) * (1 if budget == "full" else .1)
                d = model.patch(start, x) - baseline
                f = t.einsum("nid,nd->ni", matrix, x)
                dz = t.einsum("iqd,nd->niq", model.transfer, x) @ model.codes.T
                nonlin = (z+dz).softmax(-1) @ model.c - baseline
                prefix = f"{direction}_{budget}_"
                diffs["pred_diff"] = max(diffs["pred_diff"], err(f, cache[prefix+"pred"]),
                                         err(nonlin, cache[prefix+"head"]))
                diffs["output_diff"] = max(diffs["output_diff"], err(g, cache[prefix+"goal"]),
                                           err(d, cache[prefix+"actual"]), err(norm(x), cache[prefix+"size"]))
                scores = dict(mae=mae, pred=rms(f-d)/rms(d), rmse=rms(f-d), rms=rms(d),
                              goal=rms(d-g)/rms(g), endpoint=rms(baseline-goal_a+d-g),
                              head_pred=rms(nonlin-d)/rms(d), head_rmse=rms(nonlin-d),
                              error_rms=rms(d-g), success=fraction(norm(d-g) <= .1*norm(g)),
                              size=float(norm(x).mean()), relative_size=float((norm(x)/token_len).mean()))
                tags = dict(**key, direction=direction, budget=budget)
                diffs["score_diff"] = max(diffs["score_diff"], check_row("E13/models", tags, scores))
                if direction == "AB" and budget == "abs2":
                    summary.update(scores)
                    assert (norm(d)>1e-12).all()
                    indiv = dict(abs=norm(f-d), rel=norm(f-d)/norm(d), miss=norm(d-g))
    with np.load(root/"E14.npz") as cache:
        goal = .1*(y_b-y_a)[:64]
        h = a[:64]
        baseline, local = model.local(h)
        _, linear, _ = model.predictor(h)
        err(local, cache["s_K"])
        err(linear, cache["s_mean"])
        for budget, bnd in (("absolute", t.full((64,), 2., dtype=t.double)), ("relative", .05*norm(h[:, 3]))):
            name = "tenth_" + budget + "_"
            for label, k in (("mean", linear), ("local", local), ("search", None)):
                x = t.as_tensor(cache[name+label+"_x"])
                assert (norm(x) <= bnd+1e-10).all()
                if k is not None:
                    diffs["search_diff"] = max(diffs["search_diff"], err(x, solve(k, goal, bnd)))
                d = model.patch(h, x) - baseline
                gap = rms(d-goal)/rms(goal)
                tags = dict(**key, target="tenth", budget=budget, method=label)
                diffs["search_diff"] = max(diffs["search_diff"], err(d, cache[name+label+"_y"]),
                                           check_row("E14/models", tags, dict(goal=gap)))
                if label == "search":
                    summary[budget] = gap
    return diffs, summary, indiv


def command(model, method, image, v):
    a, b = model.prefix(model.locate(image), v).chunk(2)
    if method in ("A", "B"):
        return model.output(a if method == "A" else b)
    if method == "full":
        return model.output(t.cat((a[:, :3], b[:, 3:]), dim=1))
    if method.startswith("local"):
        y, m = model.local(a)
    else:
        y, m, _ = model.predictor(a)
    bnd = .2*norm(a[:, 3]) if method.endswith("rel") else t.full_like(v[:, 0], 8.)
    x = solve(m, model.output(b)-y, bnd)
    return model.patch(a, x)


def rollout(model, method, init, cap):
    positions, v, gain, grey = init
    x = positions[:, 0]
    goal = positions[:, 2]
    xs, commands, walls, fast = [], [], [], []
    for step in range(10):
        fast.append((v.abs()>.2).any(-1))
        if method == "ideal":
            u = .32*(goal-x)-.45*v
        else:
            pos = t.stack((x, positions[:, 1], goal), dim=1)
            u = command(model, method, draw(pos, gain, grey), v)
        v = u+.65*v
        if cap:
            v = v.clip(-.2, .2)
        x = x + v
        wall = (x>1.) | (x< -1.)
        x = x.clip(-1., 1.)
        v = v.masked_fill(wall, 0.)
        xs.append(x)
        commands.append(u)
        walls.append(wall.any(-1))
    return t.stack(xs), t.stack(commands), t.stack(walls), t.stack(fast)


def feedback(model, key, root):
    init = tuple(a.double() for a in generate(key["split"]+20000, 128))
    rows = []
    diffs = dict(cmd_diff=0., trajectory_diff=0., feedback_diff=0.)
    with np.load(root / "feedback.npz") as cache:
        for x, name in zip(init, ("original", "speed", "gain", "grey")):
            err(x, cache[name])
        for cap in (False, True):
            reference = rollout(model, "ideal", init, cap)[0]
            if not cap:
                diffs["trajectory_diff"] = err(reference, cache["ideal"])
            for method in METHODS:
                pos, u, clipped, fast = rollout(model, method, init, cap)
                final = norm(pos[-1]-init[0][:, 2])
                scores = dict(track=rms(pos-reference), end=float(final.mean()),
                              success=fraction(final <= .05), clip=fraction(clipped))
                if not cap:
                    diffs["cmd_diff"] = max(diffs["cmd_diff"], err(u, cache[method+"_u"]))
                    diffs["trajectory_diff"] = max(diffs["trajectory_diff"], err(pos, cache[method]))
                    diffs["feedback_diff"] = max(diffs["feedback_diff"],
                        check_row("feedback", dict(**key, method=method), scores))
                else:
                    assert not fast.any()
                rows.append(dict(**key, capped=int(cap), method=method, n=len(final),
                                 out_of_range=int(fast.any(0).sum()), hits=int((final<=.05).sum()),
                                 **scores))
    return diffs, rows


def one(split, seed, head):
    key = dict(split=split, seed=seed, head=head)
    root = RUNS / f"d{split}_s{seed}" / head
    net = Policy(root, key)
    diffs, summary, individual = static(net, split, key, root)
    closed, rows = feedback(net, key, root)
    return dict(**key, **diffs, **closed), summary, individual, rows


def paired(jobs):
    checks, outcomes, details, trajectory = [], [], [], []
    ratios = ("pred", "rmse", "rms", "goal", "absolute", "relative")
    for split in jobs:
        estimates, joint, n = [], 0, 0
        for seed in range(341+2*(split-1601), 343+2*(split-1601)):
            pair = []
            for head in ("C2", "Q0.25"):
                deviations, metrics, scenes, rows = one(split, seed, head)
                checks.append(deviations)
                trajectory.extend(rows)
                pair.append((metrics, scenes))
                print(split, seed, head, "ok", flush=True)
            (c, ci), (q, qi) = pair
            improve = (qi["rel"] < ci["rel"]) & (qi["abs"] < ci["abs"])
            joint += int((improve & (qi["miss"] > ci["miss"])).sum())
            n += len(improve)
            estimates.append(dict(max_mae=max(c["mae"], q["mae"]), **{k:q[k]/c[k] for k in ratios}))
        scores = {k:median(r[k] for r in estimates) for k in ratios}
        check_row("E13/splits", dict(direction="AB", budget="abs2", split=split),
                  {k:scores[k] for k in ratios[:4]})
        for budget in ratios[4:]:
            check_row("E14/splits", dict(target="tenth", budget=budget, method="search",
                      comparison="heads", split=split, head="Q0.25"), dict(goal=scores[budget]))
        peak = max(r["max_mae"] for r in estimates)
        main = peak<=.03 and scores["pred"]<=.9 and scores["rmse"]<1 and scores["goal"]>=1.1
        reversal = scores["absolute"]>1 and scores["relative"]<1
        outcomes.append(dict(split=split, **scores, max_mae=peak, H16=int(main),
                             reversal=int(reversal), joint=joint, n=n))
    for capped in (0, 1):
        for method in METHODS:
            results = [r for r in trajectory if r["method"]==method and r["capped"]==capped]
            assert len(results) == 4*len(jobs)
            split_rows = []
            for split in jobs:
                rows = [r for r in results if r["split"]==split]
                c, q = [[r for r in rows if r["head"]==head] for head in ("C2", "Q0.25")]
                assert [r["seed"] for r in c] == [r["seed"] for r in q]
                summary = {}
                for k in ("track", "end", "success", "clip"):
                    summary[k+"_C2"] = median(r[k] for r in c)
                    summary[k+"_Q"] = median(r[k] for r in q)
                    if k in ("track", "end"):
                        summary[k+"_ratio"] = median(y[k]/x[k] for x, y in zip(c, q))
                    else:
                        summary[k+"_diff"] = median(y[k]-x[k] for x, y in zip(c, q))
                if not capped:
                    check_row("feedback_splits", dict(method=method, split=split), summary)
                split_rows.append(summary)
            totals = {k:sum(r[k] for r in results) for k in ("hits", "out_of_range", "n")}
            scores = {k:median(r[k] for r in split_rows) for k in split_rows[0]}
            if not capped and len(jobs)==12:
                check_row("feedback_summary", dict(method=method), scores)
            details.append(dict(capped=capped, method=method, **totals, **scores))
    print("H16, reversal, scene counts, cases", [sum(r[k] for r in outcomes)
                                              for k in ("H16", "reversal", "joint", "n")])
    for k in ratios:
        print(k, median(r[k] for r in outcomes))
    print("Max deviations", {k:max(r[k] for r in checks) for k in checks[0] if k.endswith("_diff")})
    for r in details:
        print(r["capped"], r["method"], r["hits"], r["out_of_range"], r["end_ratio"])
    if len(jobs) == 12:
        write("agreement", checks)
        write("gates", outcomes)
        write("feedback", details)
        write("speed_control", [r for r in trajectory if r["capped"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="One split without writing CSV files")
    opts = parser.parse_args()
    paired(range(1601, 1602 if opts.quick else 1613))
