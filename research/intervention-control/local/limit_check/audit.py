"""Independent FP64 replay of E17a and E17b. No import of the E17 implementation."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from local import TOY, Ellipse, mul, norm, np, torch, generate_bundles
from verify_new import Network, Probe, read

if not __debug__:
    raise RuntimeError("Audit must be run with assertions enabled")

ROOT = TOY / "runs/intervention_control"
COUNTS = ("forward", "reverse", "joint", "both_pred", "C_reach", "Q_reach")


def save(path, records):
    with (OUT / path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def unit(x):
    length = norm(x)
    assert float(length.min()) > 1.e-12
    return x/length[:, None]


def point_data(split):
    sources = generate_bundles(4096, 512, 128, 512, split)
    def take(name, n):
        z = sources[name]
        return SimpleNamespace(**{k:getattr(z, k)[:2*n] for k in ("xy", "instr", "action", "scene_id")})
    return take("calibration", 128), take("test", 64)


def rgb_data(split):
    # Independent reconstruction of the selected RGB frames. Match the FP32
    # observation/command rounding before the FP64 policy.
    n = 5248
    rng = np.random.default_rng(split)
    pos = rng.uniform(-1., 1., (3*n, 3, 2))
    keep = ((pos[:, 1]-pos[:, 2])**2).sum(1) >= .25
    pos = torch.from_numpy(pos[keep][:n]).float()
    v = torch.from_numpy(rng.uniform(-.2, .2, (n, 2))).float()
    colour = torch.from_numpy(rng.uniform(.72, .98, (n, 3))).float()
    grey = torch.from_numpy(rng.uniform(-1., 1., (n, 2))).float()
    axis = torch.linspace(-1.25, 1.25, 16)
    pix = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).view(-1, 2)
    def take(start, count):
        sl = slice(start, start+count)
        def blob(p, width):
            d = p[:, None, :] - pix
            return (-d.square().sum(-1)/(2*width**2)).exp()
        back = .02 + .13*blob(grey[sl], .14)
        channels = [blob(pos[sl, obj], .113)*colour[sl, ch, None] + back
                    for ch, obj in enumerate((1, 2, 0))]
        rgb = torch.stack(channels, -1).clip(0., 1.).flatten(1)
        commands = .32*(pos[sl,1:]-pos[sl,:1]) - .45*v[sl, None]
        return SimpleNamespace(xy=torch.cat((rgb,v[sl]),1).repeat_interleave(2,0),
                               instr=torch.arange(2).repeat(count),
                               action=commands.reshape(-1,2),
                               scene_id=torch.arange(start,start+count).repeat_interleave(2))
    return take(4608,128), take(4736,64)


class RGBNetwork(Network):
    def __init__(self, folder, split, seed, head):
        self.meta = json.loads((folder/"run.json").read_text())
        assert self.meta["job"] == [split, seed, head]
        path = folder/"5000.pt"
        assert sha256(path.read_bytes()).hexdigest() == self.meta["weights"]
        raw = torch.load(path, map_location="cpu", weights_only=True)
        self.w = {k.removeprefix("policy."): v.double() for k, v in raw.items()}
        self.codes = self.w["psi"][:, :2]
        self.bins = self.w["centers"]
        self.basis = torch.stack((self.w["P_x"], self.w["P_y"]))

    def prefix(self, bundle):
        w = self.w
        frames = bundle.xy.double()
        rgb = frames[:, :-2].reshape(len(frames), 256, 3)
        weights = (rgb @ w["colour.weight"].T + w["colour.bias"]).clamp_min(0.).square()
        mass = weights.sum(1).clamp_min(1.e-8)
        xy = (weights.mT @ w["pixels"])/mass[...,None]
        h = w["type_embed.weight"].expand(len(frames), -1, -1).clone()
        h[:, :3] += xy[:, [2,0,1]] @ w["coord.weight"].T
        h[:, 0] += frames[:, -2:] @ w["velocity.weight"].T
        h[:, 3] += w["instr_embed.weight"][bundle.instr]
        return self.block(self.block(h, 0), 1)


def derivative(probe, displacement):
    x = displacement.detach().requires_grad_()
    y = probe.act(x)
    jac = torch.stack([torch.autograd.grad(axis.sum(), x, retain_graph=j == 0)[0]
                       for j, axis in enumerate(y.unbind(-1))], 1)
    return y.detach(), jac


def finite_check(probe, goal, step):
    # Recompute three finite relinearizations with the 2x2 eigensolver.
    radius = torch.full_like(norm(goal), .01)
    x = step
    for _ in range(3):
        y, K = derivative(probe, x)
        full = Ellipse(K).solve(goal-y+mul(K,x), radius)
        options = [x, full, (x+full)/2, .75*x+.25*full]
        residuals = torch.stack([norm(probe.act(z)-goal) for z in options], 1)
        x = torch.stack(options, 1)[torch.arange(len(x)),residuals.argmin(1)]
    assert float((norm(x)-radius).max()) < 1.e-11
    return norm(probe.act(x)-goal)/norm(goal)


class Check:
    def __init__(self, suite, split, seed, head, net, folder, cal, test):
        self.key = dict(suite=suite, split=split, seed=seed, head=head)
        transfer = net.transfer(net.prefix(cal))
        hidden = net.prefix(test)
        self.p = Probe(net, hidden[::2], transfer)
        self.swap = unit(hidden[1::2,3]-hidden[::2,3])
        self.truth = test.action[1::2].double() - test.action[::2].double()
        self.K = self.p.jac()
        self.ell = Ellipse(self.K)
        self.length = self.p.scale
        self.metrics = {}
        with np.load(folder/"E14.npz") as old:
            for k, v in dict(ids=test.scene_id[::2], truth=self.truth, K=self.K, mean=self.p.Khat,
                             swap=self.swap, length=self.length).items():
                self.compare("E14_"+k, v, old["s_"+k])
            self.previous = {b:torch.from_numpy(old[f"tenth_{b}_search_x"])
                             for b in ("absolute", "relative")}
        with np.load(folder/"E17.npz") as saved:
            self.saved = {k:torch.from_numpy(saved[k]) for k in saved.files}

    def compare(self, field, x, y, tol=1.e-9):
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y)
        if isinstance(x, torch.Tensor):
            assert x.shape == y.shape
            diff = float((x-y).abs().max())
        else:
            diff = abs(float(x)-float(y))
        assert diff < tol, (self.key, field, diff, tol)
        self.metrics[field] = max(self.metrics.get(field, 0.), diff)

    def search(self, archive):
        g = self.truth*.1
        for budget, radius in (("absolute", torch.full_like(self.length, 2.)),
                               ("relative", .05*self.length)):
            data = archive.pop((self.key["head"],budget))
            values = {}
            gaps = []
            for label, x in (("old", self.previous[budget]), ("new", self.saved[budget+"_x"])):
                self.compare("E17a_excess", float((norm(x)-radius).clamp_min(0.).max()), 0.)
                y, K = derivative(self.p, x)
                gap = norm(y-g)
                gaps.append(gap)
                if label == "new":
                    self.compare("E17a_forward", y, self.saved[budget+"_y"])
                    values["success"] = float((gap <= .1*norm(g)).double().mean())
                # Independently use a spectral norm and direct radial rescaling.
                largest = torch.linalg.matrix_norm(K, ord=2).square()
                proposal = x - mul(K.mT, y-g)/largest[:,None]
                projection = proposal/(norm(proposal)/radius).clamp_min(1.)[:,None]
                pg = norm(x-projection)/radius
                values[label+"_pg_max"] = float(pg.max())
                values[label+"_pg_p90"] = float(pg.quantile(.9))
            self.compare("E17a_worse", float((gaps[1]-gaps[0]).clamp_min(0.).max()), 0.)
            ratio = float(gaps[1].norm()/gaps[0].norm())
            values.update(prev_gap=float(gaps[0].norm()/g.norm()), new_gap=float(gaps[1].norm()/g.norm()),
                          ratio=ratio, gain_over_1=int(ratio < .99))
            for k, value in values.items():
                name = "pg" if "_pg_" in k else "gap" if k.endswith("_gap") else "other"
                self.compare("E17a_"+name, value, data[k])

    def local(self):
        u = unit(self.truth)
        slope = mul(self.K, self.swap)
        diff = norm(mul(self.p.Khat-self.K, self.swap))
        assert float(norm(slope).min()) > 1.e-12
        s = self.swap*.0001
        fd = (self.p.act(s)-self.p.act(-s))/.0002
        err = float((fd-slope).norm()/slope.norm())
        assert err < 1.e-6
        self.metrics["fd_relative"] = err
        one = torch.ones_like(self.length)
        fields = {}
        for budget, factor, scales in (("absolute", one, (.005,.01,.02)),
                                       ("relative", self.length, (.125,.25,.5))):
            for scale in scales:
                goal = scale*u
                x = self.ell.solve(goal, factor)
                item = dict(cost=self.ell.minimum(goal)/factor, gap=norm(mul(self.K,x)-goal)/scale,
                            ae=diff*factor, relative=diff/norm(slope))
                if budget == "absolute":
                    item["finite"] = finite_check(self.p, .01*goal, .01*x)
                for k,v in item.items():
                    self.compare("E17b_"+k, v, self.saved[f"{budget}_{scale}_{k}"],
                                 1.e-7 if k == "finite" else 1.e-9)
                fields[budget,scale] = item
        return fields


def count(x):
    return int(x.count_nonzero())


def rms(x):
    return float(x.square().mean().sqrt())


def analyze(check, first, other, archive):
    rows = []
    for (budget, scale), c in first.items():
        q = other[budget, scale]
        f = (c["cost"] < .99) & (q["cost"] > 1.01)
        r = (c["cost"] > 1.01) & (q["cost"] < .99)
        p = (c["ae"] > q["ae"]) & (c["relative"] > q["relative"])
        assert bool((c["gap"][f] < q["gap"][f]).all())
        assert bool((q["gap"][r] < c["gap"][r]).all())
        values = dict(forward=count(f), reverse=count(r), joint=count(f & p), both_pred=count(p),
                      C_reach=count(c["cost"] < .99), Q_reach=count(q["cost"] < .99),
                      C_error=rms(c["gap"]), Q_error=rms(q["gap"]))
        if budget == "absolute":
            ok = (c["finite"] < .00001) & (q["finite"] > .001)
            values.update(finite_support=count(f & ok), C_finite=rms(c["finite"]),
                          Q_finite=rms(q["finite"]))
        else:
            values.update(finite_support="", C_finite="", Q_finite="")
        data = archive.pop((check.key["head"],budget,scale))
        assert int(data["n"]) == 64
        for k, value in values.items():
            if value == "":
                assert data[k] == ""
            else:
                check.compare("E17b_split", value, data[k], 1.e-7)
        rows.append(dict(**check.key, budget=budget, scale=scale, **values))
    return rows


def summarize(suite, rows):
    ref = OUT.parents[1]/"results/E17"/suite/"summary.csv"
    groups = {(r["head"],r["budget"],r["scale"]) for r in rows}
    summary = {}
    for h,b,s in sorted(groups):
        items = [r for r in rows if (r["head"],r["budget"],r["scale"]) == (h,b,s)]
        assert len(items) == 12
        fields = {}
        for k in COUNTS:
            a = [r[k] for r in items]
            fields[k],fields[k+"_total"] = median(a)/64,sum(a)
        for k in ("C_error","Q_error"):
            fields[k] = median(r[k] for r in items)
        fields["finite_support_total"] = sum(r["finite_support"] for r in items) if b=="absolute" else ""
        summary[h,b,s] = fields
    for r in read(ref):
        fields = summary.pop((r["head"],r["budget"],float(r["scale"])))
        for k,v in fields.items():
            if v == "":
                assert r[k] == ""
            else:
                assert abs(float(r[k])-v) < 1.e-9
    assert not summary


def run(suite, one=False):
    rgb = suite == "rgb"
    checks, pairs = [], []
    for i in range(1 if one else 12):
        split, seed = (1601+i,341+2*i) if rgb else (1301+i,241+3*i)
        cal, test = (rgb_data if rgb else point_data)(split)
        directory = ROOT / ("E16" if rgb else "E13") / f"d{split}_s{seed}"
        a = {(r["head"],r["budget"]): r for r in read(directory/"check_search.csv")}
        b = {(r["head"],r["budget"],float(r["scale"])): r for r in read(directory/"E17.csv")}
        heads = ("C2","Q0.25") if rgb else ("C2","Q0.25","Qbase")
        assert len(a) == 2*len(heads) and len(b) == 6*(len(heads)-1)
        for head in heads:
            root = directory/head
            net = (RGBNetwork if rgb else Network)(root, split, seed, head)
            current = Check(suite, split, seed, head, net, root, cal, test)
            current.search(a)
            fields = current.local()
            if head == "C2":
                first = fields
                current.metrics["E17b_split"] = ""
            else:
                pairs.extend(analyze(current, first, fields, b))
            checks.append(dict(**current.key, **current.metrics))
        assert not a and not b
        print("verified", suite, split, flush=True)
    if not one:
        summarize(suite, pairs)
        save(suite+"_checks.csv",checks)
        save(suite+"_pairs.csv",pairs)
    for k in checks[0]:
        if k.startswith(("E14","E17","fd_")):
            print(k, max(r[k] for r in checks if r[k] != ""))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("suite", choices=("point","rgb"))
    args.add_argument("--one", action="store_true", help="One split without writing outputs.")
    opts = args.parse_args()
    run(opts.suite, opts.one)
