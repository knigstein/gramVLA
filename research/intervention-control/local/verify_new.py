"""Independent audit of E13/14/15. Reads weights, NPZ and CSV without replacing them.

Uses the E9 direct QKV implementation in local.py and an eigensystem-based ball
solver. For E15 uses an SVD factor of the observations, not their sample Gram.
"""
import argparse
import csv
from hashlib import sha256
import json
from math import sqrt

from local import HERE, TOY, Net, Ellipse, np, torch, norm, mul, generate_bundles, write

ROOT = TOY / "runs/intervention_control/E13"
METHODS = ("swap", "mean", "local", "best_start", "search")


def rms(x):
    return float(x.norm())/sqrt(len(x))


def frac(difference, scale):
    return float(difference.norm())/max(1.e-12, float(scale.norm()))


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class Network(Net):
    def __init__(self, root, split, seed, arm):
        self.meta = json.loads((root / "run.json").read_text())
        cfg = self.meta["config"]
        assert (cfg["data_seed"], cfg["seed"], cfg["arm"]) == (split, seed, arm)
        assert (cfg["n_heads"], cfg["n_layers"], cfg["width"], cfg["rank"],
                cfg["intervene_after"], cfg["steps"]) == (4, 4, 64, 2, 2, 5000)
        path = root / "5000.pt"
        assert sha256(path.read_bytes()).hexdigest() == self.meta["weights"]
        self.w = {k: v.double() for k, v in torch.load(
            path, map_location="cpu", weights_only=True).items()}
        self.basis = torch.stack((self.w["P_x"], self.w["P_y"]))
        self.codes = self.w["psi"][:, :2]
        self.bins = self.w["centers"]
        a = self.bins
        assert torch.equal(a, torch.arange(-16,17,dtype=torch.double)/16)
        def centered(y):
            return y-y.mean(0)
        ref = torch.stack((-(a*torch.pi/2).sin(), (a*torch.pi/2).cos()), 1)/sqrt(1+.5**2+.25**2)
        source = torch.stack((-a, -a.square()), 1)
        if arm == "Qbase":
            ref = source*(centered(ref).norm(dim=0)/centered(source).norm(dim=0))
        elif arm == "Q0.25":
            source[:,1] *= .25
            ref = source*(centered(ref).norm()/centered(source).norm())
        else:
            assert arm == "C2"
        torch.testing.assert_close(self.codes, ref, rtol=0, atol=5.e-7)

    def transfer(self, cal):
        # Independent offsets and separate reverse passes on the four features,
        # then average the resulting derivatives over all 256 rows.
        z = torch.zeros_like(cal[:, 3], requires_grad=True)
        v = self.features(cal, z).sum(0).flatten()
        jac = torch.stack([torch.autograd.grad(v[i], z, retain_graph=i < 3)[0]
                           for i in range(4)], 1)
        return jac.mean(0).view(2, 2, 64)


class Probe:
    def __init__(self, net, h, transfer):
        self.net = net
        self.h = h
        self.T = transfer
        self.scale = norm(h[:, 3])
        self.logits = net.features(h, 0.) @ net.codes.T
        self.p = self.logits.softmax(-1)
        self.start = self.p @ net.bins
        y = (self.p * (net.bins - self.start[..., None])) @ net.codes
        self.Khat = torch.einsum("nar,ard->nad", y, transfer)

    def act(self, v):
        return self.net.action(self.h, v) - self.start

    def approx(self, v):
        features = torch.einsum("ard,nd->nar", self.T, v)
        dz = features @ self.net.codes.T
        soft = (self.logits+dz).softmax(-1) @ self.net.bins - self.start
        return mul(self.Khat, v), soft

    def jac(self):
        offset = torch.zeros_like(self.h[:, 3], requires_grad=True)
        out = self.act(offset)
        return torch.stack([torch.autograd.grad(out[:, j].sum(), offset, retain_graph=j == 0)[0]
                            for j in (0, 1)], dim=1)

    def stats(self, g, step, actual, base):
        linear, through = self.approx(step)
        residual = actual-g
        return dict(pred=frac(actual-linear, actual), rmse=rms(actual-linear),
                    head_pred=frac(actual-through, actual), head_rmse=rms(actual-through),
                    rms=rms(actual), goal=frac(residual, g),
                    endpoint=rms(base+residual), error_rms=rms(residual),
                    success=float((norm(residual) <= .1*norm(g)).double().mean()),
                    size=float(norm(step).mean()), relative_size=float((norm(step)/self.scale).mean()))


class Audit:
    def __init__(self, split, seed, arm, sets):
        self.key = dict(split=split, seed=seed, head=arm)
        self.root = ROOT / f"d{split}_s{seed}" / arm
        self.net = Network(self.root, split, seed, arm)
        test = sets["test"]
        self.h = self.net.prefix(test)
        self.sids = test.scene_id
        self.targets = test.action.double()
        self.cal = self.net.prefix(sets["calibration"])
        self.T = self.net.transfer(self.cal)
        self.outputs = self.net.action(self.h, 0.)
        self.mae = float((self.outputs-self.targets).abs().mean())
        self.a = self.h[:128:2]
        self.probe = Probe(self.net, self.a, self.T)
        self.K = self.probe.jac()
        self.Khat = self.probe.Khat
        self.direction = self.h[1:128:2, 3] - self.a[:, 3]
        self.truth = self.targets[1:128:2]-self.targets[:128:2]
        self.base = self.probe.start-self.targets[:128:2]
        self.model = self.outputs[1:128:2]-self.probe.start
        self.maxima = {}

    def err(self, col, expected, observed, limit=1.e-9):
        if isinstance(observed, np.ndarray):
            observed = torch.from_numpy(observed)
        if isinstance(expected, torch.Tensor):
            maximum = float((expected-observed).abs().max())
        else:
            maximum = abs(float(expected)-float(observed))
        assert maximum < limit, (self.key, col, maximum, limit)
        self.maxima[col] = max(self.maxima.get(col, 0.), maximum)

    def phase(self, label, fields, n):
        rows = read(self.root / f"{label}.csv")
        self.rows = {tuple(row[k] for k in fields): row for row in rows}
        assert len(self.rows) == len(rows) == n
        assert all(all(row[k] == str(v) for k, v in self.key.items()) for row in rows)
        with np.load(self.root / f"{label}.npz") as data:
            self.arr = {k: torch.from_numpy(v) for k, v in data.items()}

    def compare(self, col, key, metrics, limit=1.e-9):
        row = self.rows.pop(key)
        for field, estimate in metrics.items():
            self.err(col, estimate, row[field], limit)

    def e13(self):
        self.phase("E13", ("direction", "budget"), 8)
        for i, label in enumerate(("AB", "BA")):
            a, b = self.h[i::2], self.h[1-i::2]
            t = Probe(self.net, a, self.T)
            target = self.targets[1-i::2] - self.targets[i::2]
            base = t.start - self.targets[i::2]
            donor = b[:, 3] - a[:, 3]
            unit = donor/norm(donor)[:, None]
            for k, v in dict(truth=target, model=self.outputs[1-i::2]-t.start, base=base,
                             length=t.scale, donor_length=norm(donor), ids=self.sids[i::2]).items():
                self.err("e13_base", v, self.arr[label+"_"+k])
            for budget, step, g in (("abs2", 2*unit, .1*target),
                                    ("rel05", .05*t.scale[:, None]*unit, .1*target),
                                    ("tenth", .1*donor, .1*target),
                                    ("full", donor, target)):
                f, through = t.approx(step)
                y = t.act(step)
                for k, value in dict(actual=y, pred=f, head=through, goal=g, size=norm(step)).items():
                    self.err("e13_"+k, value, self.arr[f"{label}_{budget}_{k}"])
                self.compare("e13_csv", (label,budget),
                             dict(n=len(g), mae=self.mae, **t.stats(g,step,y,base)))
        assert not self.rows

    def control(self, label, key, name, goal, r, base, transform=None):
        if transform is None:
            decoder = torch.eye(64, dtype=torch.double)
            whiten = lambda v: v
        else:
            decoder, whiten = transform
        effective = self.K @ decoder
        predicted = self.Khat @ decoder
        relative_cost = norm(whiten(self.direction))
        sols = dict(swap=self.direction*(r/relative_cost)[:, None],
                    local=Ellipse(effective).solve(goal, r) @ decoder.T,
                    mean=Ellipse(predicted).solve(goal, r) @ decoder.T)
        best = norm(goal)
        for method in METHODS:
            saved = self.arr[name+"_"+method+"_x"]
            obs = self.arr[name+"_"+method+"_y"]
            used = norm(whiten(saved))
            self.err(label+"_excess", float((used-r).clamp_min(0.).max()), 0., 2.e-6)
            if method in sols:
                self.err(label+"_proposal", sols[method], saved, 2.e-6)
            y = self.probe.act(saved)
            self.err(label+"_forward", y, obs)
            gap = norm(y-goal)
            if method == "best_start":
                self.err(label+"_start", best, gap)
            elif method == "search":
                self.err(label+"_worse", float((gap-best).clamp_min(0.).max()), 0.)
                self.err(label+"_search_forward", y, obs)
            else:
                best = torch.minimum(best, gap)
            extra = (dict(budget_mean=float(r.mean()),n=len(r)) if transform is None else
                     dict(budget=float(r[0]),used=float(used.mean())))
            metrics = dict(linear_gap=frac(mul(self.K, saved)-goal, goal),
                           **extra, **self.probe.stats(goal, saved, y, base))
            self.compare(label+"_csv", (*key,method), metrics, 2.e-6 if transform else 1.e-9)

    def e14(self):
        self.phase("E14", ("target", "budget", "method"), 30)
        for k, v in dict(K=self.K, mean=self.Khat, swap=self.direction/norm(self.direction)[:,None],
                         ids=self.sids[:128:2], length=self.probe.scale, base=self.base,
                         truth=self.truth, model=self.model).items():
            self.err("e14_"+k, v, self.arr["s_"+k])
        for target, g in (("tenth", .1*self.truth), ("endpoint", self.truth-self.base),
                          ("model", self.model)):
            scale = 1 if target == "tenth" else 4
            base = self.base if scale == 1 else torch.zeros_like(self.base)
            for unit, r in (("absolute", 2*torch.ones_like(self.probe.scale)),
                            ("relative", .05*self.probe.scale)):
                r = scale*r
                prefix = f"{target}_{unit}"
                self.err("e14_target", g, self.arr[prefix+"_target"])
                self.err("e14_budget", r, self.arr[prefix+"_budget"])
                self.control("e14", (target, unit), prefix, g, r, base)
        assert not self.rows

    def e15(self):
        self.phase("E15", ("metric","pct","method"), 30)
        checks = {row["metric"]: row for row in read(self.root / "metric_checks.csv")}
        tokens = self.cal[:, 3]
        donor = tokens[1::2] - tokens[::2]
        g = .1*self.truth
        for name, features in (("swap", donor), ("state", tokens-tokens.mean(0))):
            # L = V diag(s) is generally different from the archived Cholesky L.
            # Both factors give the same covariance and hidden-space optimum.
            _, s, vt = torch.linalg.svd(features/sqrt(len(features)), full_matrices=False)
            decoder = vt.T*s
            def whiten(v):
                return (v @ vt.T)/s
            L = self.arr[name+"_L"]
            self.err("e15_gram", L@L.T, decoder@decoder.T, 1.e-8)
            scale = rms(whiten(donor))
            if name == "swap":
                self.err("e15_scale", scale, 8.)
            effective = self.K @ decoder
            required = Ellipse(effective).minimum(g)
            self.err("e15_minimum", required, self.arr[name+"_minimum_linear"], 1.e-7)
            values = dict(cal_rms=scale, required_med=float(required.quantile(.5)),
                          test_rms=rms(whiten(self.direction)),
                          op_error=frac((self.K-self.Khat)@decoder, effective))
            self.err("e15_condition_rel", 1., float(s[0]/s[-1])/float(checks[name]["cond_L"]), 1.e-6)
            for field, val in values.items():
                self.err("e15_diag", val, checks[name][field], 1.e-6)
            for pct in (5, 10, 20):
                r = torch.full_like(self.probe.scale, scale*pct/100)
                self.control("e15", (name,str(pct)), f"{name}_{pct}", g, r,
                             self.base, transform=(decoder, whiten))
        assert not self.rows


def run(first_only=False):
    results = []
    for i in range(12):
        split = 1301+i
        sets = generate_bundles(4096, 512, 128, 512, split)
        for seed in range(241+3*i,(242 if first_only else 244)+3*i):
            for arm in ("C2","Q0.25","Qbase"):
                audit = Audit(split, seed, arm, sets)
                rec = audit.net.meta
                paired = (rec["batches"], rec["trunk"], audit.net.basis)
                if arm == "C2":
                    reference = paired
                else:
                    assert paired[:2] == reference[:2] and torch.equal(paired[2], reference[2])
                audit.e13()
                audit.e14()
                audit.e15()
                results.append(dict(**audit.key, **audit.maxima))
        print("verified", split, flush=True)
    assert len(results) == (36 if first_only else 108)
    if not first_only:
        write("verification.csv", results)
    for k in results[0]:
        if k not in ("split", "seed", "head"):
            print(k, max(r[k] for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-only", action="store_true", help="Quick check, no output file.")
    run(parser.parse_args().first_only)
