"""E15. Compare ellipsoid metrics estimated purely on the calibration split."""
import argparse
from common import (HERE, jobs, load, path, data, read, write, torch, np, run_pool, digest)
from control import (calibration, Tail, sample, norm, mv, linear_ball, control, stats,
                     rel, unit, rms)
from evaluate_new import store


def factor(X):
    """Cholesky in real coordinates, with no ridge, clipping or reduced rank."""
    assert X.shape[0] >= X.shape[1]
    S = X.mT @ X / len(X)
    L = torch.linalg.cholesky(S)
    assert torch.isfinite(L).all()
    return L


def whiten(L, x):
    return torch.linalg.solve_triangular(L, x.T, upper=False).T


def transport_matrix(d):
    r = torch.Generator().manual_seed(1337)
    q1, q2 = [torch.linalg.qr(torch.randn(d, d, generator=r, dtype=torch.double)).Q for _ in range(2)]
    return (q1 * torch.logspace(-2, 2, d, base=2., dtype=torch.double)) @ q2.T


def verify(X, d, K, goal, L, radius):
    T = transport_matrix(len(L))
    L2 = factor(X @ T.mT)
    K2 = K @ torch.linalg.inv(T)
    d2 = d @ T.mT
    costs = norm(whiten(L, d))
    costs2 = norm(whiten(L2, d2))
    discrepancy = rel(costs, costs2)
    v = linear_ball(K @ L, goal, radius) @ L.T
    v2 = linear_ball(K2 @ L2, goal, radius) @ L2.T
    mapped = rel(v @ T.T, v2)
    residual = rel(mv(K, v), mv(K2, v2))
    assert max(discrepancy, mapped, residual) < 1e-5
    return dict(cost_check=discrepancy, delta_check=mapped, output_check=residual)


class EllipsoidTail:
    """In z coordinates the physical hidden perturbation is L z."""
    def __init__(self, tail, L):
        self.tail = tail
        self.L = L
        self.mean = tail.mean @ L
        self.zero = tail.zero
        self.swap = unit(whiten(L, tail.s["donor"]))

    def __call__(self, z):
        return self.tail(z @ self.L.T)

    def grad(self, z):
        y, K = self.tail.grad(z @ self.L.T)
        return y, K @ self.L


def evaluate_metric(job, m, sets, root, percents=(5,10,20)):
    split, seed, head = job
    cal = sets["calibration"]
    j = calibration(m, cal)
    hc = m.forward_to(cal.xy.double(), cal.instr)[:, 3]
    d = hc[1::2] - hc[::2]
    s = sample(m, sets["test"], n=64)
    tail = Tail(m, s, j)
    _, K = tail.grad(tail.zero)
    g = .1*s["truth"]
    base = dict(split=split, seed=seed, head=head)
    rows, diagnostics, arrays = [], [], {}
    for name, X in (("swap", d), ("state", hc - hc.mean(0))):
        L = factor(X)
        scale = rms(whiten(L, d))
        if name == "swap":
            assert abs(scale - 8.) < 1e-6
        t = EllipsoidTail(tail, L)
        effective = K @ L
        limit = norm(mv(torch.linalg.pinv(effective), g))
        check = verify(X, d, K, g, L, torch.full_like(tail.length, .1*scale))
        diagnostics.append(dict(**base, metric=name, cond_L=float(torch.linalg.cond(L)),
                                cal_rms=scale, required_med=float(limit.quantile(.5)),
                                test_rms=rms(whiten(L, s["donor"])),
                                op_error=rel(effective, t.mean), **check))
        store(arrays, name, L=L, minimum_linear=limit)
        for pct in percents:
            b = torch.full_like(tail.length, scale*pct/100)
            out = control(t, effective, g, b)
            for method, (z, y) in out.items():
                x = z @ L.T
                assert (norm(whiten(L, x)) <= b + 1e-8).all()
                rows.append(dict(**base, metric=name, pct=pct, method=method,
                                 budget=float(b[0]), linear_gap=rel(g, mv(K, x)),
                                 used=float(norm(z).mean()), **stats(tail, x, y, g, s["base"])))
                store(arrays, f"{name}_{pct}_{method}", x=x, y=y)
    np.savez_compressed(root/"E15.npz", **arrays)
    write(root/"metric_checks.csv", diagnostics)
    write(root/"E15.csv", rows)
    return job


def one(job):
    assert digest(HERE/"protocol_metric.md") == (HERE/"protocol_metric.sha256").read_text().split()[0]
    return evaluate_metric(job, load(job), data(job[0]), path(job))


def collect():
    for name, target, n in (("E15","models",30), ("metric_checks","diagnostics",2)):
        rows = []
        for job in sorted(jobs()):
            group = read(path(job)/(name+".csv"))
            assert len(group) == n
            rows.extend(group)
        write(HERE/"results"/"E15"/(target+".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--available", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    todo = [job for job in jobs() if (not args.available or (path(job)/"run.json").exists())
            and (not args.resume or not (path(job)/"E15.csv").exists())]
    run_pool(one, todo, args.workers)
    if not args.available:
        collect()
