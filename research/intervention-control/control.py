"""Single-site probes on a frozen policy. Coordinate columns index the two action axes."""
import math
from common import torch, np


def norm(t):
    return torch.linalg.vector_norm(t, dim=-1)


def unit(t):
    return t / norm(t).clamp_min(1e-14)[:, None]


def rms(x):
    return float(x.norm()) / math.sqrt(len(x))


def rel(actual, predicted):
    return float((actual - predicted).norm()) / max(float(actual.norm()), 1e-12)


def mv(K, x):
    return torch.bmm(K, x[..., None]).squeeze(-1)


def linear_ball(K, goal, radius):
    """Solve min ||Kx-goal|| subject to ||x|| <= radius, per sample, by SVD.

    With a minimum-norm solution outside the ball, the multiplier is positive.
    ||K'goal||/radius is an upper bound on the multiplier. Zero singular
    values and exact null directions are excluded by a relative rank tolerance.
    """
    assert K.ndim == 3 and goal.shape == K.shape[:2] and radius.shape == K.shape[:1]
    assert (radius >= 0).all()
    u, s, vt = torch.linalg.svd(K, full_matrices=False)
    proj = mv(u.mT, goal)
    nz = s > (max(K.shape[1:]) * torch.finfo(K.dtype).eps) * s[:, :1]
    coeff = torch.where(nz, proj / s.clamp_min(1e-30), 0.)
    active = norm(coeff) > radius
    numerator = torch.where(nz, s * proj, 0.)
    left = torch.zeros_like(radius)
    right = norm(numerator) / radius.clamp_min(1e-30)
    sq = s.square()
    for _ in range(50):
        mid = .5 * (left + right)
        big = norm(numerator / (sq + mid[:, None]).clamp_min(1e-30)) > radius
        left, right = torch.where(big, mid, left), torch.where(big, right, mid)
    v = torch.where(active[:, None], numerator / (sq + right[:, None]).clamp_min(1e-30), coeff)
    x = mv(vt.mT, v)
    # Ensure feasibility in arithmetic with finite precision, including radius zero.
    return x * (radius / norm(x).clamp_min(1e-30)).clamp(max=1.)[:, None]


def calibration(m, cal):
    """Mean derivative of the two pairs of final features w.r.t. the patch."""
    h = m.forward_to(cal.xy.double(), cal.instr)
    basis = torch.cat((m.P_x, m.P_y), dim=1)

    def features(d):
        z = torch.cat([h[:, :3], h[:, 3:] + d], dim=1)
        return m.forward_tail(z)[:, 3].mean(0) @ basis

    j = torch.autograd.functional.jacobian(features, torch.zeros(m.width, dtype=h.dtype))
    return m.factor_codes() @ j.reshape(2, m.rank, -1)


def sample(m, test, reverse=False, n=None):
    """Paired representations and baseline commands. No unknown patch output is used."""
    n = n or len(test.action) // 2
    s = int(reverse)
    stop = 2*n
    h = m.forward_to(test.xy[:stop].double(), test.instr[:stop])
    o = m.forward_from(h)
    a, b = slice(s, stop, 2), slice(1-s, stop, 2)
    truth = test.action[:stop].double()
    return dict(h=h[a], donor=h[b, 3] - h[a, 3], a=o["action"][a], b=o["action"][b],
                truth=truth[b] - truth[a], base=o["action"][a] - truth[a],
                logits=o["logits"][a], ids=test.scene_id[a],
                mae=float((o["action"] - truth).abs().mean()))


class Tail:
    def __init__(self, model, batch, mean_logits):
        self.m = model
        self.s = batch
        self.j = mean_logits
        self.length = norm(batch["h"][:, 3])
        self.swap = unit(batch["donor"])
        self.a = batch["a"]
        self.zero = torch.zeros_like(self.swap)
        p = batch["logits"].softmax(-1)
        q = p * (model.centers - self.a[..., None])
        self.mean = torch.einsum("nab,abd->nad", q, mean_logits)

    def __call__(self, d):
        h = self.s["h"]
        z = torch.cat([h[:, :3], h[:, 3:] + d[:, None]], dim=1)
        return self.m.forward_from(z)["action"] - self.a

    def predicted(self, d):
        dz = torch.einsum("abd,nd->nab", self.j, d)
        head = (self.s["logits"] + dz).softmax(-1) @ self.m.centers - self.a
        return mv(self.mean, d), head

    def grad(self, d):
        with torch.enable_grad():
            x = d.detach().requires_grad_()
            y = self(x)
            K = torch.stack([torch.autograd.grad(y[:, i].sum(), x, retain_graph=i == 0)[0]
                             for i in range(2)], dim=1)
        return y.detach(), K


def choose(goal, current, candidate):
    x, y = current
    d, z = candidate
    better = (norm(z-goal) < norm(y-goal))[:, None]
    return torch.where(better, d, x), torch.where(better, z, y)


def refine(tail, goal, radius, start, rounds=6):
    """Gauss-Newton relinearizations inside the ORIGINAL ball, not a step budget."""
    x, y = start
    for _ in range(rounds):
        actual, K = tail.grad(x)
        step = linear_ball(K, goal - actual + mv(K, x), radius) - x
        best = x, y
        for f in (1., .5, .25):
            d = x + f * step
            best = choose(goal, best, (d, tail(d)))
        x, y = best
    return x, y


def control(tail, K, goal, budget, rounds=6):
    proposals = dict(swap=budget[:, None] * tail.swap,
                     mean=linear_ball(tail.mean, goal, budget),
                     local=linear_ball(K, goal, budget))
    results = {name: (d, tail(d)) for name, d in proposals.items()}
    start = tail.zero, torch.zeros_like(goal)
    for proposal in results.values():
        start = choose(goal, start, proposal)
    results["best_start"] = start
    results["search"] = refine(tail, goal, budget, start, rounds)
    for d, y in results.values():
        assert (norm(d) <= budget + 1e-10).all() and torch.isfinite(y).all()
    assert (norm(results["search"][1]-goal) <= norm(start[1]-goal) + 1e-12).all()
    return results


def stats(tail, x, y, g, baseline):
    f, head = tail.predicted(x)
    return dict(pred=rel(y, f), rmse=rms(y-f), head_pred=rel(y, head),
                head_rmse=rms(y-head), rms=rms(y), goal=rel(g, y),
                endpoint=rms(baseline+y-g), error_rms=rms(y-g),
                success=float((norm(y-g) <= .1*norm(g)).double().mean()),
                size=float(norm(x).mean()), relative_size=float((norm(x)/tail.length).mean()))
