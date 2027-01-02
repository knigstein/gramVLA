"""Numerical audit of A2, from the preparation to the held-out selectors.

The original IK algorithms supply candidates only. Check optimality conditions
at every step, bound endpoint distances via the squared-distance gradient, then
rebuild the tabulated metrics without calling the A2 pipeline or its bound.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O.")

BASE = Path(__file__).resolve().parents[1] / "alternative"
sys.path.insert(0, str(BASE))
from arm import Arm
from endpoint import solve_endpoint

Q = np.array([2.9, 2.6, 2.6])
W = np.array([.85, 1.1, 1.35])
L = np.array([.42, .32, .26])
DT = .025
GAP = 1e-7
PROBES = np.array([.3, -.3, .5, -.5, .7, -.7])
TEST = np.array([.25, -.25, .45, -.45, .65, -.65])


def read(name):
    with (BASE/"a2"/(name+".csv")).open() as handle:
        return list(csv.DictReader(handle))


def fk(q):
    links = L*np.cumprod(np.exp(1j*q), axis=1)
    tail = np.cumsum(links[:, ::-1], axis=1)[:, ::-1]
    return tail[:, 0], 1j*tail


def dot(x, y):
    return (x*y).sum(axis=1)


def prep(seed):
    # Reconstruct both handoffs without readiness.py. Squared chord constraint
    # and Cramer's rule differ from the original normalized linear equations.
    u = np.random.Generator(np.random.PCG64(seed)).uniform(-1, 1, (1024, 4))
    origins = u[:, :3]*[2.35, 2.1, 2.1]
    radius = abs(fk(origins)[0])
    ids = np.flatnonzero((.18 <= radius) & (radius <= .88))[:256]
    assert len(ids) == 256
    q = np.repeat(origins[ids], 2, axis=0)
    x = fk(q)[0]
    for _ in range(32):
        _, j = fk(q)
        delta = np.cross(j.real, j.imag)*np.tile([1., -1.], len(ids))[:, None]
        delta *= (.0125/np.sqrt(dot(delta, delta)))[:, None]
        for _ in range(5):
            y, j = fk(q+delta)
            a, b = j.real, j.imag
            axb = np.cross(a, b)
            dz = (dot(delta, delta)-.0125**2)/2
            correction = (np.cross(b, delta)*(y-x).real[:, None]
                          + np.cross(delta, a)*(y-x).imag[:, None] + axb*dz[:, None])
            delta -= correction/dot(axb, delta)[:, None]
        q += delta
        assert np.all(np.abs(q) < Q) and np.all(abs(delta)/DT < W)
        assert max(abs(fk(q)[0]-x)) < 1e-12
        assert max(abs(dot(delta, delta)-.0125**2)) < 1e-13
    return q.reshape(-1, 2, 3), origins[ids], np.exp(1j*np.pi*u[ids, 3])


def certify_velocity(q, cmd, w):
    """Projection variational inequality, then check the minimum-norm fiber."""
    _, j = fk(q)
    lo = np.maximum(-W, (-Q-q)/DT)
    hi = np.minimum(W, (Q-q)/DT)
    assert np.all((lo-2e-8 <= w) & (w <= hi+2e-8))
    predicted = dot(j, w)
    gradient = ((predicted-cmd).conj()[:, None]*j).real
    # min_{v in box} grad f(w) dot (v-w) must be zero.
    slack = np.minimum(gradient*(lo-w), gradient*(hi-w)).sum(axis=1)
    assert np.max(abs(slack)) < 1e-10
    # Any same-velocity joint command is w+t*n in a rank-two arm.
    n = np.cross(j.real, j.imag)
    norm = np.sqrt(dot(n, n))
    assert min(norm) > 1e-8
    n /= norm[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        left = np.where(n == 0, -np.inf, (lo-w)/n)
        right = np.where(n == 0, np.inf, (hi-w)/n)
    # Allow zero displacement for FP64 violations already checked above.
    lower = np.minimum(0., np.minimum(left, right).max(axis=1))
    upper = np.maximum(0., np.maximum(left, right).min(axis=1))
    best_shift = np.clip(-dot(w, n), lower, upper)
    assert np.max(abs(best_shift)) < 2e-8
    return predicted


def verify_box(q, y, duration, candidate, gap):
    """Use bounds on grad |x-y|^2 / 2 and collapse monotone coordinates.

    This does not use a supporting direction at the feasible point. The
    estimates are numerical, with no outward rounding of the FP64 operations.
    """
    lo, hi = np.maximum(-Q, q-W*duration), np.minimum(Q, q+W*duration)
    assert np.all((lo-1e-12 <= candidate) & (candidate <= hi+1e-12))
    value = abs(fk(candidate)[0]-y)
    threshold = np.maximum(value-gap, 0.)**2
    ids = np.flatnonzero(threshold > 0.)
    mid, rad = ((lo+hi)/2)[ids], ((hi-lo)/2)[ids]
    n = 0
    for _ in range(110):
        if not len(ids):
            return value, n
        n += len(ids)
        x, j = fk(mid)
        res = x-y[ids]
        grad = (res.conj()[:, None]*j).real
        # e_j >= |J_j(u)-J_j(mid)|, d=e_0 >= |x(u)-x(mid)|.
        e = np.cumsum((L*rad.cumsum(axis=1))[:, ::-1], axis=1)[:, ::-1]
        d = e[:, 0:1]
        error = d*abs(j) + (abs(res)[:, None]+d)*e
        # Integrate the derivative discrepancy along the segment; at fraction
        # t its upper bound is t*error. Compare squared distances.
        lower = abs(res)**2 - dot(2*abs(grad)+error, rad)
        active = lower < threshold[ids]
        ids, mid, rad = ids[active], mid[active], rad[active]
        grad, error = grad[active], error[active]
        # A sign-definite partial derivative forces a boundary minimizer.
        face = (abs(grad) > error+1e-15) & (rad > 0.)
        collapse = face.any(axis=1)
        mid -= np.sign(grad)*rad*face
        rad[face] = 0.
        split = np.flatnonzero(~collapse)
        axis = (rad[split]*[1., .58, .26]).argmax(axis=1)
        assert np.all(rad[split, axis] > 0.)
        rad[split, axis] *= .5
        new = mid[split].copy()
        new[np.arange(len(split)), axis] += rad[split, axis]
        mid[split, axis] -= rad[split, axis]
        mid = np.concatenate((mid, new))
        rad = np.concatenate((rad, rad[split]))
        ids = np.concatenate((ids, ids[split]))
        if len(ids) > 500_000:
            raise ArithmeticError("Too many unresolved boxes")
    raise ArithmeticError("Unresolved lower bound")


def calculate(poses, heading, amplitudes, steps):
    n, branches, _ = poses.shape
    q0 = np.repeat(poses.reshape(-1, 3), len(amplitudes), axis=0)
    cmd = (np.repeat(heading, branches)[:, None]*amplitudes).reshape(-1)
    x0 = fk(q0)[0]
    request = np.column_stack((cmd.real, cmd.imag))
    q = q0.copy()
    work = np.zeros(len(q))
    for t in range(steps):
        w = Arm(q).choices(request)[0][:, 0]
        velocity = certify_velocity(q, cmd, w)
        if not t:
            forecast = steps*DT*velocity
        q += DT*w
        work += DT*dot(w, w)
    assert np.all(abs(q) < Q+2e-8)
    D, G = fk(q)[0]-x0, steps*DT*cmd
    goal = x0+G
    val, candidate, _ = solve_endpoint(q0, np.column_stack((goal.real, goal.imag)), steps*DT)
    R, count = verify_box(q0, goal, steps*DT, candidate, GAP)
    assert np.max(abs(R-val)) < 1e-12 and np.max(R-abs(D-G)) < 1e-9
    results = dict(P=abs(D-forecast), E=abs(D-G), R=R, D=abs(D), G=abs(G), effort=work,
                   feasible=abs(forecast-G) < 1e-10, reachable=R <= 1e-9)
    return {k: v.reshape(n, branches, -1) for k, v in results.items()}, count


def choose(poses, heading, data):
    q = poses.reshape(-1, 3)
    assert np.all(np.abs(q)+W*DT < Q)  # velocity box symmetric here
    j = fk(q)[1]
    area = np.linalg.norm(np.cross(j.real, j.imag), axis=1)
    normals = 1j*j.conj()
    support = np.abs((normals[:, :, None]*j[:, None, :]).real)@W
    projection = np.abs((normals*np.repeat(heading, 2)[:, None]).real)
    radial = np.min(np.divide(support, projection, where=projection > 0,
                              out=np.full_like(support, np.inf)), axis=1)
    axis = radial.reshape(-1, 2).argmax(axis=1)
    choices = dict(Axis=axis, Yoshikawa=area.reshape(-1, 2).argmax(axis=1),
                   Initial=np.full(len(heading), 2), Random=None)
    for method, num, den in (("Goal", "E", "G"), ("Forecast", "P", "D"), ("Reach", "R", "G")):
        loss = np.sqrt((data[num]**2).sum(axis=2)/(data[den]**2).sum(axis=2))
        choices[method] = np.where(abs(loss[:, 1]-loss[:, 0]) <= 1e-10,
                                   axis, loss.argmin(axis=1))
    return choices


def select(data, choice):
    if choice is None:
        return {k: v[:, :2] for k, v in data.items()}
    return {k: v[np.arange(len(choice)), choice] for k, v in data.items()}


def reduce_data(data):
    def rms(x):
        return np.sqrt(np.mean(x*x))
    p, e, r, d, g = [rms(data[k]) for k in "PERDG"]
    return dict(P=p/d, E=e/g, R=r/g, pred_mm=1000*p, goal_mm=1000*e, oracle_mm=1000*r,
                response_mm=1000*d, desired_mm=1000*g, effort=data["effort"].mean(),
                feasible=data["feasible"].mean(), reachable=data["reachable"].mean(),
                R_low=rms(np.maximum(data["R"]-GAP, 0.))/g)


def scene_counts(f, g):
    def loss(data, key):
        ref = "D" if key == "P" else "G"
        return np.linalg.norm(data[key], axis=-1)/np.linalg.norm(data[ref], axis=-1)
    p = loss(f, "P") < loss(g, "P")-1e-10
    e = loss(f, "E") > loss(g, "E")+1e-10
    # Require a difference larger than one numerical endpoint gap in RMS.
    r = (np.linalg.norm(np.maximum(f["R"]-GAP, 0.), axis=-1)
         > np.linalg.norm(g["R"], axis=-1)+1e-10)
    return np.array([p.sum(), e.sum(), r.sum(), (p & e & r).sum()])


def raw_pairs(data):
    # Post hoc descriptive diagnostic on both branches without any selector.
    # For R require that even lowering the larger RMS by GAP leaves it larger.
    def order(metric, tolerance):
        diff = metric[:, 1] - metric[:, 0]
        return np.where(abs(diff) > tolerance, np.sign(diff), 0)
    def length(key):
        return np.linalg.norm(data[key][:, :2], axis=2)
    p = order(length("P")/length("D"), 1e-10)
    e = order(length("E")/length("G"), 1e-10)
    r = order(length("R")/np.sqrt(len(TEST)), GAP)
    return np.array([np.count_nonzero(p*e), np.sum(p*e < 0),
                     np.count_nonzero(p*r), np.sum(p*r < 0)])


def main():
    manifest = json.loads((BASE/"a2"/"environment.json").read_text())
    for name, expected in manifest["hashes"].items():
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest() == expected, name
    models = {(int(row["seed"]), row["condition"], row["method"]): row for row in read("models")}
    decisions = {(int(row["seed"]), row["condition"]): row for row in read("decisions")}
    assert len(models) == 16*3*7 and len(decisions) == 16*3
    boxes = tasks = positive = changed = 0
    maximum = 0.
    overall = {label: [] for label in ("primary", "long", "rotated")}
    scenes = {label: np.zeros(4, dtype=int) for label in overall}
    pairs = {label: np.zeros(4, dtype=int) for label in overall}
    cohorts = {label: [] for label in overall}
    for seed in range(73001, 73017):
        pair, initial, heading = prep(seed)
        cal, count = calculate(pair, heading, PROBES, 3)
        tasks += cal["R"].size
        positive += np.sum(cal["R"] > GAP)
        boxes += count
        selectors = choose(pair, heading, cal)
        changed += np.sum(selectors["Forecast"] != selectors["Goal"])
        poses = np.concatenate((pair, initial[:, None]), axis=1)
        for label, steps, direction in (("primary", 6, heading), ("long", 12, heading),
                                        ("rotated", 6, heading*1j)):
            test, count = calculate(poses, direction, TEST, steps)
            tasks += test["R"].size
            positive += np.sum(test["R"] > GAP)
            boxes += count
            summary = {}
            for name, choice in selectors.items():
                summary[name] = reduce_data(select(test, choice))
                expected = models[seed, label, name]
                for k, v in summary[name].items():
                    error = abs(float(expected[k])-v)
                    assert error < 1e-8, (seed, label, name, k, error)
                    maximum = max(maximum, error)
            scenes[label] += scene_counts(*[select(test, selectors[k]) for k in ("Forecast", "Goal")])
            pairs[label] += raw_pairs(test)
            cohorts[label].append(summary)
            f, g = summary["Forecast"], summary["Goal"]
            ratios = [f[k]/g[k] for k in ("P", "E", "R", "pred_mm")]
            p, e, r, mm = ratios
            expected = decisions[seed, label]
            primary = p <= .95 and e >= 1.05 and mm < 1.
            assert int(expected["primary"]) == primary
            assert int(expected["strong"]) == (primary and r >= 1.05)
            overall[label].append([*ratios, int(primary and f["R_low"]/g["R"] >= 1.05)])
        print(seed, "cumulative endpoint tasks", tasks, "boxes", boxes, flush=True)
    print("Tasks", tasks, "with upper > gap", positive, "changed choices", changed)
    print("Largest absolute CSV difference", maximum)
    assert tasks == 270336 and positive == 79854
    for row in read("ratios"):
        for key in ("P", "E", "R", "pred_mm", "response_mm", "effort"):
            ratios = [s[row["method"]][key]/s[row["reference"]][key]
                      for s in cohorts[row["condition"]]]
            assert abs(np.median(ratios) - float(row[key])) < 1e-8
            assert sum(r < 1 for r in ratios) == int(row[key+"_lower"])
    for label, entries in overall.items():
        rows = np.array(entries)
        print(label, "median P E R mm", np.median(rows[:, :4], axis=0),
              "strong (lower bound)", int(rows[:, 4].sum()))
        print(label, "scene counts P E R joint", scenes[label])
        print(label, "raw pairs P/E comparable opposed P/R comparable opposed", pairs[label])


if __name__ == "__main__":
    main()
