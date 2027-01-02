"""A2. Two equal-cost preparations of a planar 3R arm and finite-horizon tests."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform

import numpy as np

from arm import (Arm, DT, EDITS, LENGTHS, Q_MAX, W_MAX, PREP_STEPS, PROBES,
                 jacobian, perp, position)
from bound import validate_bounds
from endpoint import solve_endpoint

HERE = Path(__file__).resolve().parent
SETS = tuple(range(73001, 73017))
COUNT = 256
STEP = .0125
GAP = 1e-7


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def draw(seed, count=COUNT):
    rng = np.random.Generator(np.random.PCG64(seed))
    batches = []
    n = 0
    while n < count:
        v = rng.uniform(-1., 1., (1024, 4))
        q = v[:, :3]*np.array([2.35, 2.10, 2.10])
        heading = v[:, 3]*np.pi
        axes = np.stack((np.cos(heading), np.sin(heading)), axis=1)
        radius = norm(position(q))
        keep = (radius >= .18) & (radius <= .88)
        batches.append(np.column_stack((q[keep], axes[keep])))
        n += int(keep.sum())
    pool = np.concatenate(batches)[:count].copy()
    return pool[:, :3], pool[:, 3:]


def branches(origin):
    """Predict along a tangent, then solve the two task equalities and one chord constraint."""
    q = np.repeat(origin, 2, axis=0)
    fixed = position(q)
    signs = np.tile([1., -1.], len(origin))[:, None]
    max_error = max_chord_error = max_midpoint_error = 0.
    min_alignment = 1.
    expenditure = np.zeros(len(q))
    for _ in range(PREP_STEPS):
        tangent = Arm(q).kernel * signs
        guess = q + STEP*tangent
        for _ in range(4):
            shift = guess-q
            rhs = np.column_stack((position(guess)-fixed, norm(shift)-STEP))
            system = np.concatenate((jacobian(guess).transpose(0, 2, 1),
                                     (shift/norm(shift)[:, None])[:, None]), axis=1)
            guess -= np.linalg.solve(system, rhs[:, :, None])[:, :, 0]
        shift = guess-q
        expenditure += norm(shift)**2 / DT
        min_alignment = min(min_alignment, ((shift*tangent).sum(1)/STEP).min())
        max_error = max(max_error, norm(position(guess)-fixed).max())
        max_midpoint_error = max(max_midpoint_error, norm(position(q+shift/2)-fixed).max())
        max_chord_error = max(max_chord_error, np.abs(norm(shift)-STEP).max())
        if np.max(np.abs(shift)/DT-W_MAX)>1e-10 or np.max(np.abs(guess)-Q_MAX)>1e-10:
            raise ArithmeticError("Invalid preparation")
        q = guess
    check = dict(position_error=max_error, norm_error=max_chord_error,
                 midpoint_error=max_midpoint_error, alignment=min_alignment,
                 effort_error=np.max(np.abs(expenditure-.2)))
    if (max(max_error, max_chord_error, check["effort_error"]) >= 1e-9 or min_alignment <= 0
            or not np.isfinite(q).all()):
        raise ArithmeticError(check)
    return q.reshape(len(origin), 2, 3), check


def outcomes(poses, axis, amplitudes, steps, check_bounds=True):
    """Evaluate policies from common handoffs. No method is given a test result."""
    n, count, _ = poses.shape
    q0 = poses.reshape(-1, 3)
    commands = np.repeat(axis, count, axis=0)[:, None]*amplitudes[None, :, None]
    duration = steps*DT
    arm = Arm(q0)
    forecast = duration*arm.project(commands)
    x_start = position(q0)
    goal = duration*commands
    target = x_start[:, None]+goal
    initial = np.repeat(q0, len(amplitudes), axis=0)
    requests = commands.reshape(-1, 2)
    q = initial
    effort = np.zeros(len(initial))
    v_error = speed_error = position_error = 0.
    for _ in range(steps):
        model = Arm(q)
        options, projected = model.choices(requests)
        w = options[:, 0]
        effort += DT*norm(w)**2
        v_error = max(v_error, norm(model.map(w)-projected).max())
        speed_error = max(speed_error, (np.abs(w)-W_MAX).max())
        q = q+DT*w
        position_error = max(position_error, (np.abs(q)-Q_MAX).max())
    if max(v_error, speed_error, position_error) > 2e-8:
        raise ArithmeticError("Constraint error")
    observed = position(q).reshape(-1, len(amplitudes), 2) - x_start[:, None]
    finite_goal = target.reshape(-1, 2)
    minimum, attained, diagnostic = solve_endpoint(initial, finite_goal, duration)
    if check_bounds:
        validation = validate_bounds(initial, finite_goal, duration, attained, GAP)
    else:
        validation = {}
    e = norm(observed-goal)
    minimum = minimum.reshape(e.shape)
    if np.max(minimum-e) > 1e-9:
        raise ArithmeticError("The controller found a better feasible endpoint")
    raw = dict(P=norm(observed-forecast), E=e, R=minimum, G=norm(goal), D=norm(observed),
               effort=effort.reshape(e.shape), feasible=(norm(forecast-goal) < 1e-10),
               reachable=(minimum <= 1e-9))
    report = dict(**validation, max_velocity_error=v_error, max_speed_error=speed_error,
                  max_position_error=position_error, min_target_origin=diagnostic[0],
                  min_effective_length=diagnostic[1],
                  excess=max(0., float(np.max(minimum-e))))
    return {k: a.reshape(n, count, -1) for k, a in raw.items()}, report


def selectors(poses, axis, values):
    n = len(poses)
    candidates = Arm(poses.reshape(-1, 3))
    directions = np.repeat(axis, 2, axis=0)
    slack, normals = candidates.slack(np.zeros((2*n, 1, 2)))
    rates = np.abs(np.einsum("njd,nd->nj", normals, directions))
    margin = np.divide(slack[:, 0], rates, out=np.full_like(rates, np.inf),
                       where=rates > 1e-14).min(axis=1).reshape(n, 2)
    axial = margin.argmax(axis=1)
    variants = dict(Axis=axial, Yoshikawa=candidates.area.reshape(n, 2).argmax(axis=1))
    for label, numerator, denominator in (("Forecast", "P", "D"), ("Goal", "E", "G"),
                                           ("Reach", "R", "G")):
        loss = norm(values[numerator])/norm(values[denominator])
        selected = loss.argmin(axis=1)
        tie = np.abs(loss[:, 0]-loss[:, 1]) <= 1e-10
        selected[tie] = axial[tie]
        variants[label] = selected
    variants.update(Initial=np.full(n, 2, dtype=int), Random=None)
    return variants


def summarize(raw, selection):
    # Random integrates the two preparations with 1/2 weights in squared losses.
    if selection is None:
        selected = {k: v[:, :2] for k, v in raw.items()}
    else:
        selected = {k: v[np.arange(len(selection)), selection] for k, v in raw.items()}
    means = {k: np.sqrt(np.mean(v**2)) for k, v in selected.items()
             if k in ("P", "E", "R", "D", "G")}
    P, E, R, D, G = [means[k] for k in ("P", "E", "R", "D", "G")]
    return dict(P=P/D, E=E/G, R=R/G, pred_mm=1000*P, goal_mm=1000*E, oracle_mm=1000*R,
                response_mm=1000*D, desired_mm=1000*G, effort=selected["effort"].mean(),
                feasible=selected["feasible"].mean(), reachable=selected["reachable"].mean(),
                R_low=np.sqrt(np.mean(np.maximum(selected["R"]-GAP, 0.)**2))/G)


def single(seed):
    origin, axes = draw(seed)
    poses, diagnostic = branches(origin)
    calibration, bounds = outcomes(poses, axes, PROBES, 3)
    policies = selectors(poses, axes, calibration)
    trace = hashlib.sha256(np.column_stack((origin, axes)).tobytes()).hexdigest()
    stats = [dict(seed=seed, condition="calibration", **bounds)]
    prepared = np.concatenate((poses, origin[:, None]), axis=1)
    records = []
    for condition, steps, actual_axis in (("primary", 6, axes), ("long", 12, axes),
                                          ("rotated", 6, perp(axes))):
        raw, report = outcomes(prepared, actual_axis, EDITS, steps)
        stats.append(dict(seed=seed, condition=condition, **report))
        for name, selection in policies.items():
            records.append(dict(seed=seed, condition=condition, method=name, **summarize(raw, selection)))
    flags = dict(seed=seed, n=len(origin), sha256=trace, **diagnostic,
                 diff_forecast_goal=np.mean(policies["Forecast"] != policies["Goal"]),
                 diff_reach_axis=np.mean(policies["Reach"] != policies["Axis"]),
                 diff_goal_reach=np.mean(policies["Goal"] != policies["Reach"]))
    return records, stats, flags


def aggregate(records):
    methods = list(dict.fromkeys(r["method"] for r in records))
    fields = list(records[0])[3:]
    rows, ratios, decisions = [], [], []
    samples = np.random.default_rng(1099).integers(0, len(SETS), (20000, len(SETS)))
    for condition in ("primary", "long", "rotated"):
        values = {}
        for name in methods:
            cohort = [r for r in records if r["condition"] == condition and r["method"] == name]
            assert [r["seed"] for r in cohort] == list(SETS)
            x = {k: np.array([r[k] for r in cohort]) for k in fields}
            rows.append(dict(condition=condition, method=name, **{k: np.median(v) for k, v in x.items()}))
            values[name] = x
        for name in ("Forecast", "Goal", "Reach"):
            for base in methods:
                if name == base:
                    continue
                a, b = values[name], values[base]
                record = dict(condition=condition, method=name, reference=base)
                for k in ("P", "E", "R", "pred_mm", "response_mm", "effort"):
                    paired = a[k]/b[k]
                    low, high = np.percentile(np.median(paired[samples], axis=1), (2.5, 97.5))
                    record[k] = np.median(paired)
                    record[k+"_low"] = low
                    record[k+"_high"] = high
                    record[k+"_lower"] = np.sum(paired < 1.)
                ratios.append(record)
        for i, seed in enumerate(SETS):
            a, b = values["Forecast"], values["Goal"]
            p, e, r, m = [a[k][i]/b[k][i] for k in ("P", "E", "R", "pred_mm")]
            primary = p <= .95 and e >= 1.05 and m < 1.
            decisions.append(dict(condition=condition, seed=seed, P=p, E=e, R=r, pred_mm=m,
                                  R_lower_bound=a["R_low"][i]/b["R"][i],
                                  R_upper_bound=a["R"][i]/b["R_low"][i],
                                  primary=int(primary), strong=int(primary and r >= 1.05)))
    return rows, ratios, decisions


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    models, diagnostics, preparations = [], [], []
    for seed in SETS:
        rows, checks, prep = single(seed)
        models.extend(rows)
        diagnostics.extend(checks)
        preparations.append(prep)
        print("Verified", seed, flush=True)
    write(out/"models.csv", models)
    write(out/"checks.csv", diagnostics)
    write(out/"preparation.csv", preparations)
    rows, ratios, decisions = aggregate(models)
    write(out/"summary.csv", rows)
    write(out/"ratios.csv", ratios)
    write(out/"decisions.csv", decisions)
    files = ("protocol_a2.md", "arm.py", "endpoint.py", "bound.py", "readiness.py")
    trace = dict(python=platform.python_version(), numpy=np.__version__, gap=GAP,
                 hashes={f: hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    (out/"environment.json").write_text(json.dumps(trace, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=HERE/"a2")
    main(cli.parse_args().out)
