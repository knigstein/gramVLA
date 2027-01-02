"""A1. Reproduce the pre-specified nonlinear 3R arm trial on CPU, in one process."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform

import numpy as np
import torch
from torch import nn
from arm import (Arm, DT, EDITS, LENGTHS, Q_MAX, W_MAX, PREP_STEPS, TEST_STEPS, SPEED,
                 TOL, analytic_index, perp, position, sample)

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(72001, 72013))
TRAIN_SEED = 71000
NETWORK_SEEDS = (71001, 71002, 71003)
CONTROLS = ("IK", "Yoshikawa", "Radius", "Axis", "Absolute", "Delta")
HANDOFF = PREP_STEPS*DT
HORIZON = TEST_STEPS*DT
N = 256


def csv_file(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def features(q, along):
    # All features are functions of the pose and the nominal direction only.
    relative = np.arctan2(along[:, 1], along[:, 0])[:, None] - np.cumsum(q, axis=1)
    x = np.column_stack((q/Q_MAX, np.sin(q), np.cos(q), np.cos(relative), np.sin(relative)))
    return torch.from_numpy(x.astype(np.float32))


def fit_students():
    """Imitate the residual index without access to held-out episodes."""
    q, along = sample(TRAIN_SEED, 49152)
    observations = features(q, along)
    labels = []
    for start in range(0, len(q), 512):
        block = slice(start, start+512)
        choices, _ = Arm(q[block]).choices(SPEED*along[block])
        labels.append(analytic_index(choices, q[block], along[block], "Delta"))
    classes = torch.from_numpy(np.concatenate(labels))
    details = []
    students = {}
    for seed in NETWORK_SEEDS:
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(observations.size(1), 64), nn.SiLU(), nn.Linear(64, 64),
                              nn.SiLU(), nn.Linear(64, 3))
        optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
        for epoch in range(24):
            for batch in torch.randperm(len(q)).split(256):
                optim.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(observations[batch]), classes[batch])
                loss.backward()
                optim.step()
            with torch.no_grad():
                logits = model(observations)
                details.append(dict(seed=seed, epoch=epoch+1,
                                    loss=float(nn.functional.cross_entropy(logits, classes)),
                                    accuracy=float((logits.argmax(1) == classes).double().mean()),
                                    label_zero=float((classes == 0).double().mean())))
        students[f"Net{seed}"] = model.eval().requires_grad_(False)
    return students, details


def norm2(a):
    return (a*a).sum(axis=-1)


def rms(a):
    return np.sqrt(norm2(a).mean())


class Checks:
    """Track feasibility, actual task velocities and a Taylor bound at every step."""
    def __init__(self):
        self.step_count = 0
        self.max_speed_violation = 0.
        self.max_position_violation = 0.
        self.max_velocity_error = 0.
        self.max_taylor_excess = 0.
        self.min_area = float("inf")
        self.max_fiber_error = 0.

    def step(self, m, w, projected):
        new = m.q + DT*w
        self.step_count += len(new)
        self.min_area = min(self.min_area, m.area.min())
        self.max_velocity_error = max(self.max_velocity_error, np.abs(m.map(w)-projected).max())
        self.max_speed_violation = max(self.max_speed_violation, (np.abs(w)-W_MAX).max())
        self.max_position_violation = max(self.max_position_violation, (np.abs(new)-Q_MAX).max())
        remainder = position(new)-position(m.q)-DT*m.map(w)
        bound = .5 * DT**2 * (np.cumsum(w, axis=1)**2 @ LENGTHS)
        excess = np.linalg.norm(remainder, axis=1)-bound
        self.max_taylor_excess = max(self.max_taylor_excess, excess.max())
        if not np.isfinite(new).all():
            raise ArithmeticError("Non-finite state")
        return new

    def finish(self):
        if max(self.max_speed_violation, self.max_position_violation, self.max_velocity_error,
               self.max_taylor_excess, self.max_fiber_error) > TOL:
            raise ArithmeticError(vars(self))
        return vars(self)


def prepare(q, along, name, model, checks):
    v = along*SPEED
    x0 = position(q)
    path_errors, efforts, residuals, changes, saturation = [], [], [], [], []
    for t in range(PREP_STEPS):
        m = Arm(q)
        ref = x0 + t*DT*v
        request = v + 6.*(ref-position(q))
        choices, projected = m.choices(request)
        velocities = np.einsum("nsj,njd->nsd", choices, m.jac)
        checks.max_fiber_error = max(checks.max_fiber_error,
                                     np.max(np.abs(velocities-projected[:, None])))
        if name == "IK":
            w = choices[:, 0]
        else:
            if model is not None:
                which = model(features(q, along)).argmax(1).numpy()
            else:
                which = analytic_index(choices, q, along, name)
            w = choices[np.arange(len(q)), which]
        q = checks.step(m, w, projected)
        path_errors.append(position(q) - (x0+(t+1)*DT*v))
        efforts.append(norm2(w))
        residuals.append(norm2(w-choices[:, 0]))
        changes.append(np.any(np.abs(w-choices[:, 0]) > 1e-10, axis=1))
        saturation.append(norm2(projected-request) > 1e-20)
    return q, dict(track=rms(np.asarray(path_errors)),
                   effort=np.sum(efforts, axis=0).mean()*DT,
                   secondary=np.sum(residuals, axis=0).mean()*DT,
                   active=np.mean(changes), limited=np.mean(saturation))


def rollout(q, commands, checks):
    n, count, _ = commands.shape
    q = np.repeat(q, count, axis=0)
    request = commands.reshape(-1, 2)
    for _ in range(TEST_STEPS):
        arm = Arm(q)
        choices, projected = arm.choices(request)
        q = checks.step(arm, choices[:, 0], projected)
    return position(q).reshape(n, count, 2)


def score(mask, d, g, forecast, end, feasible):
    d, g, forecast, end, feasible = (item[:, mask] for item in (d, g, forecast, end, feasible))
    return dict(goal=rms(d-g)/rms(g), pred=rms(forecast-d)/rms(d),
                goal_mm=rms(d-g)*1000., pred_mm=rms(forecast-d)*1000.,
                end_mm=rms(end)*1000., movement_mm=rms(d)*1000.,
                gain=float((g*d).sum()/(g*g).sum()), feasible=float(feasible.mean()))


def evaluate(seed, q0, along, name, model):
    checks = Checks()
    q, prep = prepare(q0, along, name, model, checks)
    v = SPEED*along
    active = Arm(q)
    aggregate, amplitudes = [], []
    for axis, directions in (("cross", perp(along)), ("along", along)):
        edits = directions[:, None]*EDITS[None, :, None]
        targets = np.concatenate((v[:, None], v[:, None]+edits), axis=1)
        projected = active.project(targets)
        forecast = HORIZON*(projected[:, 1:]-projected[:, :1])
        feasible = norm2(projected[:, 1:]-targets[:, 1:]) < 1e-20
        final = rollout(q, targets, checks)
        if axis == "cross":
            original = final[:, 0]
        else:
            np.testing.assert_array_equal(original, final[:, 0])
        d = final[:, 1:]-final[:, :1]
        g = HORIZON*edits
        reference = position(q0) + (HANDOFF+HORIZON)*v
        end = final[:, 1:] - reference[:, None] - g
        info = dict(seed=seed, method=name, axis=axis)
        aggregate.append(dict(**info, **prep, **score(slice(None), d, g, forecast, end, feasible)))
        for magnitude in np.unique(abs(EDITS)):
            by_size = score(abs(EDITS) == magnitude, d, g, forecast, end, feasible)
            amplitudes.append(dict(**info, magnitude=magnitude, **by_size))
    return aggregate, amplitudes, dict(seed=seed, method=name, **checks.finish())


def main(out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True, parents=True)
    students, training = fit_students()
    csv_file(out/"training.csv", training)
    print("Students fitted", list(students), flush=True)
    results, checks, amplitudes, input_hashes = [], [], [], []
    train_q, _ = sample(TRAIN_SEED, 49152)
    seen = {x.tobytes() for x in train_q}
    for seed in SEEDS:
        q, along = sample(seed, N)
        inputs = np.column_stack((q, along))
        before = len(seen)
        seen.update(x.tobytes() for x in q)
        assert len(seen) == before+N
        key = hashlib.sha256(inputs.tobytes()).hexdigest()
        input_hashes.append(dict(seed=seed, n=N, sha256=key))
        for name in (*CONTROLS, *students):
            rows, by_size, diagnostics = evaluate(seed, q, along, name, students.get(name))
            results.extend(rows)
            amplitudes.extend(by_size)
            checks.append(diagnostics)
        assert key == hashlib.sha256(np.column_stack((q, along)).tobytes()).hexdigest()
        print("Checked split", seed, flush=True)
    csv_file(out/"models.csv", results)
    csv_file(out/"amplitudes.csv", amplitudes)
    csv_file(out/"checks.csv", checks)
    csv_file(out/"scenes.csv", input_hashes)
    files = ["protocol.md", "arm.py", "experiment.py"]
    trace = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                 train_seed=TRAIN_SEED, train_scenes=len(train_q), test_scenes=N*len(SEEDS),
                 threads=torch.get_num_threads(),
                 hashes={file: hashlib.sha256((HERE/file).read_bytes()).hexdigest() for file in files})
    (out/"environment.json").write_text(json.dumps(trace, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE/"results")
    main(parser.parse_args().out)
