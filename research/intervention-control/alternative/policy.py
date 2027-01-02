"""A3. Paired imitation of posture selectors, with one decision before any test probes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn

from arm import EDITS, PROBES, Q_MAX, perp, sample
from experiment import N, SEEDS, TRAIN_SEED
from readiness import SETS, branches, draw, outcomes, selectors, summarize, write


HERE = Path(__file__).resolve().parent
TRAIN = tuple(range(74001, 74006))
TEST = tuple(range(75001, 75017))
NTRAIN = 12288
PAIRS = dict(NetP="Forecast", NetG="Goal")
REFERENCES = ("Forecast", "Goal", "Axis", "Random")
RATIOS = ("P", "E", "R", "pred_mm", "response_mm", "effort")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def fingerprint(net):
    return digest(np.concatenate([v.detach().numpy().ravel() for v in net.parameters()]))


def prior_poses():
    seen = {x.tobytes() for x in sample(TRAIN_SEED, 49152)[0]}
    for seed in SEEDS:
        seen.update(x.tobytes() for x in sample(seed, N)[0])
    for seed in SETS:
        seen.update(x.tobytes() for x in draw(seed)[0])
    return seen


def fresh(seed, count, seen):
    q, axis = draw(seed, count)
    n = len(seen)
    seen.update(x.tobytes() for x in q)
    if len(seen) != n+count:
        raise AssertionError("Repeated initial configuration")
    return q, axis


def features(q, axis):
    relative = np.arctan2(axis[:, 1], axis[:, 0])[:, None]-np.cumsum(q, axis=1)
    x = np.column_stack((q/Q_MAX, np.sin(q), np.cos(q), np.cos(2*relative), np.sin(2*relative)))
    return torch.from_numpy(x.astype(np.float32))


def training_labels(origin, axis):
    labels = {name: [] for name in PAIRS}
    for start in range(0, len(origin), 512):
        block = slice(start, start+512)
        poses, _ = branches(origin[block])
        values, _ = outcomes(poses, axis[block], PROBES, 3, check_bounds=False)
        rules = selectors(poses, axis[block], values)
        for name, teacher in PAIRS.items():
            labels[name].append(rules[teacher])
    return {name: torch.from_numpy(np.concatenate(v)) for name, v in labels.items()}


def fit_pair(seed, seen):
    q, axis = fresh(seed, NTRAIN, seen)
    x = features(q, axis)
    labels = training_labels(q, axis)
    torch.manual_seed(seed+100)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 64),
                        nn.SiLU(), nn.Linear(64, 2))
    models = {name: copy.deepcopy(net) for name in PAIRS}
    opt = {k: torch.optim.AdamW(v.parameters(), lr=.002, weight_decay=.01)
           for k, v in models.items()}
    order = torch.stack([torch.randperm(len(x)) for _ in range(40)])
    for epoch in order:
        for batch in epoch.split(256):
            for name, model in models.items():
                opt[name].zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(x[batch]), labels[name][batch])
                loss.backward()
                opt[name].step()
    records = []
    for name, model in models.items():
        model.eval().requires_grad_(False)
        pred = model(x).argmax(1)
        records.append(dict(pair=seed, name=name, n=len(x), init=seed+100,
                            scene_hash=digest(np.column_stack((q, axis))),
                            labels_hash=digest(labels[name].numpy()),
                            initial_hash=fingerprint(net), batches_hash=digest(order.numpy()),
                            weights_hash=fingerprint(model),
                            train_accuracy=(pred == labels[name]).double().mean().item()))
    return models, records


def decide(models, q, axis):
    x = features(q, axis)
    return {(seed, name): model(x).argmax(1).numpy()
            for seed, pair in models.items() for name, model in pair.items()}


def pack(bits):
    return np.packbits(bits, bitorder="big").tobytes().hex()


def score(seed, q, axis, decisions):
    poses, check = branches(q)
    values, _ = outcomes(poses, axis, PROBES, 3, check_bounds=False)
    rules = selectors(poses, axis, values)
    choices = dict(decisions)
    choices.update({(0, name): rules[name] for name in REFERENCES})
    records, checks = [], []
    for condition, actual in (("primary", axis), ("rotated", perp(axis))):
        raw, report = outcomes(poses, actual, EDITS, 6)
        checks.append(dict(seed=seed, condition=condition, **check, **report))
        for (pair, name), action in choices.items():
            accuracy = np.mean(action == rules[PAIRS[name]]) if pair else ""
            records.append(dict(seed=seed, condition=condition, pair=pair, method=name,
                                accuracy=accuracy, **summarize(raw, action)))
    return records, checks


def decision(x):
    return int(x["P"] <= .95 and x["E"] >= 1.05 and x["R"] >= 1.05 and x["pred_mm"] < 1.)


def aggregate(records):
    ratios, tests, summary = [], [], []
    for condition in ("primary", "rotated"):
        rows = {(r["pair"], r["method"], r["seed"]): r for r in records if r["condition"] == condition}
        def matrix(name, k):
            return np.array([[rows[pair if name in PAIRS else 0, name, seed][k]
                              for seed in TEST] for pair in TRAIN])
        for method in (*PAIRS, *REFERENCES):
            fields = list(summarize_fields())
            if method in PAIRS:
                fields.append("accuracy")
            v = {k: np.median(np.median(matrix(method, k), axis=0)) for k in fields}
            summary.append(dict(condition=condition, method=method, **v))
        for method in PAIRS:
            bases = (("NetG",) if method == "NetP" else ()) + REFERENCES
            for base in bases:
                x = {k: matrix(method, k)/matrix(base, k) for k in RATIOS}
                row = dict(condition=condition, method=method, base=base)
                for k, v in x.items():
                    med = np.median(v, axis=0)
                    row.update({k: np.median(med), k+"_min": np.min(med), k+"_max": np.max(med)})
                ratios.append(row)
                if base != "NetG":
                    continue
                for axis, seeds, group in ((0, TEST, "test"), (1, TRAIN, "pair")):
                    for i, seed in enumerate(seeds):
                        m = {k: np.median(v, axis=axis)[i] for k, v in x.items()}
                        tests.append(dict(condition=condition, group=group, seed=seed,
                                          **m, passed=decision(m)))
    return summary, ratios, tests


def summarize_fields():
    return ("P", "E", "R", "pred_mm", "goal_mm", "oracle_mm", "response_mm", "effort",
            "feasible", "reachable")


def main(out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    seen = prior_poses()
    models, training = {}, []
    for seed in TRAIN:
        models[seed], fit = fit_pair(seed, seen)
        training.extend(fit)
        print("Fitted pair", seed, flush=True)
    write(out/"training.csv", training)
    scenes, commitments = {}, []
    for seed in TEST:
        q, axis = fresh(seed, N, seen)
        actions = decide(models, q, axis)
        scenes[seed] = (q, axis, actions)
        bits = {f"{p}_{k}": pack(v) for (p, k), v in actions.items()}
        commitments.append(dict(seed=seed, scene_hash=digest(np.column_stack((q, axis))), **bits))
    write(out/"actions.csv", commitments)
    print("Recorded all test choices. Starting evaluation.", flush=True)
    records, checks = [], []
    for seed, inputs in scenes.items():
        rows, diagnostics = score(seed, *inputs)
        records.extend(rows)
        checks.extend(diagnostics)
        print("Evaluated", seed, flush=True)
    write(out/"models.csv", records)
    write(out/"checks.csv", checks)
    summary, ratios, tests = aggregate(records)
    write(out/"summary.csv", summary)
    write(out/"ratios.csv", ratios)
    write(out/"decisions.csv", tests)
    files = ("protocol_a3.md", "arm.py", "endpoint.py", "bound.py", "experiment.py",
             "readiness.py", "policy.py")
    trace = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                 threads=torch.get_num_threads(), pairs=len(TRAIN), training_per_pair=NTRAIN,
                 test_scenes=N*len(TEST), hashes={f: hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                                                for f in files})
    (out/"environment.json").write_text(json.dumps(trace, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE/"a3")
    main(parser.parse_args().out)
