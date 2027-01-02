"""Shared data, heads and provenance for the new, paired Gram-VLA runs."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
TOY = HERE.parents[1] / "gram-vla-toy"
ROOT = TOY / "runs" / "intervention_control"
sys.path.insert(0, str(TOY))
import numpy as np
import torch
from gram_vla.data import generate_bundles
from gram_vla.train import load_config
from gram_vla.model import build_model
torch.set_num_threads(1)

HEADS = ("C2", "Q0.25", "Qbase")


def jobs():
    return [(1301 + i, 241 + i * 3 + j, h)
            for j in range(3) for i in range(12) for h in HEADS]


def data(split):
    return generate_bundles(4096, 512, 128, 512, split)


def path(job):
    split, seed, head = job
    return ROOT / "E13" / f"d{split}_s{seed}" / head


def config(job):
    split, seed, head = job
    cfg = load_config(TOY / "configs/v2_matched.toml")
    keys = ("width", "n_layers", "n_heads", "n_bins", "bin_low", "bin_high",
            "intervene_after", "legacy_rank2_code_scale", "lr", "weight_decay",
            "steps", "batch_size", "val_every", "kappa", "min_action_sep",
            "n_train", "n_val", "n_cal", "n_test")
    cfg = {k:cfg[k] for k in keys}
    assert [cfg[k] for k in keys] == [64, 4, 4, 33, -1., 1., 2, True, .0003, .01,
                                     5000, 32, 250, .45, .2, 4096, 512, 128, 512]
    return dict(cfg, data_seed=split, seed=seed, head="C", rank=2, arm=head)


def centered(t):
    return t - t.mean(0)


def build(job):
    cfg = config(job)
    m = build_model(cfg, job[1])
    h = job[2]
    ref = m.psi[:, :2]
    a = m.centers
    if h == "Q0.25":
        q = torch.stack((-a, -.25 * a.square()), 1)
    elif h == "Qbase":
        q = torch.stack((-a, -a.square()), 1)
        q = (q.double() * centered(ref.double()).norm(dim=0) /
             centered(q.double()).norm(dim=0)).float()
    elif h == "C2":
        q = ref.clone()
    else:
        raise ValueError(h)
    ref.copy_(q * (centered(ref).norm() / centered(q).norm()))
    return m


def load(job):
    m = build(job)
    state = torch.load(path(job) / "5000.pt", map_location="cpu", weights_only=True)
    for k in ("centers", "psi", "P_x", "P_y"):
        assert torch.equal(state[k], getattr(m, k))
    m.load_state_dict(state)
    return m.double().eval().requires_grad_(False)


def read(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    tmp.replace(p)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_protocol():
    recorded = (HERE / "protocol.sha256").read_text().split()[0]
    assert recorded == digest(HERE / "protocol.md")
    return recorded


def run_pool(worker, todo, workers):
    with ProcessPoolExecutor(workers) as pool:
        for i, status in enumerate(pool.map(worker, todo), 1):
            print(i, "/", len(todo), status, flush=True)
