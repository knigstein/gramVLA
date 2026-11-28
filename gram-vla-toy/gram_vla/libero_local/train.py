"""Train one frozen-feature motor head. The test split is not read."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from gram_vla.data import bin_centers
from gram_vla.libero_local.heads import MotorHead, init_paired
from gram_vla.libero_local.quantize import soft_batch
from gram_vla.libero_local.shards import load_aligned


def row_ids(manifest: np.lib.npyio.NpzFile) -> list[str]:
    return [
        f"{int(episode)}:{int(frame)}"
        for episode, frame in zip(manifest["episode_id"], manifest["frame_id"], strict=True)
    ]


def _episode_mae(error: np.ndarray, episodes: np.ndarray) -> float:
    scores = []
    for episode_id in np.unique(episodes):
        scores.append(float(error[episodes == episode_id].mean()))
    return float(np.mean(scores))


def normalized_mae(logits: Tensor, encoded: np.ndarray, episodes: np.ndarray, constant: np.ndarray) -> float:
    centers = bin_centers(logits.shape[-1], -1.0, 1.0)
    choice = logits.argmax(dim=-1).cpu()
    decoded = centers[choice].numpy()
    active = ~constant
    gap = np.abs(decoded[:, active] - encoded[:, active])
    frame = gap.mean(axis=1)
    return _episode_mae(frame, episodes)


def loss_on(head: MotorHead, features: Tensor, encoded: Tensor, grip: Tensor, soft: Tensor) -> Tensor:
    logits, grip_logits = head(features)
    nll = -(soft * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
    grip_loss = F.cross_entropy(grip_logits, grip)
    return nll + grip_loss


def train_one(manifest_path: Path, feature_root: Path, out: Path, cfg: dict, kind: str, seed: int, force: bool) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.csv"
    if metrics_path.exists() and (out / "checkpoint.pt").exists() and not force:
        return {"skipped": True, "dir": str(out)}
    contract = json.loads(Path(cfg["contract_json"]).read_text())
    if contract["status"] != "accepted":
        raise RuntimeError("action contract is not accepted; training stays blocked")
    manifest = np.load(manifest_path, allow_pickle=True)
    features, origin = load_aligned(feature_root, row_ids(manifest))
    if origin != "qwen" and not cfg.get("allow_fixture"):
        raise RuntimeError("feature cache is not a Qwen extraction")
    split = manifest["split"]
    train_rows = np.flatnonzero(split == "train")
    val_rows = np.flatnonzero(split == "val")
    encoded = manifest["encoded"]
    grip = (manifest["action"][:, 6] > 0).astype(np.int64)
    constant = np.array(contract["bounds"]["constant"], dtype=bool)
    torch.manual_seed(int(seed))
    head = MotorHead(kind, features.shape[1], int(cfg["rank"]), int(cfg["n_bins"]), int(seed))
    train_features = torch.as_tensor(features[train_rows], dtype=torch.float32)
    reference = None
    if kind != "C":
        probe = MotorHead("C", features.shape[1], int(cfg["rank"]), int(cfg["n_bins"]), int(seed))
        reference = init_paired(probe, train_features, int(seed), None)
    init_paired(head, train_features, int(seed), reference)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])
    )
    order_rng = np.random.default_rng(int(seed))
    soft_train = soft_batch(encoded[train_rows], int(cfg["n_bins"]))
    permutation = order_rng.permutation(len(train_rows))
    cursor = 0
    batch_size = int(cfg["batch_size"])
    best = None
    fields = ["step", "train_loss", "val_mae", "val_nll"]
    episodes = manifest["episode_id"]
    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for step in range(1, int(cfg["max_steps"]) + 1):
            if len(permutation) <= batch_size:
                batch = permutation
                permutation = order_rng.permutation(len(train_rows))
            else:
                if cursor + batch_size > len(permutation):
                    permutation = order_rng.permutation(len(train_rows))
                    cursor = 0
                batch = permutation[cursor : cursor + batch_size]
                cursor += batch_size
            optimizer.zero_grad(set_to_none=True)
            loss = loss_on(
                head,
                train_features[batch],
                torch.as_tensor(encoded[train_rows][batch]),
                torch.as_tensor(grip[train_rows][batch]),
                soft_train[batch],
            )
            loss.backward()
            optimizer.step()
            if step % int(cfg["val_every"]) == 0 or step == int(cfg["max_steps"]):
                val_mae = validate_split(head, features, encoded, episodes, val_rows, constant)
                val_nll = _nll(head, features, encoded, rows=val_rows, n_bins=int(cfg["n_bins"]))
                writer.writerow(
                    {"step": step, "train_loss": float(loss), "val_mae": val_mae, "val_nll": val_nll}
                )
                handle.flush()
                if best is None or val_mae < best[0] - 1e-12 or (
                    abs(val_mae - best[0]) <= 1e-12 and step < best[1]
                ):
                    best = (val_mae, step)
                    torch.save(
                        {"head": kind, "seed": int(seed), "step": step, "state": head.state_dict()},
                        out / "checkpoint.pt",
                    )
    saved = torch.load(out / "checkpoint.pt", weights_only=True)
    head.load_state_dict(saved["state"])
    test_rows = np.flatnonzero(split == "test")
    test_mae = validate_split(head, features, encoded, episodes, test_rows, constant)
    baseline = _constant_mae(encoded, episodes, train_rows, test_rows, constant)
    grip_scores = _grip_scores(head, features, grip, train_rows, test_rows)
    summary = {
        "skipped": False,
        "head": kind,
        "seed": int(seed),
        "origin": origin,
        "best_val_mae": best[0],
        "best_step": best[1],
        "test_mae": test_mae,
        "baseline_test_mae": baseline,
        "grip": grip_scores,
        "parameters": head.trainable_parameter_count(),
        "n_train": int(len(train_rows)),
        "n_val": int(len(val_rows)),
        "n_test": int(len(test_rows)),
        "dir": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _constant_mae(encoded, episodes, train_rows, test_rows, constant) -> float:
    center = encoded[train_rows].mean(axis=0)
    active = ~constant
    gap = np.abs(encoded[test_rows][:, active] - center[active])
    return _episode_mae(gap.mean(axis=1), episodes[test_rows])


def _grip_scores(head: MotorHead, features, grip, train_rows, test_rows) -> dict:
    head.eval()
    with torch.no_grad():
        _, logits = head(torch.as_tensor(features[test_rows], dtype=torch.float32))
    predicted = logits.argmax(dim=-1).numpy()
    target = grip[test_rows]
    majority = int(np.bincount(grip[train_rows]).argmax())
    scores = {}
    for name, guess in (("head", predicted), ("majority", np.full_like(target, majority))):
        hit = guess == target
        scores[f"{name}_accuracy"] = float(hit.mean())
        positive = target == 1
        guessed = guess == 1
        true_positive = float(np.logical_and(positive, guessed).sum())
        scores[f"{name}_precision_close"] = true_positive / max(float(guessed.sum()), 1.0)
        scores[f"{name}_recall_close"] = true_positive / max(float(positive.sum()), 1.0)
        precision = scores[f"{name}_precision_close"]
        recall = scores[f"{name}_recall_close"]
        scores[f"{name}_f1_close"] = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    head.train()
    return scores


def _nll(head: MotorHead, features: np.ndarray, encoded: np.ndarray, rows: np.ndarray, n_bins: int) -> float:
    head.eval()
    with torch.no_grad():
        logits, _ = head(torch.as_tensor(features[rows], dtype=torch.float32))
        soft = soft_batch(encoded[rows], n_bins)
        value = float((-(soft * logits.log_softmax(dim=-1)).sum(dim=-1)).mean())
    head.train()
    return value


def validate_split(head: MotorHead, features: np.ndarray, encoded: np.ndarray, episodes: np.ndarray, rows: np.ndarray, constant: np.ndarray) -> float:
    head.eval()
    with torch.no_grad():
        logits, _ = head(torch.as_tensor(features[rows], dtype=torch.float32))
    mae = normalized_mae(logits, encoded[rows], episodes[rows], constant)
    head.train()
    return mae
