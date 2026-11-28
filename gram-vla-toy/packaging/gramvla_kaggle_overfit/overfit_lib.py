"""Fixed-batch RGB overfit. Torch and numpy only.

The transformer block and the rank-6 Fourier basis are the v3 definitions
from gram_vla.model, copied here so this folder does not import the checkout.
Shared trunk weights are copied from one snapshot. Head A and head C do not
depend on the global RNG lining up after their motor layers diverge.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

N_AXES = 6
N_BINS = 33
N_VISUAL = 16
RANK = 6
TASK_ROW = {3: 0, 7: 1}
AXIS_NAMES = ("x", "y", "z", "axis_angle1", "axis_angle2", "axis_angle3")
SHARED_PREFIXES = ("cnn.", "position", "instruction.", "readout", "blocks.", "gripper.")


class Block(nn.Module):
    """Pre-norm transformer block. Attention is bidirectional and has no dropout."""

    def __init__(self, width: int, n_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, n_heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        normed = self.norm1(hidden)
        attended, _ = self.attn(normed, normed, normed, need_weights=False)
        hidden = hidden + attended
        return hidden + self.mlp(self.norm2(hidden))


def fourier_codes(centers: Tensor, n_harmonics: int = 3) -> Tensor:
    """Sine-cosine pairs on a half-turn, then per-bin normalization."""
    if not 1 <= n_harmonics <= 4:
        raise ValueError("Fourier codes have one to four harmonics")
    weights = (1.0, 0.5, 0.25, 0.125)[:n_harmonics]
    theta = math.pi * (centers + 1.0) / 2.0
    columns = []
    for freq, weight in zip(range(1, n_harmonics + 1), weights, strict=True):
        columns.append(weight * torch.cos(freq * theta))
        columns.append(weight * torch.sin(freq * theta))
    codes = torch.stack(columns, dim=-1)
    return codes / codes.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def soft_targets(actions: Tensor, centers: Tensor) -> Tensor:
    """Mass on two neighboring centers. The mean of the target equals the clamped action."""
    if centers.ndim != 1 or centers.numel() < 2:
        raise ValueError("centers must be a 1-D grid with at least two bins")
    delta = centers[1] - centers[0]
    if float(delta) == 0.0:
        raise ValueError("soft targets refuse a zero span")
    pos = ((actions - centers[0]) / delta).clamp(0, centers.numel() - 1)
    lo = torch.floor(pos).to(dtype=torch.long)
    hi = torch.clamp(lo + 1, max=centers.numel() - 1)
    frac = (pos - lo.to(dtype=pos.dtype)).clamp(0, 1)
    frac = torch.where(hi == lo, torch.zeros_like(frac), frac)
    out = actions.new_zeros(*actions.shape, centers.numel())
    out.scatter_add_(-1, lo.unsqueeze(-1), (1.0 - frac).unsqueeze(-1))
    out.scatter_add_(-1, hi.unsqueeze(-1), frac.unsqueeze(-1))
    return out


def soft_nll(logits: Tensor, target: Tensor) -> Tensor:
    log_p = torch.log_softmax(logits, dim=-1)
    return -(target * log_p).sum(dim=-1).mean()


class RgbPolicy(nn.Module):
    def __init__(self, head: str, width: int = 320, n_layers: int = 8, n_heads: int = 8) -> None:
        super().__init__()
        if head not in {"A", "C"}:
            raise ValueError("head must be A or C")
        if width % n_heads != 0:
            raise ValueError("width must be divisible by n_heads")
        self.head = head
        self.width = int(width)
        self.n_layers = int(n_layers)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(256, width, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
        )
        n_tokens = N_VISUAL + 2
        self.position = nn.Parameter(torch.zeros(n_tokens, width))
        self.instruction = nn.Embedding(len(TASK_ROW), width)
        self.readout = nn.Parameter(torch.zeros(width))
        self.blocks = nn.ModuleList(Block(width, n_heads) for _ in range(n_layers))
        self.gripper = nn.Linear(width, 1)
        basis_axis = torch.linspace(-1.0, 1.0, N_BINS)
        basis = fourier_codes(basis_axis, n_harmonics=RANK // 2)
        self.register_buffer("basis", basis)
        if head == "A":
            self.dense = nn.ModuleList(nn.Linear(width, N_BINS) for _ in range(N_AXES))
            self.proj = None
        else:
            self.dense = None
            self.proj = nn.ModuleList(nn.Linear(width, RANK, bias=False) for _ in range(N_AXES))
        if self.basis.requires_grad:
            raise RuntimeError("the smooth basis must stay fixed")

    def forward(self, image: Tensor, task_id: Tensor) -> dict[str, Tensor]:
        if image.ndim != 4 or image.shape[1:] != (3, 128, 128):
            raise ValueError(f"image must be [B,3,128,128], got {tuple(image.shape)}")
        if image.dtype != torch.float32:
            raise ValueError("image must be float32 in [0, 1]")
        visual = self.cnn(image)
        if visual.shape[-2:] != (4, 4):
            raise RuntimeError(f"CNN grid is {tuple(visual.shape[-2:])}, expected 4x4")
        tokens = visual.flatten(2).transpose(1, 2)
        rows = torch.as_tensor([TASK_ROW[int(task)] for task in task_id.tolist()], device=image.device)
        instruction = self.instruction(rows).unsqueeze(1)
        readout = self.readout.view(1, 1, -1).expand(image.shape[0], -1, -1)
        hidden = torch.cat((tokens, instruction, readout), dim=1) + self.position
        for block in self.blocks:
            hidden = block(hidden)
        features = hidden[:, -1]
        return {"logits": self._logits(features), "gripper_logit": self.gripper(features).squeeze(-1)}

    def _logits(self, features: Tensor) -> Tensor:
        if self.head == "A":
            return torch.stack([layer(features) for layer in self.dense], dim=1)
        projected = torch.stack([layer(features) for layer in self.proj], dim=1)
        return torch.einsum("bar,kr->bak", projected, self.basis)

    def parameter_report(self) -> dict[str, int]:
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        full = sum(tensor.numel() for tensor in self.state_dict().values())
        return {
            "full": int(full),
            "trainable": int(trainable),
            "frozen_basis": int(self.basis.numel()),
            "head": self.head,
            "width": self.width,
            "layers": self.n_layers,
        }


def _shared_key(name: str) -> bool:
    return name.startswith(SHARED_PREFIXES) or name in {"position", "readout"}


def shared_snapshot(seed: int, width: int = 320, n_layers: int = 8, n_heads: int = 8) -> dict[str, Tensor]:
    """One trunk initialization. Both heads copy these tensors."""
    torch.manual_seed(int(seed))
    probe = RgbPolicy("C", width=width, n_layers=n_layers, n_heads=n_heads)
    return {name: tensor.detach().cpu().clone() for name, tensor in probe.state_dict().items() if _shared_key(name)}


def _init_motor(policy: RgbPolicy, seed: int) -> None:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + (11 if policy.head == "A" else 29))
    layers = policy.dense if policy.head == "A" else policy.proj
    for layer in layers:
        weight = torch.randn(layer.weight.shape, generator=generator) / math.sqrt(layer.in_features)
        layer.weight.data.copy_(weight)
        if layer.bias is not None:
            layer.bias.data.zero_()


def load_shared(policy: RgbPolicy, snapshot: dict[str, Tensor]) -> None:
    own = policy.state_dict()
    for name, tensor in snapshot.items():
        if name not in own:
            raise KeyError(name)
        own[name].copy_(tensor)


def build_policy(head: str, seed: int, width: int = 320, n_layers: int = 8, n_heads: int = 8) -> RgbPolicy:
    snapshot = shared_snapshot(seed, width=width, n_layers=n_layers, n_heads=n_heads)
    policy = RgbPolicy(head, width=width, n_layers=n_layers, n_heads=n_heads)
    load_shared(policy, snapshot)
    _init_motor(policy, seed)
    policy.float()
    return policy


def shared_equal(left: RgbPolicy, right: RgbPolicy) -> bool:
    left_state = left.state_dict()
    right_state = right.state_dict()
    names = [name for name in left_state if _shared_key(name)]
    return all(torch.equal(left_state[name], right_state[name]) for name in names)


def load_batch(path: Path) -> dict[str, Tensor]:
    """Numeric npz only. uint8 RGB is scaled by 255. Frames are not rotated."""
    with np.load(path, allow_pickle=False) as blob:
        image = np.asarray(blob["image"])
        task_id = np.asarray(blob["task_id"])
        action = np.asarray(blob["action"])
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / np.float32(255.0)
    else:
        image = image.astype(np.float32)
    if image.ndim != 4 or image.shape[1:] != (3, 128, 128):
        raise ValueError(f"image must be [B,3,128,128], got {image.shape}")
    if task_id.shape != (image.shape[0],) or action.shape != (image.shape[0], 7):
        raise ValueError("task_id or action does not match the image batch")
    if not np.isfinite(image).all() or not np.isfinite(action).all():
        raise ValueError("batch contains a non-finite value")
    return {
        "image": torch.from_numpy(np.ascontiguousarray(image)),
        "task_id": torch.from_numpy(np.ascontiguousarray(task_id.astype(np.int64))),
        "action": torch.from_numpy(np.ascontiguousarray(action.astype(np.float32))),
    }


def load_centers(path: Path) -> Tensor:
    stats = json.loads(Path(path).read_text())
    by_name = {axis["name"]: axis for axis in stats["axes"]}
    rows = []
    for name in AXIS_NAMES:
        centers = by_name[name]["centers"]
        if len(centers) != N_BINS:
            raise ValueError(f"{name} does not have 33 train centers")
        rows.append(centers)
    tensor = torch.tensor(rows, dtype=torch.float32)
    if not torch.isfinite(tensor).all():
        raise ValueError("train centers are not finite")
    return tensor


def command_targets(action: Tensor, centers: Tensor) -> Tensor:
    low = centers[:, 0]
    high = centers[:, -1]
    clipped = action[:, :N_AXES].clamp(low, high)
    columns = [soft_targets(clipped[:, axis], centers[axis]) for axis in range(N_AXES)]
    target = torch.stack(columns, dim=1)
    if not torch.isfinite(target).all() or not torch.allclose(target.sum(dim=-1), torch.ones_like(target.sum(dim=-1))):
        raise RuntimeError("soft targets are not a distribution")
    return target


def pilot_loss(outputs: dict[str, Tensor], action: Tensor, centers: Tensor) -> dict[str, Tensor]:
    target = command_targets(action, centers)
    ce = soft_nll(outputs["logits"], target)
    label = action[:, N_AXES]
    bce = F.binary_cross_entropy_with_logits(outputs["gripper_logit"], label)
    if not torch.isfinite(ce) or not torch.isfinite(bce):
        raise RuntimeError("loss is not finite")
    return {"loss": ce + bce, "ce": ce, "bce": bce}


def decode_argmax(logits: Tensor, centers: Tensor) -> Tensor:
    index = logits.argmax(dim=-1)
    gathered = centers.unsqueeze(0).expand(index.shape[0], -1, -1).gather(-1, index.unsqueeze(-1))
    return gathered.squeeze(-1)


def nearest_admissible(action: Tensor, centers: Tensor) -> Tensor:
    """Nearest train-grid center to the command after clipping to q01/q99."""
    raw = action[:, :N_AXES]
    clipped = raw.clamp(centers[:, 0], centers[:, -1])
    distance = (clipped.unsqueeze(-1) - centers.unsqueeze(0)).abs()
    index = distance.argmin(dim=-1)
    return centers.unsqueeze(0).expand(raw.shape[0], -1, -1).gather(-1, index.unsqueeze(-1)).squeeze(-1)


def _class_fractions(values: Tensor) -> dict[str, float]:
    total = max(int(values.numel()), 1)
    return {
        "0": float((values < 0.5).sum() / total),
        "1": float((values >= 0.5).sum() / total),
    }


def _balanced_accuracy(prediction: Tensor, label: Tensor) -> float | None:
    pred = prediction >= 0.5
    true = label >= 0.5
    positive = int(true.sum())
    negative = int((~true).sum())
    if positive == 0 or negative == 0:
        return None
    true_positive = float((pred & true).sum() / positive)
    true_negative = float((~pred & ~true).sum() / negative)
    return 0.5 * (true_positive + true_negative)


def evaluate_batch(outputs: dict[str, Tensor], action: Tensor, centers: Tensor) -> dict:
    loss = pilot_loss(outputs, action, centers)
    decoded = decode_argmax(outputs["logits"], centers)
    nearest = nearest_admissible(action, centers)
    raw = action[:, :N_AXES]
    model_mae = (decoded - raw).abs().mean(dim=0)
    floor_mae = (nearest - raw).abs().mean(dim=0)
    prediction = (torch.sigmoid(outputs["gripper_logit"]) >= 0.5).to(dtype=action.dtype)
    payload = {
        "ce": float(loss["ce"].detach()),
        "bce": float(loss["bce"].detach()),
        "loss": float(loss["loss"].detach()),
        "mae_argmax": [float(value) for value in model_mae.detach().tolist()],
        "mae_nearest_admissible_bin": [float(value) for value in floor_mae.detach().tolist()],
        "gripper_balanced_accuracy": _balanced_accuracy(prediction, action[:, N_AXES]),
        "gripper_label_fraction": _class_fractions(action[:, N_AXES]),
        "gripper_prediction_fraction": _class_fractions(prediction),
    }
    numbers = [payload["ce"], payload["bce"], *payload["mae_argmax"], *payload["mae_nearest_admissible_bin"]]
    if not all(math.isfinite(value) for value in numbers):
        raise RuntimeError("evaluation produced a non-finite metric")
    return payload


def _optimizer_to_device(optimizer: torch.optim.Optimizer, device: str) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def check_first_backward(policy: RgbPolicy) -> dict:
    cnn = torch.zeros((), dtype=torch.float32)
    trunk = torch.zeros((), dtype=torch.float32)
    for name, parameter in policy.named_parameters():
        if parameter.grad is None:
            continue
        if not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"gradient of {name} is not finite")
        score = parameter.grad.detach().abs().sum()
        if name.startswith("cnn."):
            cnn = cnn + score
        if name.startswith("blocks."):
            trunk = trunk + score
    if float(cnn) == 0.0 or float(trunk) == 0.0:
        raise RuntimeError("CNN or trunk gradient is zero on the first backward")
    if policy.basis.requires_grad or policy.basis.grad is not None:
        raise RuntimeError("the C/A smooth basis received a gradient")
    return {"cnn_grad_abs": float(cnn), "trunk_grad_abs": float(trunk), "basis_fixed": True}


def package_root() -> Path:
    return Path(__file__).resolve().parent


def default_stats_path() -> Path:
    return package_root() / "data" / "action_stats.json"


def train_fixed_batch(
    batch_path: Path,
    head: str,
    device: str,
    steps: int,
    seed: int,
    out_dir: Path,
    resume: Path | None = None,
    width: int = 320,
    n_layers: int = 8,
    n_heads: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    stats_path: Path | None = None,
) -> dict:
    batch = load_batch(batch_path)
    centers = load_centers(stats_path or default_stats_path())
    policy = build_policy(head, seed, width=width, n_layers=n_layers, n_heads=n_heads)
    report = policy.parameter_report()
    print("parameters", json.dumps(report))
    policy.to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=weight_decay)
    start = 0
    if resume is not None:
        blob = torch.load(resume, map_location="cpu", weights_only=False)
        if blob.get("head") != head:
            raise RuntimeError(f"checkpoint head is {blob.get('head')}, asked for {head}")
        policy.load_state_dict(blob["model"])
        optimizer.load_state_dict(blob["optimizer"])
        _optimizer_to_device(optimizer, device)
        start = int(blob["step"])
    image = batch["image"].to(device)
    task_id = batch["task_id"].to(device)
    action = batch["action"].to(device)
    centers = centers.to(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    grad_check = None
    for step in range(start, start + int(steps)):
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        outputs = policy(image, task_id)
        losses = pilot_loss(outputs, action, centers)
        losses["loss"].backward()
        if grad_check is None:
            grad_check = check_first_backward(policy)
            grad_check["resumed"] = resume is not None
            print("grad_check", json.dumps(grad_check))
        optimizer.step()
        policy.eval()
        with torch.no_grad():
            metrics = evaluate_batch(policy(image, task_id), action, centers)
        metrics["step"] = step + 1
        history.append(metrics)
        print(json.dumps({"step": metrics["step"], "loss": metrics["loss"], "ce": metrics["ce"], "bce": metrics["bce"]}))
    payload = {
        "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": start + int(steps),
        "head": head,
        "seed": int(seed),
        "config": {
            "lr": lr,
            "weight_decay": weight_decay,
            "steps_this_call": int(steps),
            "width": width,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "rank": RANK,
            "n_bins": N_BINS,
            "sim_camera_transform": "unconfirmed",
            "gripper_label": "dataset 0/1",
            "mp4_rotated": False,
        },
        "grad_check": grad_check,
        "parameters": report,
    }
    torch.save(payload, out_dir / "latest.pt")
    (out_dir / "metrics.json").write_text(json.dumps({"parameters": report, "grad_check": grad_check, "history": history}, indent=2))
    return payload


def verify_checkpoint(batch_path: Path, checkpoint: Path, device: str, stats_path: Path | None = None) -> dict:
    batch = load_batch(batch_path)
    centers = load_centers(stats_path or default_stats_path()).to(device)
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = RgbPolicy(str(blob["head"]), width=int(blob["config"]["width"]), n_layers=int(blob["config"]["n_layers"]), n_heads=int(blob["config"]["n_heads"]))
    policy.load_state_dict(blob["model"])
    policy.to(device).eval()
    if policy.basis.requires_grad:
        raise RuntimeError("loaded basis is trainable")
    with torch.no_grad():
        outputs = policy(batch["image"].to(device), batch["task_id"].to(device))
        metrics = evaluate_batch(outputs, batch["action"].to(device), centers)
    if not torch.isfinite(outputs["logits"]).all():
        raise RuntimeError("verified forward is not finite")
    result = {
        "loaded": True,
        "step": int(blob["step"]),
        "head": blob["head"],
        "seed": int(blob["seed"]),
        "basis_fixed": True,
        "metrics": metrics,
        "image_shape": list(batch["image"].shape),
        "task_id_shape": list(batch["task_id"].shape),
        "action_shape": list(batch["action"].shape),
    }
    print(json.dumps({"verify": {key: result[key] for key in ("loaded", "step", "head", "basis_fixed", "image_shape")}}))
    return result
