"""RGB trunk and the A/C motor readouts for the two-task LIBERO pilot.

The transformer block and the rank-6 smooth basis come from the existing
model. The CNN and the 18-token layout are the RGB entry. C keeps the
33 by 6 basis fixed. A replaces it with a dense logit map.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from gram_vla.data import bin_centers, soft_nll, soft_targets
from gram_vla.libero_rgb.prepare import CONSTANT_SPAN, N_BINS, TASKS
from gram_vla.model import Block, fourier_codes

N_AXES = 6
N_VISUAL = 16
TASK_ROW = {task_id: index for index, task_id in enumerate(sorted(TASKS))}


class RgbPolicy(nn.Module):
    """CNN, shared trunk, one instruction token, one readout, A or C, one gripper logit."""

    def __init__(
        self,
        head: str,
        width: int = 320,
        n_layers: int = 8,
        n_heads: int = 8,
        rank: int = 6,
        n_bins: int = N_BINS,
        seed: int = 1,
    ) -> None:
        super().__init__()
        if head not in {"A", "C"}:
            raise ValueError("the RGB pilot trains heads A and C")
        if rank != 6:
            raise ValueError("the RGB pilot reuses the rank-6 smooth basis")
        if width % n_heads != 0:
            raise ValueError("width must be divisible by n_heads")
        if n_bins != N_BINS:
            raise ValueError("the RGB pilot uses 33 bins")
        self.head = head
        self.width = int(width)
        self.rank = int(rank)
        self.n_bins = int(n_bins)
        torch.manual_seed(int(seed))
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
        self.position = nn.Parameter(torch.randn(n_tokens, width) / math_sqrt(width))
        self.instruction = nn.Embedding(len(TASK_ROW), width)
        self.readout = nn.Parameter(torch.randn(width) / math_sqrt(width))
        self.blocks = nn.ModuleList(Block(width, n_heads) for _ in range(n_layers))
        self.gripper = nn.Linear(width, 1)
        centers = bin_centers(n_bins, -1.0, 1.0)
        basis = fourier_codes(centers, n_harmonics=rank // 2)
        self.register_buffer("basis_centers", centers)
        self.register_buffer("basis", basis)
        if head == "A":
            self.dense = nn.ModuleList(nn.Linear(width, n_bins) for _ in range(N_AXES))
            self.proj = None
        else:
            self.dense = None
            self.proj = nn.ModuleList(nn.Linear(width, rank, bias=False) for _ in range(N_AXES))
        if any(parameter.requires_grad for parameter in [self.basis]):
            raise RuntimeError("the smooth basis must be a fixed buffer")

    def forward(self, image: Tensor, task_id: Tensor) -> dict[str, Tensor]:
        if image.ndim != 4 or image.shape[1:] != (3, 128, 128):
            raise ValueError(f"image must be [B,3,128,128], got {tuple(image.shape)}")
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
        return {
            "logits": self._logits(features),
            "gripper_logit": self.gripper(features).squeeze(-1),
        }

    def _logits(self, features: Tensor) -> Tensor:
        if self.head == "A":
            return torch.stack([layer(features) for layer in self.dense], dim=1)
        projected = torch.stack([layer(features) for layer in self.proj], dim=1)
        return torch.einsum("bar,kr->bak", projected, self.basis)

    def parameter_report(self) -> dict[str, int]:
        def count(module: nn.Module | None) -> int:
            if module is None:
                return 0
            return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)

        trunk = count(self.blocks) + self.position.numel() + count(self.instruction) + self.readout.numel()
        motor = count(self.dense) + count(self.proj)
        return {
            "trainable": sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad),
            "cnn": count(self.cnn),
            "trunk": int(trunk),
            "gripper": count(self.gripper),
            "motor": motor,
            "frozen_basis": int(self.basis.numel()),
            "head": self.head,
            "width": self.width,
            "layers": len(self.blocks),
        }


def math_sqrt(value: int) -> float:
    return float(value) ** 0.5


def axis_soft_targets(values: Tensor, centers: Tensor) -> Tensor:
    """Linear mass on two neighboring command centers. A collapsed axis is not divided."""
    if centers.ndim != 1 or centers.numel() != N_BINS:
        raise ValueError("each axis needs 33 centers")
    span = float(centers[-1] - centers[0])
    if span < CONSTANT_SPAN:
        target = values.new_zeros(*values.shape, N_BINS)
        target[..., 0] = 1.0
        return target
    target = soft_targets(values, centers)
    if not torch.isfinite(target).all():
        raise RuntimeError("soft targets are not finite")
    return target


def command_targets(action: Tensor, centers: Tensor) -> Tensor:
    """Clip each continuous axis to its train quantiles, then build the soft target."""
    low = centers[:, 0]
    high = centers[:, -1]
    clipped = action[:, :N_AXES].clamp(low, high)
    columns = [axis_soft_targets(clipped[:, axis], centers[axis]) for axis in range(N_AXES)]
    return torch.stack(columns, dim=1)


def pilot_loss(outputs: dict[str, Tensor], action: Tensor, centers: Tensor) -> dict[str, Tensor]:
    target = command_targets(action, centers)
    ce = soft_nll(outputs["logits"], target)
    label = action[:, N_AXES].to(dtype=outputs["gripper_logit"].dtype)
    bce = F.binary_cross_entropy_with_logits(outputs["gripper_logit"], label)
    if not torch.isfinite(ce) or not torch.isfinite(bce):
        raise RuntimeError("pilot loss is not finite")
    return {"loss": ce + bce, "ce": ce, "bce": bce, "target": target}


def decode_commands(logits: Tensor, centers: Tensor, how: str) -> Tensor:
    """Map bin logits to the command scale. ``how`` is argmax or mean."""
    if how == "argmax":
        index = logits.argmax(dim=-1)
        return centers.unsqueeze(0).expand(index.shape[0], -1, -1).gather(-1, index.unsqueeze(-1)).squeeze(-1)
    if how == "mean":
        probability = torch.softmax(logits, dim=-1)
        return (probability * centers.unsqueeze(0)).sum(dim=-1)
    raise ValueError(how)


def gripper_prediction(logit: Tensor) -> Tensor:
    return (torch.sigmoid(logit) >= 0.5).to(dtype=logit.dtype)


def _safe_rate(hit: int, total: int) -> float | None:
    if total == 0:
        return None
    return hit / total


def gripper_scores(prediction: Tensor, label: Tensor) -> dict[str, float | None]:
    pred = prediction >= 0.5
    true = label >= 0.5
    tp = int((pred & true).sum())
    tn = int((~pred & ~true).sum())
    fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum())
    recall = _safe_rate(tp, tp + fn)
    precision = _safe_rate(tp, tp + fp)
    true_negative = _safe_rate(tn, tn + fp)
    if recall is None or true_negative is None:
        balanced = None
    else:
        balanced = 0.5 * (recall + true_negative)
    if tp + fn == 0 and tp + fp == 0:
        f1 = None
    elif precision is None or recall is None or precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {"balanced_accuracy": balanced, "f1": f1}


def command_mae(decoded: Tensor, action: Tensor, centers: Tensor) -> dict[str, float | list[float]]:
    error = (decoded.detach() - action[:, :N_AXES].detach()).abs().mean(dim=0)
    span = centers[:, -1] - centers[:, 0]
    active = span >= CONSTANT_SPAN
    if not bool(active.any()):
        normalized = 0.0
    else:
        normalized = float((error[active] / span[active]).mean())
    return {
        "per_axis": [float(value) for value in error.tolist()],
        "normalized": normalized,
    }


def evaluate_tensors(outputs: dict[str, Tensor], action: Tensor, centers: Tensor) -> dict:
    """Argmax is the main decoder. Mean is logged beside it."""
    loss = pilot_loss(outputs, action, centers)
    argmax = decode_commands(outputs["logits"], centers, "argmax")
    mean = decode_commands(outputs["logits"], centers, "mean")
    argmax_mae = command_mae(argmax, action, centers)
    mean_mae = command_mae(mean, action, centers)
    scores = gripper_scores(gripper_prediction(outputs["gripper_logit"]), action[:, N_AXES])
    payload = {
        "ce": float(loss["ce"].detach()),
        "bce": float(loss["bce"].detach()),
        "loss": float(loss["loss"].detach()),
        "mae_argmax": argmax_mae["per_axis"],
        "mae_norm_argmax": argmax_mae["normalized"],
        "mae_mean": mean_mae["per_axis"],
        "mae_norm_mean": mean_mae["normalized"],
        "gripper_balanced_accuracy": scores["balanced_accuracy"],
        "gripper_f1": scores["f1"],
        "selection": "mae_norm_argmax",
    }
    numbers = [payload["ce"], payload["bce"], payload["mae_norm_argmax"], *payload["mae_argmax"]]
    if not all(value == value for value in numbers):
        raise RuntimeError("evaluation produced a NaN")
    return payload
