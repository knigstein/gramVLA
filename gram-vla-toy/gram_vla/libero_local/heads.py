"""Motor heads on one frozen feature. C fixes the bin basis; S and R do not."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gram_vla.data import bin_centers
from gram_vla.model import fourier_codes


class MotorHead(nn.Module):
    """Six continuous axes and one shared binary gripper head.

    A maps features to logits with a dense matrix. C, S and R first map
    features to ``rank`` coordinates with the same linear projection, then
    read logits from a bin basis. Only C keeps that basis fixed. S and R
    have the same trainable shapes; R starts from random unit codes.
    """

    def __init__(
        self,
        kind: str,
        feature_dim: int,
        rank: int,
        n_bins: int,
        seed: int,
    ) -> None:
        super().__init__()
        if kind not in {"A", "C", "S", "R"}:
            raise ValueError(f"unknown head {kind}")
        if rank != 6:
            raise ValueError("the locked local experiment uses rank 6")
        self.kind = kind
        self.rank = rank
        self.n_bins = n_bins
        self.n_axes = 6
        centers = bin_centers(n_bins, -1.0, 1.0)
        smooth = fourier_codes(centers, n_harmonics=rank // 2)
        self.register_buffer("centers", centers)
        if kind == "A":
            self.dense = nn.ModuleList(
                nn.Linear(feature_dim, n_bins, bias=True) for _ in range(self.n_axes)
            )
            self.proj = None
            self.codes = None
        else:
            self.dense = None
            self.proj = nn.ModuleList(
                nn.Linear(feature_dim, rank, bias=False) for _ in range(self.n_axes)
            )
            if kind == "C":
                self.register_buffer("codes", smooth.unsqueeze(0).expand(self.n_axes, -1, -1).clone())
            else:
                codes = _codes(smooth, kind, seed, self.n_axes)
                self.codes = nn.Parameter(codes)
        self.gripper = nn.Linear(feature_dim, 2)

    def continuous_logits(self, features: Tensor) -> Tensor:
        if self.kind == "A":
            return torch.stack([layer(features) for layer in self.dense], dim=1)
        projected = torch.stack([layer(features) for layer in self.proj], dim=1)
        return torch.einsum("bar,acr->bac", projected, self.codes)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        return self.continuous_logits(features), self.gripper(features)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


def _codes(smooth: Tensor, kind: str, seed: int, n_axes: int) -> Tensor:
    if kind == "S":
        return smooth.unsqueeze(0).expand(n_axes, -1, -1).clone()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 10007)
    drawn = torch.randn(n_axes, smooth.shape[0], smooth.shape[1], generator=generator)
    return drawn / drawn.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def init_paired(head: MotorHead, features: Tensor, seed: int, target_std: float | None) -> float:
    """Initialize from the train batch and return the continuous-logit std.

    C, S and R draw the same projection for a seed. The projection is then
    rescaled so each axis has unit standard deviation on ``features``. A is
    rescaled so its logit std matches ``target_std`` from C. ``features`` must
    be train rows.
    """
    features = features.detach()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 50021)
    if head.kind == "A":
        if target_std is None:
            raise ValueError("A needs the train logit scale from C")
        for layer in head.dense:
            weight = torch.randn(layer.out_features, layer.in_features, generator=generator)
            layer.weight.data.copy_(weight)
            layer.bias.data.zero_()
            current = (features @ layer.weight.data.T).std().clamp_min(1e-6)
            layer.weight.data.mul_(float(target_std) / current)
        with torch.no_grad():
            return float(head.continuous_logits(features).std())
    for layer in head.proj:
        weight = torch.randn(layer.out_features, layer.in_features, generator=generator)
        layer.weight.data.copy_(weight)
        current = (features @ layer.weight.data.T).std().clamp_min(1e-6)
        layer.weight.data.mul_(1.0 / current)
    with torch.no_grad():
        return float(head.continuous_logits(features).std())
