"""Tiny bidirectional transformer and the motor heads.

A is dense. B and C keep a fixed rank-r code, permuted or smooth. R and S are
the learnable rank-r heads: same axial projections, trainable bin codes, with
random or smooth initialization. R and S are one function class. C is the
frozen smooth point inside it.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .data import bin_centers

INSTR = 3


class Block(nn.Module):
    """Pre-norm transformer block. Attention is bidirectional and has no dropout."""

    def __init__(self, width: int, n_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(
            width, n_heads, dropout=0.0, batch_first=True
        )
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
        hidden = hidden + self.mlp(self.norm2(hidden))
        return hidden


class TinyVLA(nn.Module):
    """Four-token trunk. Both action axes are read from the instruction token.

    Heads:
    - A, dense: ``z = W h`` with an independent row per bin.
    - C, smooth: ``z = Ψ_r P^T h``. ``Ψ_r`` is the first ``r`` Fourier columns
      and ``P`` is a fixed orthonormal map.
    - B, permuted: the same factorization with the bin rows reordered.
    - S, learnable, smooth init: ``z = C P^T h`` with ``C`` trained from ``Ψ_r``.
    - R, learnable, random init: the same trainable ``C``, drawn as random
      unit-norm rows.

    There is no LayerNorm between the trunk and the head, so the logit
    derivative factors into the head matrix and the trunk Jacobian.
    """

    def __init__(
        self,
        width: int,
        n_layers: int,
        n_heads: int,
        head: str,
        rank: int,
        n_bins: int,
        seed: int,
        intervene_after: int = 2,
        bin_low: float = -1.0,
        bin_high: float = 1.0,
    ):
        super().__init__()
        if head not in {"A", "B", "C", "R", "S"}:
            raise ValueError(f"unknown head {head!r}")
        if rank < 1 or rank > 6:
            raise ValueError("v1 heads use a rank from 1 to 6 Fourier columns")
        if width % n_heads != 0:
            raise ValueError("width must be divisible by n_heads")
        if width < 2 * rank:
            raise ValueError("width must hold two orthogonal rank-r axial bases")
        if not 1 <= intervene_after <= n_layers:
            raise ValueError("intervene_after must point at a real block")
        self.width = width
        self.head_type = head
        self.rank = rank
        self.intervene_after = intervene_after

        # Trunk modules are created before the dense head so that, under a
        # shared global seed, A, B and C receive the same trunk initialization.
        self.type_embed = nn.Embedding(4, width)
        self.coord = nn.Linear(2, width, bias=False)
        self.instr_embed = nn.Embedding(2, width)
        self.blocks = nn.ModuleList(Block(width, n_heads) for _ in range(n_layers))
        if head == "A":
            self.Wx = nn.Linear(width, n_bins, bias=False)
            self.Wy = nn.Linear(width, n_bins, bias=False)

        centers = bin_centers(n_bins, bin_low, bin_high)
        psi = fourier_codes(centers)
        basis_x, basis_y, perm = axial_bases(width, rank, n_bins, seed)
        self.register_buffer("centers", centers)
        self.register_buffer("psi", psi)
        self.register_buffer("P_x", basis_x)
        self.register_buffer("P_y", basis_y)
        self.register_buffer("perm", perm)
        if head in {"R", "S"}:
            codes = _initial_codes(psi[:, :rank], head, seed)
            self.codes = nn.Parameter(codes)

    def embed(self, xy: Tensor, instr: Tensor) -> Tensor:
        if xy.ndim != 3 or xy.shape[1:] != (4, 2):
            raise ValueError(f"xy must have shape (N, 4, 2), got {tuple(xy.shape)}")
        n = xy.shape[0]
        types = torch.arange(4, device=xy.device)
        tokens = self.type_embed(types).unsqueeze(0).expand(n, -1, -1).clone()
        tokens[:, :INSTR] = tokens[:, :INSTR] + self.coord(xy[:, :INSTR])
        tokens[:, INSTR] = tokens[:, INSTR] + self.instr_embed(instr)
        return tokens

    def forward_to(self, xy: Tensor, instr: Tensor) -> Tensor:
        hidden = self.embed(xy, instr)
        for block in self.blocks[: self.intervene_after]:
            hidden = block(hidden)
        return hidden

    def forward_tail(self, hidden: Tensor) -> Tensor:
        for block in self.blocks[self.intervene_after :]:
            hidden = block(hidden)
        return hidden

    def forward_from(self, hidden: Tensor) -> dict[str, Tensor]:
        hidden = self.forward_tail(hidden)
        return self.readout(hidden[:, INSTR])

    def forward(self, xy: Tensor, instr: Tensor) -> dict[str, Tensor]:
        return self.forward_from(self.forward_to(xy, instr))

    def factor_codes(self) -> Tensor:
        """Bin codes of shape (2, n_bins, rank). Axis 0 is x, axis 1 is y."""
        if self.head_type == "A":
            raise RuntimeError("the dense head has no factor codes")
        if self.head_type in {"R", "S"}:
            return self.codes
        codes = self.psi[:, : self.rank]
        if self.head_type == "B":
            codes = codes[self.perm]
        return torch.stack((codes, codes), dim=0)

    def logit_maps(self) -> tuple[Tensor, Tensor]:
        """Return ``W_x, W_y`` such that logits are ``W h``."""
        if self.head_type == "A":
            return self.Wx.weight, self.Wy.weight
        codes = self.factor_codes()
        return codes[0] @ self.P_x.T, codes[1] @ self.P_y.T

    def logits_from_hidden(self, hidden: Tensor) -> Tensor:
        if self.head_type == "A":
            logits_x = self.Wx(hidden)
            logits_y = self.Wy(hidden)
        else:
            codes = self.factor_codes()
            logits_x = (hidden @ self.P_x) @ codes[0].T
            logits_y = (hidden @ self.P_y) @ codes[1].T
        return torch.stack((logits_x, logits_y), dim=1)

    def readout(self, hidden: Tensor) -> dict[str, Tensor]:
        logits = self.logits_from_hidden(hidden)
        probs = torch.softmax(logits, dim=-1)
        action = (probs * self.centers).sum(dim=-1)
        return {"logits": logits, "probs": probs, "action": action}

    def output_grams(self) -> dict[str, Tensor]:
        weight_x, weight_y = self.logit_maps()
        return {
            "xx": weight_x @ weight_x.T,
            "yy": weight_y @ weight_y.T,
            "xy": weight_x @ weight_y.T,
        }

    def target_output_gram(self) -> Tensor | None:
        """Designed bin Gram: smooth for C/R/S, permuted for B, none for A.

        R and S are scored against the smooth geometry they may leave. Their
        own current codes are a separate drift measurement.
        """
        if self.head_type == "A":
            return None
        if self.head_type == "B":
            codes = self.psi[:, : self.rank][self.perm]
            return codes @ codes.T
        codes = self.psi[:, : self.rank]
        return codes @ codes.T

    def code_drift(self) -> float | None:
        """Relative distance of trainable codes from the smooth initialization."""
        if self.head_type not in {"R", "S"}:
            return None
        target = self.psi[:, : self.rank]
        gaps = []
        for axis in range(2):
            current = self.codes[axis].detach()
            denom = target.norm().clamp_min(1e-12)
            gaps.append(float((current - target).norm() / denom))
        return float(sum(gaps) / len(gaps))


def build_model(cfg: dict, seed: int) -> TinyVLA:
    """Seed the trunk, then build one arm. B and C at one seed share it."""
    torch.manual_seed(int(seed))
    model = TinyVLA(
        width=int(cfg["width"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        head=str(cfg["head"]),
        rank=int(cfg["rank"]),
        n_bins=int(cfg["n_bins"]),
        seed=int(seed),
        intervene_after=int(cfg["intervene_after"]),
        bin_low=float(cfg["bin_low"]),
        bin_high=float(cfg["bin_high"]),
    )
    model.float()
    return model


def _initial_codes(smooth: Tensor, head: str, seed: int) -> Tensor:
    """``(2, n_bins, rank)`` codes. S copies the smooth basis onto both axes."""
    if head == "S":
        return torch.stack((smooth, smooth), dim=0).contiguous()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 10007)
    drawn = torch.randn(2, smooth.shape[0], smooth.shape[1], generator=generator)
    return drawn / drawn.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def fourier_codes(centers: Tensor) -> Tensor:
    """Three sine-cosine pairs on a half-turn, then per-bin normalization.

    ``theta = pi (a + 1) / 2`` maps the bin range onto ``[0, pi]``, so the
    extreme bins sit at opposite ends of the first harmonic instead of being
    identified by a full period. Higher harmonics are down-weighted.
    """
    theta = math.pi * (centers + 1.0) / 2.0
    weights = (1.0, 0.5, 0.25)
    columns = []
    for freq, weight in zip((1, 2, 3), weights, strict=True):
        columns.append(weight * torch.cos(freq * theta))
        columns.append(weight * torch.sin(freq * theta))
    codes = torch.stack(columns, dim=-1)
    codes = codes / codes.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return codes


def axial_bases(
    width: int, rank: int, n_bins: int, seed: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Fixed orthonormal ``P_x``, ``P_y`` and one shared bin permutation.

    The two axial bases occupy orthogonal subspaces, so the inter-axis block
    of the output Gram is zero before training. QR runs once, at construction.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    raw = torch.randn(width, 2 * rank, generator=generator)
    orthogonal, triangular = torch.linalg.qr(raw, mode="reduced")
    signs = torch.sign(torch.diagonal(triangular))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    orthogonal = orthogonal * signs.unsqueeze(0)
    basis_x = orthogonal[:, :rank].contiguous()
    basis_y = orthogonal[:, rank:].contiguous()
    perm = torch.randperm(n_bins, generator=generator)
    return basis_x, basis_y, perm


def locality_stats(codes: Tensor) -> dict[str, float]:
    """How strongly physical bin distance tracks distance in code space."""
    dist = torch.cdist(codes.detach().float().cpu(), codes.detach().float().cpu())
    n_bins = dist.shape[0]
    adjacent = dist.diagonal(offset=1)
    index = torch.arange(n_bins)
    physical = (index[:, None] - index[None, :]).abs()
    far = dist[physical >= max(n_bins // 2, 1)]
    left, right = torch.triu_indices(n_bins, n_bins, offset=1)
    physical_u = (left - right).abs().to(dtype=torch.float32)
    code_u = dist[left, right]
    return {
        "adj_mean": float(adjacent.mean()),
        "far_mean": float(far.mean()),
        "corr": _pearson(physical_u, code_u),
        "adj_far_ratio": float(adjacent.mean() / far.mean().clamp_min(1e-8)),
    }


def _pearson(left: Tensor, right: Tensor) -> float:
    left = left - left.mean()
    right = right - right.mean()
    denom = (left.norm() * right.norm()).clamp_min(1e-12)
    return float((left * right).sum() / denom)
