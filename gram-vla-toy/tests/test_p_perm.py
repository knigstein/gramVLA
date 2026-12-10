"""P_perm is frozen C with one fixed shuffle of the Psi_6 rows."""

import torch

from gram_vla.model import TinyVLA, adjacent_row_cosine, build_model


def _build(head: str, seed: int) -> TinyVLA:
    torch.manual_seed(seed)
    return TinyVLA(
        width=64,
        n_layers=4,
        n_heads=4,
        head=head,
        rank=6,
        n_bins=33,
        seed=seed,
    )


def _singular_values(weight: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(weight.detach().double())


def _row_norms(weight: torch.Tensor) -> torch.Tensor:
    return torch.sort(weight.detach().double().norm(dim=-1)).values


def _rank(weight: torch.Tensor) -> int:
    return int(torch.linalg.matrix_rank(weight.detach().double(), tol=1e-6))


def test_p_perm_matches_c_spectrum_rank_and_freeze_but_not_adjacency():
    cosines = []
    for seed in range(1, 11):
        smooth = _build("C", seed)
        permuted = _build("P_perm", seed)
        assert torch.equal(smooth.P_x, permuted.P_x)
        assert torch.equal(smooth.P_y, permuted.P_y)
        assert torch.equal(smooth.psi, permuted.psi)
        names_c = [(name, param.requires_grad) for name, param in smooth.named_parameters()]
        names_p = [(name, param.requires_grad) for name, param in permuted.named_parameters()]
        assert names_c == names_p
        for (name, left), (_, right) in zip(
            smooth.named_parameters(), permuted.named_parameters(), strict=True
        ):
            assert torch.equal(left, right), name
            assert left.requires_grad == right.requires_grad
        assert not any(name == "codes" or name.startswith("W") for name, _ in names_p)
        order = permuted.row_perm
        assert order.dtype == torch.long
        assert torch.equal(torch.sort(order).values, torch.arange(33))
        assert not torch.equal(order, torch.arange(33))
        again = _build("P_perm", seed)
        assert torch.equal(order, again.row_perm)

        weights_c = smooth.logit_maps()
        weights_p = permuted.logit_maps()
        seed_cos = []
        for left, right in zip(weights_c, weights_p, strict=True):
            assert torch.allclose(_singular_values(left), _singular_values(right), atol=1e-6)
            assert torch.allclose(_row_norms(left), _row_norms(right), atol=1e-6)
            assert _rank(left) == _rank(right) == 6
            assert left.requires_grad is False
            assert right.requires_grad is False
            cos_c = adjacent_row_cosine(left)
            cos_p = adjacent_row_cosine(right)
            seed_cos.append((cos_c, cos_p))
            # Psi_6 rows are positively correlated, so a random adjacency sits
            # near the off-diagonal mean (~0.27), not at a literal zero.
            # Smooth C stays near 1. That gap is the control.
            assert cos_c > 0.95
            assert cos_p < 0.45
            assert cos_p < cos_c - 0.5
        cosines.append(seed_cos)
        hidden = torch.randn(4, smooth.width)
        logits_c = smooth.logits_from_hidden(hidden)
        logits_p = permuted.logits_from_hidden(hidden)
        assert torch.allclose(logits_p, logits_c[:, :, order], atol=1e-5)

    # The shuffle depends on the seed, and both axes lose adjacency together.
    first = _build("P_perm", 1).row_perm
    second = _build("P_perm", 2).row_perm
    assert not torch.equal(first, second)
    assert max(item[1] for seed in cosines for item in seed) < 0.45


def test_build_model_keeps_p_perm_on_the_c_trunk():
    cfg = {
        "width": 64,
        "n_layers": 4,
        "n_heads": 4,
        "rank": 6,
        "n_bins": 33,
        "intervene_after": 2,
        "bin_low": -1.0,
        "bin_high": 1.0,
    }
    smooth = build_model({**cfg, "head": "C"}, seed=3)
    permuted = build_model({**cfg, "head": "P_perm"}, seed=3)
    for (name, left), (_, right) in zip(
        smooth.named_parameters(), permuted.named_parameters(), strict=True
    ):
        assert torch.equal(left, right), name
    assert permuted.head_type == "P_perm"
    assert all(param.dtype == torch.float32 for param in permuted.parameters())
