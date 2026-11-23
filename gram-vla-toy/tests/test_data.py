"""Scene splits and soft bin targets."""

import torch

from gram_vla.data import bin_centers, generate_bundles, soft_targets


def test_soft_target_sums_to_one_and_matches_the_action():
    centers = bin_centers().double()
    values = torch.tensor(
        [-1.0, 1.0, 0.0, 0.33, -0.47, -1.0 + 0.0625, 0.9, -0.9],
        dtype=torch.float64,
    )
    soft = soft_targets(values, centers)
    assert torch.allclose(soft.sum(dim=-1), torch.ones_like(values), atol=1e-10)
    expectation = (soft * centers).sum(dim=-1)
    assert torch.allclose(expectation, values, atol=1e-10)


def test_paired_scenes_stay_in_one_split_and_keep_the_action():
    counts = {"train": 20, "val": 10, "calibration": 8, "test": 12}
    first = generate_bundles(
        n_train=counts["train"],
        n_val=counts["val"],
        n_cal=counts["calibration"],
        n_test=counts["test"],
        data_seed=7,
        kappa=0.45,
        min_action_sep=0.2,
    )
    second = generate_bundles(
        n_train=counts["train"],
        n_val=counts["val"],
        n_cal=counts["calibration"],
        n_test=counts["test"],
        data_seed=7,
    )
    centers = bin_centers()
    seen: dict[int, str] = {}
    for name, bundle in first.items():
        assert torch.equal(bundle.xy, second[name].xy)
        assert torch.equal(bundle.action, second[name].action)
        assert len(bundle) == 2 * counts[name]
        assert int(bundle.scene_id.unique().numel()) == counts[name]
        soft = bundle.soft
        assert torch.allclose(soft.sum(dim=-1), torch.ones(len(bundle), 2), atol=1e-5)
        expectation = (soft.double() * centers.double()).sum(dim=-1)
        assert torch.allclose(expectation, bundle.action.double(), atol=1e-5)
        action_gap = torch.linalg.norm(bundle.action[0::2] - bundle.action[1::2], dim=-1)
        assert float(action_gap.min()) >= 0.2 - 1e-5
        assert torch.allclose(
            bundle.action[0::2],
            0.45 * (bundle.xy[0::2, 1] - bundle.xy[0::2, 0]),
            atol=1e-6,
        )
        assert torch.allclose(
            bundle.action[1::2],
            0.45 * (bundle.xy[1::2, 2] - bundle.xy[1::2, 0]),
            atol=1e-6,
        )
        assert float(bundle.action.abs().max()) <= 0.9 + 1e-6
        for row in range(0, len(bundle), 2):
            assert int(bundle.instr[row]) == 0
            assert int(bundle.instr[row + 1]) == 1
            assert int(bundle.scene_id[row]) == int(bundle.scene_id[row + 1])
            assert torch.equal(bundle.xy[row, :3], bundle.xy[row + 1, :3])
            scene = int(bundle.scene_id[row])
            assert scene not in seen
            seen[scene] = name
    assert len(seen) == sum(counts.values())
    assert set(seen.values()) == set(counts)
