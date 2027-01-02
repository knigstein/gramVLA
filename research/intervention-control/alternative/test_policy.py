"""A3 feature symmetry, blind selection, recorded decisions and paired aggregation."""
import csv
from statistics import median

import numpy as np
import pytest
import torch
from torch import nn

import policy
from diagnostics import unpack
from readiness import draw


def read_csv(name):
    with (policy.HERE/"a3"/name).open() as data:
        return list(csv.DictReader(data))


def test_axis_has_no_sign():
    q, axis = draw(77801)
    torch.testing.assert_close(policy.features(q, axis), policy.features(q, -axis), rtol=0, atol=1e-7)


def test_decision_without_probes(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Test decision used simulator access")

    for name in ("branches", "outcomes", "selectors", "training_labels"):
        monkeypatch.setattr(policy, name, forbidden)
    q, axis = draw(77802)
    models = {1: {name: nn.Linear(15, 2) for name in policy.PAIRS}}
    for key, action in policy.decide(models, q, axis).items():
        assert key[0] == 1 and key[1] in policy.PAIRS
        assert action.shape == (len(q),) and np.isin(action, [0, 1]).all()
        np.testing.assert_array_equal(unpack(policy.pack(action)), action)


def test_paired_training():
    rows = read_csv("training.csv")
    assert len(rows) == 2*len(policy.TRAIN)
    for p in policy.TRAIN:
        a, b = (r for r in rows if int(r["pair"]) == p)
        for name in ("init", "n", "scene_hash", "initial_hash", "batches_hash"):
            assert a[name] == b[name]
        for name in ("weights_hash", "labels_hash"):
            assert a[name] != b[name]


def test_evaluation_from_model_table():
    rows = read_csv("models.csv")
    raw = {(int(r["seed"]), int(r["pair"]), r["method"], r["condition"]): r for r in rows}
    assert len(raw) == len(rows) == 2*len(policy.TEST)*(2*len(policy.TRAIN)+4)
    for row in read_csv("decisions.csv"):
        seed, condition = int(row["seed"]), row["condition"]
        samples = ([(seed, p) for p in policy.TRAIN] if row["group"] == "test" else
                   [(s, seed) for s in policy.TEST])
        for key in policy.RATIOS:
            expected = median(float(raw[s, p, "NetP", condition][key]) /
                              float(raw[s, p, "NetG", condition][key]) for s, p in samples)
            assert float(row[key]) == expected
        passed = (float(row["P"]) <= .95 and float(row["E"]) >= 1.05 and
                  float(row["R"]) >= 1.05 and float(row["pred_mm"]) < 1.)
        assert int(row["passed"]) == int(passed)
