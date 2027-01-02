import numpy as np
import pytest
from arm import position, Q_MAX, W_MAX
from endpoint import groups, solve_endpoint


def poses(seed, n):
    rng = np.random.default_rng(seed)
    q = rng.uniform(-Q_MAX, Q_MAX, size=(n, 3))
    return q, rng


def test_aggregation():
    q, rng = poses(901, 500)
    end = position(q)
    for free in ([0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]):
        locked = q.copy()
        locked[:, free] = 0.
        origin, a = groups(locked, free)
        rhs = origin + (a*np.exp(1j*np.cumsum(q[:, free], axis=1))).sum(1)
        np.testing.assert_allclose(rhs, end[:, 0]+1j*end[:, 1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("horizon", [.075, .15, .30])
def test_known_inside(horizon):
    q, rng = poses(902, 2048)
    lower = np.maximum(-Q_MAX, q-horizon*W_MAX)
    upper = np.minimum(Q_MAX, q+horizon*W_MAX)
    targets = position(rng.uniform(lower, upper))
    residual, _, _ = solve_endpoint(q, targets, horizon)
    assert residual.max() < 1e-10


def test_known_outside_radial():
    q = np.zeros((10, 3))
    q[:, 0] = np.linspace(-1., 1., len(q))
    targets = 1.125*position(q)
    residual, _, _ = solve_endpoint(q, targets, .15)
    np.testing.assert_allclose(residual, .125, rtol=0, atol=1e-12)


def test_singular_slice_interior():
    q = np.array([[.1, 0., 0.], [-.25, 0., 0.]])
    target_position = position(q)
    start = q + np.array([-.04, .08, -.04])
    residual, _, _ = solve_endpoint(start, target_position, .15)
    assert residual.max() < 1e-9


def test_grid_independent():
    q, rng = poses(903, 64)
    targets = position(q) + rng.uniform(-.09, .09, (len(q), 2))
    residual, _, _ = solve_endpoint(q, targets, .15)
    axes = [np.linspace(-w*.15, w*.15, 17) for w in W_MAX]
    grid = np.array(np.meshgrid(*axes)).reshape(3, -1).T
    for origin, p, r in zip(q, targets, residual):
        points = position(np.clip(origin + grid, -Q_MAX, Q_MAX))
        assert r <= np.linalg.norm(points-p, axis=1).min()+1e-12
