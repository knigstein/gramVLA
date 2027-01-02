"""Deterministic cross-checks independent of the performance sample."""
from itertools import product
import numpy as np
import pytest

from arm import (Arm, DT, LENGTHS, Q_MAX, W_MAX, analytic_index, jacobian,
                 perp, position, sample, SPEED)


def states(n):
    rng = np.random.default_rng(812)
    q = rng.uniform(-1, 1, (n, 3))*Q_MAX
    q[::3, 1] = Q_MAX[1] - .0001
    q[1::3, 2] = -Q_MAX[2]
    return q, rng


def test_jacobian():
    q, _ = states(500)
    j = jacobian(q)
    for k in range(3):
        dq = 1e-5*np.eye(3)[k]
        fd = (position(q+dq)-position(q-dq))/(2e-5)
        np.testing.assert_allclose(fd, j[:, k], rtol=0, atol=1e-9)


def test_projection_variational_inequality():
    q, rng = states(500)
    m = Arm(q)
    vertices = m.lo[:, None] + np.array(list(product([0, 1], repeat=3)))*m.extent[:, None]
    polygon = np.einsum("nbj,njd->nbd", vertices, m.jac)
    np.testing.assert_allclose(m.project(polygon), polygon, atol=1e-12)
    commands = rng.normal(size=(len(q), 10, 2))*.55
    projected = m.project(commands)
    # Projection iff <v - p, z - p> <= 0 at every vertex z of the polygon, p feasible.
    residuals = np.einsum("nkd,nkld->nkl", commands-projected,
                          polygon[:, None] - projected[:, :, None])
    assert np.max(residuals) < 1e-12
    for k in range(10):
        options, expected = m.choices(commands[:, k])
        np.testing.assert_allclose(projected[:, k], expected, atol=1e-12)
        for j in range(3):
            np.testing.assert_allclose(m.map(options[:, j]), expected, rtol=0, atol=1e-10)
        assert np.max(np.abs(q[:, None]+DT*options)-Q_MAX) < 1e-10
        assert np.max(np.abs(options)-W_MAX) < 1e-10


def independent_inverse(jac, lo, hi, request):
    """Exhaust all patterns of free, fixed-lower and fixed-upper joints."""
    feasible = []
    for mode in product((-1, 0, 1), repeat=3):
        free = np.array(mode) == 0
        w = np.where(np.array(mode) == 1, hi, lo)
        w[free] = 0
        if free.any():
            w[free] = np.linalg.lstsq(jac[free].T, request-w@jac, rcond=None)[0]
        if np.all(w >= lo-1e-10) and np.all(w <= hi+1e-10):
            feasible.append((np.linalg.norm(w@jac-request), np.linalg.norm(w), w))
    best = min(r for r, _, _ in feasible)
    return min([f for f in feasible if f[0] <= best+1e-12], key=lambda f: f[1])[2]


def test_projection_and_minimum_norm_against_full_enumeration():
    q, rng = states(100)
    m = Arm(q)
    v = rng.uniform(-.8, .8, (len(q), 2))
    options, _ = m.choices(v)
    for i in range(len(q)):
        ref = independent_inverse(m.jac[i], m.lo[i], m.hi[i], v[i])
        np.testing.assert_allclose(options[i, 0], ref, rtol=0, atol=1e-8)


def test_posture_cannot_affect_first_order_command():
    q, along = sample(811, 512)
    m = Arm(q)
    options, expected = m.choices(SPEED*along)
    possible = np.einsum("nsj,njd->nsd", options, m.jac)
    np.testing.assert_allclose(possible, np.repeat(expected[:, None], 3, axis=1), atol=1e-10)
    np.testing.assert_allclose(m.map(m.kernel), 0., atol=1e-12)
    assert (np.linalg.norm(options-options[:, :1], axis=2) <= .55+1e-10).all()
    assert np.max(np.abs(np.sum(perp(along)*along, axis=1))) < 1e-14


def test_nonlinearity_bound():
    q, rng = states(1000)
    m = Arm(q)
    w = rng.uniform(m.lo, m.hi)
    err = position(q+DT*w) - position(q) - DT*m.map(w)
    bound = .5*DT**2 * (np.cumsum(w, axis=1)**2@LENGTHS)
    assert np.min(bound-np.linalg.norm(err, axis=1)) > -1e-13


def test_no_hidden_behavior_at_singular_pose():
    with pytest.raises(ArithmeticError):
        Arm(np.zeros((1, 3)))


def test_objective_choices_are_batch_invariant():
    q, along = sample(813, 20)
    options, _ = Arm(q).choices(SPEED*along)
    for name in ("Yoshikawa", "Axis", "Radius", "Absolute", "Delta"):
        batch = analytic_index(options, q, along, name)
        solo = np.array([analytic_index(k[None], x[None], d[None], name)[0]
                         for k, x, d in zip(options, q, along)])
        np.testing.assert_array_equal(batch, solo)
