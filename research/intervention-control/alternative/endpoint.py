"""Finite-horizon endpoint distance for a planar 3R arm under joint speed/angle caps.

Enumerates stationary points on each box face (including the box interior)
and possible zero-error solutions on 2D faces plus an elbow singular slice.
Angles are restricted to (-pi,pi). Degenerate effective link lengths or an
exact target at a free chain's base raise an error, never a positive verdict.
The geometric proof is in endpoint.md.
"""
from itertools import product

import numpy as np

from arm import LENGTHS, Q_MAX, W_MAX, position

EPS = 1e-10


def groups(locked, free):
    """Represent endpoint as base + sum(A_j * exp(1j*cumsum(free_angles)_j))."""
    offset = np.cumsum(locked, axis=1)
    links = LENGTHS * np.exp(1j*offset)
    base = links[:, :free[0]].sum(axis=1)
    parts = [links[:, j:k].sum(axis=1) for j, k in zip(free, [*free[1:], 3])]
    return base, np.column_stack(parts)


def solve_endpoint(start, target, horizon):
    """Return norms, feasible minimizers and diagnostic margins for a batch."""
    if horizon <= 0 or np.max(np.abs(start)-Q_MAX) > EPS:
        raise ValueError("Need a positive horizon and initially feasible poses.")
    lower = np.maximum(-Q_MAX, start-horizon*W_MAX)
    upper = np.minimum(+Q_MAX, start+horizon*W_MAX)
    goal = target[:, 0] + 1j*target[:, 1]
    best = np.full(len(start), np.inf)
    solution = np.zeros_like(start)
    min_base, min_length = np.inf, np.inf

    def register(pose, considered=None):
        admissible = ((lower-EPS <= pose) & (pose <= upper+EPS)).all(axis=1)
        if considered is not None:
            admissible &= considered
        if not admissible.any():
            return
        clipped = np.clip(pose, lower, upper)
        error = np.linalg.norm(position(clipped)-target, axis=1)
        take = admissible & (error < best)
        best[take] = error[take]
        solution[take] = clipped[take]

    def assemble(locked, free, phases):
        # Subtract cumulative free-joint offsets and reduce to principal angles.
        raw = np.diff(phases, axis=1, prepend=np.zeros((len(start), 1)))
        pose = locked.copy()
        pose[:, free] = (raw+np.pi) % (2*np.pi) - np.pi
        return pose

    def solve_two(locked, free, permitted):
        # With two effective links, use both branches of the cosine law.
        origin, a = groups(locked, free)
        lengths = np.abs(a)
        local = goal-origin
        if not permitted.any():
            return
        if min(lengths[permitted].min(), np.abs(local[permitted]).min()) < 1e-12:
            raise ArithmeticError("Degenerate two-link target")
        l1, l2 = lengths.T
        cosine = (np.abs(local)**2-l1*l1-l2*l2)/(2*l1*l2)
        feasible = permitted & (np.abs(cosine) <= 1.+EPS)
        elbow = np.arccos(np.clip(cosine, -1., 1.))
        for sign in (-1., 1.):
            phi1 = np.angle(local)-np.angle(l1+l2*np.exp(1j*sign*elbow))
            xy_phase = np.column_stack((phi1, phi1+sign*elbow))
            register(assemble(locked, free, xy_phase-np.angle(a)), feasible)

    for mode in product((-1, 0, 1), repeat=3):
        free = [i for i, v in enumerate(mode) if v == 0]
        locked = np.where(np.array(mode) == 1, upper, lower)
        if not free:
            register(locked)
            continue
        locked[:, free] = 0.
        origin, a = groups(locked, free)
        local = goal-origin
        min_base = min(min_base, np.abs(local).min())
        min_length = min(min_length, np.abs(a).min())
        if min(min_base, min_length) < 1e-12:
            raise ArithmeticError("Degenerate target or effective link")
        orientation = np.angle(local)[:, None] - np.angle(a)
        for sign in product((0., np.pi), repeat=len(free)):
            register(assemble(locked, free, orientation+sign))
        if len(free) == 2:
            solve_two(locked, free, np.ones(len(start), dtype=bool))

    # Maximize q1 over exact IK solutions. An interior maximum requires
    # det(J_{2,3}) == L2*L3*sin(q3) == 0. Only q3 = 0 is in the angle range.
    solve_two(np.zeros_like(start), [0, 1], (lower[:, 2] <= 0.) & (upper[:, 2] >= 0.))
    assert np.isfinite(best).all()
    assert np.max(np.abs(solution-start)/horizon-W_MAX) < 1e-9
    assert np.max(np.abs(solution)-Q_MAX) < 1e-10
    return best, solution, (min_base, min_length)
