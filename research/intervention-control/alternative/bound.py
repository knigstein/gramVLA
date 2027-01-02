"""Independent finite-horizon lower bounds by subdividing joint-angle boxes.

Does not use the active-set characterization or its IK solution. The supplied
incumbent is only a feasible upper bound and a suggested supporting normal.
FP64 error margins are numerical diagnostics, not interval arithmetic proofs.
"""
import numpy as np

from arm import LENGTHS, Q_MAX, W_MAX


def exact_fk(q):
    # Complex rotation products, independent of the batched Jacobian solver.
    a, b, c = np.exp(1j*q.T)
    l1, l2, l3 = LENGTHS
    return a*(l1+b*(l2+c*l3))


def validate_bounds(q, target, duration, candidate, tolerance=2e-5, max_depth=96):
    """Prove r >= incumbent - tolerance up to numerical roundoff."""
    lo = np.maximum(-Q_MAX, q-duration*W_MAX)
    hi = np.minimum(Q_MAX, q+duration*W_MAX)
    assert np.all((lo-1e-12 <= candidate) & (candidate <= hi+1e-12))
    y = target[:, 0] + 1j*target[:, 1]
    residual = y-exact_fk(candidate)
    incumbent = np.abs(residual)
    required = incumbent - tolerance
    label = np.flatnonzero(required > 0.)
    count = len(label)
    direction = np.divide(residual, incumbent, out=np.zeros_like(residual), where=incumbent>0.)
    center, radius = ((lo+hi)*.5)[label], ((hi-lo)*.5)[label]
    reach = np.cumsum(LENGTHS[::-1])[::-1]
    nodes = 0
    for depth in range(max_depth):
        if len(label) == 0:
            return dict(total=len(q), positive=count, boxes=nodes, depth=depth)
        nodes += len(label)
        angles = center.cumsum(axis=1)
        shifts = radius.cumsum(axis=1)
        vectors = LENGTHS*np.exp(1j*angles)
        gap = y[label]-vectors.sum(axis=1)
        # Lipschitz bound on the second derivative of the endpoint along any
        # segment from the center to another point inside the current box.
        taylor = .5*((shifts**2)@LENGTHS)
        step = 1j*np.cumsum(vectors[:, ::-1], axis=1)[:, ::-1]
        b = np.zeros(len(label))
        for axis in (direction[label], gap/np.maximum(np.abs(gap), 1e-15)):
            dot = (np.conj(axis)*gap).real
            g = (np.conj(axis)[:, None]*step).real
            support = (np.abs(g)*radius).sum(axis=1)
            b = np.maximum(b, dot-support-taylor)
        keep = b < required[label] + 1e-13
        # Split the joint interval with the largest unconstrained tip excursion.
        r, m = radius[keep], center[keep]
        axes = (r*reach).argmax(axis=1)
        shift = np.zeros_like(r)
        rr = np.arange(len(r))
        shift[rr, axes] = .5*r[rr, axes]
        r -= shift
        radius = np.concatenate((r, r))
        center = np.concatenate((m-shift, m+shift))
        label = np.tile(label[keep], 2)
        if len(label) > 1200000:
            raise ArithmeticError("Too many open boxes, unexpected candidate error")
    raise ArithmeticError("Bound not established")
