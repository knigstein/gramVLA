"""Vectorized planar kinematics and exact velocity projection for a 3R arm.

Joint axes are indexed before Cartesian axes: jac has shape (n, 3, 2).
A row of joint velocities w produces the velocity w @ jac in a scene.
The solver assumes a rank-two Jacobian and stops at degeneracies.
"""
from itertools import product

import numpy as np

DT = 0.025
LENGTHS = np.array([0.42, 0.32, 0.26])
Q_MAX = np.array([2.9, 2.6, 2.6])
W_MAX = np.array([0.85, 1.10, 1.35])
RESIDUAL = 0.55
PREP_STEPS = 32
TEST_STEPS = 6
SPEED = 0.16
PROBES = np.array([0.30, -0.30, 0.50, -0.50, 0.70, -0.70])
EDITS = np.array([0.25, -0.25, 0.45, -0.45, 0.65, -0.65])
EDGES = [(axis, corner) for axis in range(3)
         for corner in product((0., 1.), repeat=3) if corner[axis] == 0]
FREE_JOINT = np.array([i for i, _ in EDGES])
CORNER = np.array([x for _, x in EDGES])
TOL = 2e-8


def perp(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def links(q):
    theta = np.cumsum(q, axis=1)
    return np.stack((LENGTHS * np.cos(theta), LENGTHS * np.sin(theta)), axis=2)


def position(q):
    return links(q).sum(axis=1)


def jacobian(q):
    return perp(np.cumsum(links(q)[:, ::-1], axis=1)[:, ::-1])


def sample(seed, count):
    """Pose and heading draw. The pool size is fixed, independent of rejections."""
    rng = np.random.Generator(np.random.PCG64(seed))
    batches = []
    n = 0
    while n < count:
        raw = rng.uniform(-1, 1, (1024, 4))
        q = raw[:, :3] * np.array([2.6, 2.4, 2.4])
        theta = raw[:, 3] * np.pi
        along = np.stack((np.cos(theta), np.sin(theta)), axis=1)
        x = position(q)
        radii = np.stack([np.linalg.norm(y, axis=1)
                          for y in (x, x + along * (SPEED * DT * PREP_STEPS))], axis=1)
        keep = ((radii >= 0.15) & (radii <= 0.90)).all(axis=1)
        batches.append(np.column_stack((q[keep], along[keep])))
        n += int(keep.sum())
    draws = np.concatenate(batches)[:count]
    return draws[:, :3].copy(), draws[:, 3:].copy()


class Arm:
    """Local velocity zonotope, constraints and inverse kinematics."""

    def __init__(self, q):
        self.q = q
        self.jac = jacobian(q)
        self.lo = np.maximum(-W_MAX, (-Q_MAX-q)/DT)
        self.hi = np.minimum(W_MAX, (Q_MAX-q)/DT)
        self.extent = self.hi-self.lo
        cross = np.cross(self.jac[:, :, 0], self.jac[:, :, 1])
        self.area = np.linalg.norm(cross, axis=1)
        if np.any(self.area < 1e-8):
            raise ArithmeticError("Jacobian is singular or near singular")
        self.kernel = cross / self.area[:, None]
        if np.min(self.extent) < 0 or not np.isfinite(q).all():
            raise ArithmeticError("Invalid pose")

    def facets(self):
        """The image of a box in 2D has edges parallel to its generators."""
        normals = perp(self.jac)
        # A zero column adds no facets. Replace it by a duplicate valid normal.
        length = np.linalg.norm(normals, axis=2)
        normals = np.where((length < 1e-14)[:, :, None], normals[:, -1:], normals)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        center = self.map((self.lo+self.hi)/2)
        incidence = np.einsum("njd,nkd->njk", normals, self.jac)
        radii = np.einsum("njk,nk->nj", np.abs(incidence), self.extent/2)
        return normals, center, radii

    def map(self, w):
        return np.einsum("nj,njd->nd", w, self.jac)

    def slack(self, commands):
        """Minimum signed distance to each opposing pair of supporting lines."""
        normals, center, radii = self.facets()
        dots = np.einsum("njd,nbd->nbj", normals, commands-center[:, None, :])
        return radii[:, None, :] - np.abs(dots), normals

    def project(self, commands):
        """Euclidean projection of (n, count, 2) targets, via all 12 box edges."""
        out = commands.copy()
        slack, _ = self.slack(commands)
        sample_id, requested = np.nonzero(slack.min(axis=2) < -1e-14)
        if len(sample_id):
            # Every boundary edge of the image is covered by projected box edges.
            # Interior segments cannot yield a closer point for an outside target.
            u0 = self.lo[:, None] + CORNER * self.extent[:, None]
            start = np.einsum("nbj,njd->nbd", u0, self.jac)[sample_id]
            edges = (self.jac*self.extent[:, :, None])[:, FREE_JOINT][sample_id]
            target = commands[sample_id, requested]
            numer = np.einsum("ned,ned->ne", target[:, None]-start, edges)
            denom = np.einsum("ned,ned->ne", edges, edges)
            t = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
            foot = start + np.clip(t, 0., 1.)[:, :, None] * edges
            error = ((target[:, None]-foot)**2).sum(axis=2)
            out[sample_id, requested] = foot[np.arange(len(foot)), error.argmin(axis=1)]
        return out

    def choices(self, velocity):
        """Three feasible joint speeds for the unique closest Cartesian velocity.

        Start with the minimum-norm solution of the unbounded equality, then
        intersect its one-dimensional affine fiber with all six joint limits.
        """
        projected = self.project(velocity[:, None])[:, 0]
        # Solve the two-dimensional least squares problem for a full-rank arm.
        w = np.einsum("nd,ndj->nj", projected, np.linalg.pinv(self.jac))
        n = self.kernel
        active = np.abs(n) > 1e-14
        t1 = np.divide(self.lo-w, n, out=np.full_like(n, -np.inf), where=active)
        t2 = np.divide(self.hi-w, n, out=np.full_like(n, +np.inf), where=active)
        lower = np.minimum(t1, t2).max(axis=1)
        upper = np.maximum(t1, t2).min(axis=1)
        if np.max(lower-upper) > TOL:
            raise ArithmeticError("Empty feasible fiber")
        center = np.clip(0., lower, upper)
        t = np.clip(center[:, None] + np.array([0., RESIDUAL, -RESIDUAL]),
                    lower[:, None], upper[:, None])
        options = w[:, None] + n[:, None] * t[:, :, None]
        return options, projected


def analytic_index(options, pose, along, objective):
    """For each state choose a residual. No observed future edits are supplied."""
    q_next = (pose[:, None] + DT * options).reshape(-1, 3)
    candidate = Arm(q_next)
    if objective == "Yoshikawa":
        return candidate.area.reshape(-1, 3).argmax(axis=1)
    v = np.repeat(SPEED * along, 3, axis=0)
    axis = np.repeat(perp(along), 3, axis=0)
    if objective in ("Radius", "Axis"):
        slack, normals = candidate.slack(v[:, None])
        clearance = slack[:, 0]
        if objective == "Radius":
            score = clearance.min(axis=1)
        else:
            rates = np.abs(np.einsum("njd,nd->nj", normals, axis))
            distances = np.divide(clearance, rates, out=np.full_like(rates, np.inf),
                                  where=rates > 1e-14)
            score = distances.min(axis=1)
            outside = clearance.min(axis=1) < 0
            if np.any(outside):
                nearest = candidate.project(v[:, None])[:, 0]
                score[outside] = -np.linalg.norm((nearest-v)[outside], axis=1)
        return score.reshape(-1, 3).argmax(axis=1)
    if objective not in ("Delta", "Absolute"):
        raise KeyError(objective)
    edits = axis[:, None] * PROBES[None, :, None]
    commands = np.concatenate((v[:, None], v[:, None] + edits), axis=1)
    actual = candidate.project(commands)
    if objective == "Delta":
        error = actual[:, 1:] - actual[:, :1] - edits
    else:
        error = actual[:, 1:] - commands[:, 1:]
    loss = (error*error).sum(axis=(1, 2)).reshape(-1, 3)
    return loss.argmin(axis=1)
