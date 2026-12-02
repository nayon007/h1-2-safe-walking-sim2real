"""Fit a collision capsule to the vertices of a robot link's visual mesh.

The URDF collision shapes of many humanoids are placeholders (on our robot, the 5 kg thigh is a 2 cm cylinder 1 cm
long). Self-collision checks built on them miss almost every real contact between arms, body and legs. A capsule
(segment p0-p1 plus radius r) per link, fitted to the visual mesh, is cheap to evaluate in a batched simulator and
close to the real shape.

    axis   = first principal component of the vertices
    radius = q-quantile of the vertices' distance from that axis (q = 0.95, so thin protrusions do not inflate it)
    ends   = 0.5 % / 99.5 % projections on the axis, pulled in by the radius

Excerpt for illustration; the mesh loading and the per-robot link list are not included.
"""

import numpy as np


def fit_capsule(vertices: np.ndarray, q: float = 0.95):
    """vertices: (N, 3) mesh vertices in the link frame -> (p0, p1, r)."""
    c = vertices.mean(0)
    _, _, vt = np.linalg.svd(vertices - c, full_matrices=False)
    axis = vt[0]
    t = (vertices - c) @ axis
    radial = np.linalg.norm((vertices - c) - np.outer(t, axis), axis=1)
    r = float(np.quantile(radial, q))
    lo, hi = np.quantile(t, 0.005), np.quantile(t, 0.995)
    t0, t1 = lo + r, hi - r
    if t0 > t1:  # short, round link: a sphere
        t0 = t1 = 0.5 * (lo + hi)
    return c + t0 * axis, c + t1 * axis, r


def split_and_fit(vertices: np.ndarray, k: int = 2, q: float = 0.95):
    """Long, uneven links (the torso: chest and waist) get k capsules along their main axis."""
    c = vertices.mean(0)
    axis = np.linalg.svd(vertices - c, full_matrices=False)[2][0]
    t = (vertices - c) @ axis
    edges = np.linspace(t.min(), t.max(), k + 1)
    return [fit_capsule(vertices[(t >= edges[i]) & (t <= edges[i + 1])], q) for i in range(k)]
