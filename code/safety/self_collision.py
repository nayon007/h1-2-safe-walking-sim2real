"""Capsule self-collision distance and the training penalty built on it.

The same distance is computed in two places: batched in PyTorch from the link poses during RL training (the
penalty below), and in NumPy inside the MuJoCo validation gate. On the default pose the two agree to 0.01 mm.

    d_ij = min_{s,t in [0,1]} || p_i(s) - p_j(t) || - r_i - r_j          (negative = interpenetration)
    r_sc = - w * sum_{(i,j) in P} max(0, m - d_ij)                        (m = 3 cm clearance band)

P: each arm from the upper arm down against pelvis, torso and both legs; left leg against right leg. Neighbouring
links, which touch by construction, are skipped.

Excerpt for illustration; the simulator glue (link poses, reward manager) is not included.
"""

import torch


def seg_seg_dist(p1, q1, p2, q2):
    """Closest distance between segments p1-q1 and p2-q2, batched over leading dims (..., 3)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    b, c = (d1 * d2).sum(-1), (d1 * r).sum(-1)
    den = a * e - b * b
    s = torch.where(den > 1e-9, ((b * f - c * e) / den.clamp(min=1e-9)).clamp(0, 1), torch.zeros_like(den))
    t = torch.where(e > 1e-9, (b * s + f) / e.clamp(min=1e-9), torch.zeros_like(e)).clamp(0, 1)
    s = torch.where(a > 1e-9, ((b * t - c) / a.clamp(min=1e-9)).clamp(0, 1), torch.zeros_like(a))
    return torch.linalg.norm((p1 + d1 * s.unsqueeze(-1)) - (p2 + d2 * t.unsqueeze(-1)), dim=-1)


def capsule_distances(pa0, pa1, ra, pb0, pb1, rb):
    """World-frame capsule segments (N, P, 3) and radii (P,) for P link pairs -> surface distances (N, P)."""
    return seg_seg_dist(pa0, pa1, pb0, pb1) - ra - rb


def self_collision_penalty(distances: torch.Tensor, margin: float = 0.03) -> torch.Tensor:
    """(N, P) distances -> (N,) hinge penalty, zero while every pair keeps `margin` of clearance."""
    return torch.relu(margin - distances).sum(dim=1)


def soft_limit_penalty(value: torch.Tensor, limit: torch.Tensor, ratio: float = 0.8) -> torch.Tensor:
    """Joint speed or torque kept under `ratio` of the motor limit: sum_k max(0, |x_k| / limit_k - ratio)."""
    return torch.relu(value.abs() / limit - ratio).sum(dim=1)
