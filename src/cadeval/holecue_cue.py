"""Candidate no-reference cue: does image-edge support follow the CAD outline at its CORNERS? (D50, module only - not in the classifier.)

A round hole inside a hexagonal outline can only produce edges where the circle touches the flat sides (mid-edge), never at the
corners; a present hex head has edges at the corners too. Uses only the CAD contour and M3's per-point support at its selected
candidate. No threshold and no label here.
"""
from __future__ import annotations

import numpy as np

K_TURN = 3             # points either side for the turning angle
CORNER_DEG = 20.0      # a corner point turns at least this much over +-K_TURN points
STRAIGHT_DEG = 5.0     # a straight point turns at most this much
MIN_CORNERS = 3


def _groups(mask: np.ndarray):
    """Circular connected groups of True in a 1-D bool array -> list of index arrays."""
    n = len(mask)
    if mask.all() or not mask.any():
        return [np.arange(n)] if mask.all() else []
    start = int(np.argmin(mask))               # a False position: rotate so the run boundaries do not wrap
    idx = (np.arange(n) + start) % n
    m = mask[idx]
    out, cur = [], []
    for j in range(n):
        if m[j]:
            cur.append(idx[j])
        elif cur:
            out.append(np.array(cur)); cur = []
    if cur:
        out.append(np.array(cur))
    return out


def corner_cues(pts: np.ndarray, cid: np.ndarray, hit: np.ndarray) -> dict:
    """pts (N,2) contour points in arc-length order per contour id, hit (N,) bool support at the selected candidate."""
    corner_idx, mid_idx, n_corners = [], [], 0
    for c in np.unique(cid):
        ii = np.nonzero(cid == c)[0]
        p = pts[ii].astype(float)
        n = len(p)
        if n < 4 * K_TURN + 4:
            continue
        a = p - np.roll(p, K_TURN, 0)
        b = np.roll(p, -K_TURN, 0) - p
        cosang = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
        turn = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        corner = turn >= CORNER_DEG
        gs = _groups(corner)
        if not gs:
            continue
        n_corners += len(gs)
        centres = np.array([int(g[len(g) // 2]) for g in gs])
        d = np.min(np.abs(np.arange(n)[:, None] - centres[None, :]), axis=1)
        d = np.minimum(d, n - d)
        spacing = n / max(len(gs), 1)
        straight = turn <= STRAIGHT_DEG
        mid = straight & (d >= 0.25 * spacing)
        corner_idx.append(ii[corner]); mid_idx.append(ii[mid])
    nan = float("nan")
    if n_corners < MIN_CORNERS or not corner_idx or sum(len(m) for m in mid_idx) == 0:
        return {"n_corners": n_corners, "corner_support": nan, "mid_support": nan, "edge_minus_corner": nan}
    ci, mi = np.concatenate(corner_idx), np.concatenate(mid_idx)
    cs, ms = float(hit[ci].mean()), float(hit[mi].mean())
    return {"n_corners": n_corners, "corner_support": cs, "mid_support": ms, "edge_minus_corner": ms - cs}
