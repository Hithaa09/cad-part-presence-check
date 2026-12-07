"""M3 – structural evidence: does the part's own CAD outline have matching edges in the photo?

Reference-free (D20). For a part, the mask contour (actual geometry, D21) is laid on the photo's edge
map using a CONSTRAINED local search (D22): shifts within +-r of the global offset, rotation within
+-30 deg, both mildly penalised. Support is the fraction of contour points that have a photo edge
within `tau` px whose orientation agrees with the contour normal. To stop an absent part "finding" an
unrelated nearby edge, the same search is run with the contour laid at unrelated places on the
surrounding surface (null distribution); z-score and empirical p-value are reported.

Variants evaluated independently (D14, D23):
  ori   – edge within tau AND orientation agrees            (main candidate)
  plain – edge within tau (chamfer-style, no orientation)
  arc   – like ori but only counting continuous runs (rejects scattered scribble edges)
  gm    – mean gradient magnitude along the contour (naive baseline)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

VARIANTS = ("ori", "plain", "arc", "gm")


@dataclass
class EdgeData:
    x0: int
    y0: int
    D: np.ndarray          # distance to nearest edge pixel
    phi: np.ndarray        # axial orientation (mod pi) of the nearest edge pixel's gradient
    G: np.ndarray          # gradient magnitude, normalised to 0..1 (by 60 grey levels)
    n_edges: int
    edges: np.ndarray | None = None      # uint8 Canny edge map (diagnostics)
    comp_near: np.ndarray | None = None  # connected-component id of the nearest edge pixel (diagnostics)


@dataclass
class StructureResult:
    variants: dict                    # name -> {"S","null_mean","null_std","z","p"}
    shift: tuple                      # selected (dx, dy) relative to the global offset
    theta: float                      # selected rotation, degrees
    S_theta0: float                   # best 'ori' support with rotation forbidden
    align_conf: float                 # distinctness of the selected offset (0..1)
    at_window_edge: bool
    null_n: int
    tau: float
    hit_mask: np.ndarray              # (N,) bool: contour points supported at the selected candidate
    sel_pts: np.ndarray               # (N,2) contour points at the selected candidate (full-res coords)
    notes: list = field(default_factory=list)
    null_samples: dict = field(default_factory=dict)   # variant -> list of null best-supports
    detail: dict = field(default_factory=dict)         # per-contour-point diagnostics at the selected candidate
    gate: str = ""                    # 'ACCEPTED' | 'UNCERTAIN: reason,...'  (match gate, NOT a part status)
    gate_reasons: list = field(default_factory=list)


def prepare_edges(rgb_w: np.ndarray, win, cfg) -> EdgeData:
    gray = cv2.cvtColor(rgb_w, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), cfg.structure.sigma_px)
    bf = blur.astype(np.float32)
    gx, gy = cv2.Sobel(bf, cv2.CV_32F, 1, 0) / 8.0, cv2.Sobel(bf, cv2.CV_32F, 0, 1) / 8.0
    G = np.minimum(np.hypot(gx, gy) / 60.0, 1.0)
    phi = np.mod(np.arctan2(gy, gx), np.pi).astype(np.float32)
    edges = cv2.Canny(blur, cfg.structure.canny_low, cfg.structure.canny_high)
    n = int(np.count_nonzero(edges))
    if n == 0:
        return EdgeData(win[0], win[1], np.full(gray.shape, 1e3, np.float32), np.zeros_like(phi), G, 0, edges,
                        np.zeros(gray.shape, np.int32))
    inv = (edges == 0).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    idx = np.flatnonzero(edges.ravel())
    phi_near = phi.ravel()[idx[np.clip(labels - 1, 0, len(idx) - 1)]].reshape(phi.shape)
    _, comp = cv2.connectedComponents(edges, connectivity=8)
    comp_near = comp.ravel()[idx[np.clip(labels - 1, 0, len(idx) - 1)]].reshape(comp.shape).astype(np.int32)
    return EdgeData(win[0], win[1], dist.astype(np.float32), phi_near.astype(np.float32), G, n, edges, comp_near)


def _arc_coverage(hit: np.ndarray, L: int) -> np.ndarray:
    """Fraction of points lying in a cyclic run of >= L consecutive hits. hit: (K,N) bool."""
    K, n = hit.shape
    L = int(min(max(L, 2), n))
    h = np.concatenate([hit, hit[:, :L - 1]], axis=1).astype(np.int32)
    c = np.concatenate([np.zeros((K, 1), np.int32), np.cumsum(h, axis=1)], axis=1)
    full = (c[:, L:] - c[:, :-L]) == L                     # (K, n): window starting at i is all hits
    ext = np.concatenate([full[:, n - (L - 1):], full], axis=1).astype(np.int32) if L > 1 else full.astype(np.int32)
    c2 = np.concatenate([np.zeros((K, 1), np.int32), np.cumsum(ext, axis=1)], axis=1)
    covered = (c2[:, L:L + n] - c2[:, :n]) > 0
    return covered.mean(axis=1)


def _evaluate(ed: EdgeData, pts, ang, centroid, offset, shifts, thetas, tau, tol, arc_L):
    """Support of every (theta, shift) candidate. Returns dict of (Nt*Ns,) arrays + candidate params."""
    Nt, Ns, N = len(thetas), len(shifts), len(pts)
    rel = pts - np.float32(centroid)                                   # (N,2)
    th = np.deg2rad(thetas)
    c, s = np.cos(th), np.sin(th)
    rx = rel[None, :, 0] * c[:, None] - rel[None, :, 1] * s[:, None]   # (Nt,N)
    ry = rel[None, :, 0] * s[:, None] + rel[None, :, 1] * c[:, None]
    X = centroid[0] + offset[0] + rx[:, None, :] + shifts[None, :, 0:1]  # (Nt,Ns,N)
    Y = centroid[1] + offset[1] + ry[:, None, :] + shifts[None, :, 1:2]
    ix = np.rint(X - ed.x0).astype(np.int64)
    iy = np.rint(Y - ed.y0).astype(np.int64)
    H, W = ed.D.shape
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ixc, iyc = np.clip(ix, 0, W - 1), np.clip(iy, 0, H - 1)
    d = ed.D[iyc, ixc]
    ph = ed.phi[iyc, ixc]
    hit = inside & (d <= tau)
    a = np.mod(ang[None, None, :] + th[:, None, None], np.pi)
    diff = np.abs(a - ph)
    diff = np.minimum(diff, np.pi - diff)
    hit_o = hit & (diff <= tol)
    K = Nt * Ns
    hit_o2 = hit_o.reshape(K, N)
    out = {
        "ori": hit_o2.mean(axis=1),
        "plain": hit.reshape(K, N).mean(axis=1),
        "arc": _arc_coverage(hit_o2, arc_L),
        "gm": np.where(inside, ed.G[iyc, ixc], 0.0).reshape(K, N).mean(axis=1),
    }
    return out, hit_o2, (X, Y)


def _valid_placements(ctx, ed_shape, offset, K, rng, cfg):
    """Random displacement vectors where an unrelated copy of the part lies wholly on free surface."""
    free = ctx.free_w
    if free is None:
        return []
    x0, y0 = ctx.win[0], ctx.win[1]
    H, W = free.shape
    probe = np.vstack([ctx.pts, ctx.interior])
    d = ctx.part.diameter
    out, tries = [], 0
    while len(out) < K and tries < 600:
        tries += 1
        r = rng.uniform(cfg.structure.null_r_min, cfg.structure.null_r_max) * d
        a = rng.uniform(0, 2 * np.pi)
        v = np.array([r * np.cos(a), r * np.sin(a)], np.float32)
        q = np.rint(probe + v + np.float32(offset) - [x0, y0]).astype(int)
        if (q[:, 0] < 0).any() or (q[:, 1] < 0).any() or (q[:, 0] >= W).any() or (q[:, 1] >= H).any():
            continue
        if free[q[:, 1], q[:, 0]].all():
            out.append(v)
    return out


def run_structure(ctx, rgb_w: np.ndarray, offset, cfg, seed: int) -> StructureResult:
    """Evaluate M3 for one part on one image window. `offset` = global (dx, dy) in full-res px."""
    sc = cfg.structure
    ed = prepare_edges(rgb_w, ctx.win, cfg)
    tol = np.deg2rad(sc.ori_tol_deg)
    N = len(ctx.pts)
    arc_L = max(3, int(round(sc.arc_min_frac * N)))
    cen = ctx.part.centroid
    res, hit_o2, (X, Y) = _evaluate(ed, ctx.pts, ctx.ang, cen, offset, ctx.shifts, ctx.thetas, ctx.tau, tol, arc_L)
    Nt, Ns = len(ctx.thetas), len(ctx.shifts)

    # selection with mild penalties: prefer small offsets/rotations among near-equal candidates (D22)
    sn = np.hypot(ctx.shifts[:, 0], ctx.shifts[:, 1]) / max(ctx.r_win, 1e-6)
    tn = np.abs(ctx.thetas) / max(float(np.abs(ctx.thetas).max()), 1e-6)
    pen = (cfg.align_local.offset_penalty * sn[None, :] + cfg.align_local.theta_penalty * tn[:, None]).reshape(-1)
    sel_score = res["ori"] - pen
    k = int(np.argmax(sel_score))
    ti, si = divmod(k, Ns)
    shift = (float(ctx.shifts[si, 0]), float(ctx.shifts[si, 1]))
    theta = float(ctx.thetas[ti])
    # distinctness: best candidate vs best candidate that is clearly elsewhere (>3 px or >10 deg)
    sh_d = np.hypot(ctx.shifts[:, 0] - shift[0], ctx.shifts[:, 1] - shift[1])
    th_d = np.abs(ctx.thetas - theta)
    far = ((sh_d[None, :] > 3.0) | (th_d[:, None] > 10.0)).reshape(-1)
    second = float(sel_score[far].max()) if far.any() else 0.0
    best = float(sel_score[k])
    align_conf = float(np.clip((best - second) / max(best, 1e-6), 0, 1)) if best > 0.05 else 0.0
    at_edge = bool(np.hypot(*shift) >= 0.9 * ctx.r_win - 1e-6)
    S_theta0 = float(res["ori"].reshape(Nt, Ns)[int(np.argmin(np.abs(ctx.thetas)))].max())

    sup = hit_o2[k]
    sel_pts = np.stack([X[ti, si], Y[ti, si]], 1)

    # null distribution: same search, contour displaced onto unrelated surface
    rng = np.random.default_rng([seed, ctx.part.id, 7])
    vs = _valid_placements(ctx, None, offset, sc.n_null, rng, cfg)
    nulls = {v: [] for v in VARIANTS}
    for v in vs:
        r2, _, _ = _evaluate(ed, ctx.pts + v, ctx.ang, (cen[0] + v[0], cen[1] + v[1]), offset,
                             ctx.shifts, ctx.thetas, ctx.tau, tol, arc_L)
        for name in VARIANTS:
            nulls[name].append(float(r2[name].max()))
    notes = []
    n_null = len(vs)
    variants = {}
    for name in VARIANTS:
        S = float(res[name].max())
        if n_null >= sc.null_min_valid:
            nm, ns = float(np.mean(nulls[name])), float(np.std(nulls[name]))
            z = (S - nm) / max(ns, sc.z_floor)
            p = (1 + sum(x >= S for x in nulls[name])) / (1 + n_null)
        else:
            nm = ns = z = p = float("nan")
        variants[name] = {"S": S, "null_mean": nm, "null_std": ns, "z": z, "p": p}
    if ctx.surface is None:
        notes.append("NO_NULL_SURFACE_PART")
    elif n_null < sc.null_min_valid:
        notes.append("NULL_TOO_FEW")
    if ed.n_edges == 0:
        notes.append("NO_EDGES_IN_WINDOW")

    # per-contour-point diagnostics at the selected candidate (for forensic figures)
    ix = np.rint(sel_pts[:, 0] - ed.x0).astype(int)
    iy = np.rint(sel_pts[:, 1] - ed.y0).astype(int)
    H, W = ed.D.shape
    inside = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ixc, iyc = np.clip(ix, 0, W - 1), np.clip(iy, 0, H - 1)
    dist = np.where(inside, ed.D[iyc, ixc], np.inf)
    a = np.mod(ctx.ang + np.deg2rad(theta), np.pi)
    err = np.abs(a - ed.phi[iyc, ixc])
    err = np.minimum(err, np.pi - err)
    detail = {"edge_dist": dist, "near": dist <= ctx.tau, "ang_err_deg": np.rad2deg(err),
              "comp": np.where(dist <= ctx.tau, ed.comp_near[iyc, ixc], 0), "cid": ctx.cid, "ed": ed}

    # match gate (alignment/match acceptance - NOT a part status): record why a match is not accepted
    reasons = []
    if at_edge:
        reasons.append("WINDOW_EDGE")
    if ctx.surface is None or n_null < sc.null_min_valid:
        reasons.append("NULL_UNAVAILABLE")
    elif variants["ori"]["p"] > sc.gate_p:
        reasons.append("NOT_ABOVE_NULL")
    gate = "ACCEPTED" if not reasons else "UNCERTAIN: " + ",".join(reasons)
    return StructureResult(variants, shift, theta, S_theta0, align_conf, at_edge, n_null, ctx.tau, sup, sel_pts,
                           notes, nulls, detail, gate, reasons)
