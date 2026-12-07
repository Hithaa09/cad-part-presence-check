"""Global alignment of the CAD mask to a real photograph (translation only) with a confidence (D22).

Phase 1 showed the CAD and photo share a pose (offset <= ~16 px at full resolution, ECC was unreliable),
so only a translation is estimated. Local, per-part refinement is constrained and lives in
`evidence/structure.py`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class GlobalAlign:
    dx: float            # full-res px: real_point = mask_point + (dx, dy)
    dy: float
    peak: float          # normalised correlation at the optimum (0..1)
    prominence: float    # (peak - best distant peak) / (peak - median): 1 = unique, 0 = ambiguous
    at_boundary: bool    # optimum on the edge of the search window


def gradient_magnitude(gray: np.ndarray, sigma: float) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return np.hypot(gx, gy)


def estimate_global(real_rgb: np.ndarray, label_img: np.ndarray, cfg) -> GlobalAlign:
    """Match the union-silhouette outline of all visible parts to the photo's gradient magnitude."""
    s = cfg.align_global.scale
    search = int(round(cfg.align_global.search_px * s))
    gray = cv2.cvtColor(real_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    G = gradient_magnitude(gray, cfg.align_global.blur_sigma)
    G = np.minimum(G / (np.percentile(G, 99) + 1e-6), 1.0)

    sil = cv2.resize((label_img > 0).astype(np.uint8), (G.shape[1], G.shape[0]), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(sil, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    outline = np.zeros_like(G)
    cv2.drawContours(outline, cnts, -1, 1.0, 1)
    outline = cv2.GaussianBlur(outline, (0, 0), 1.5)
    ys, xs = np.nonzero(outline > 1e-3)
    tx0, tx1, ty0, ty1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    tpl = outline[ty0:ty1, tx0:tx1].astype(np.float32)

    Gp = cv2.copyMakeBorder(G, search, search, search, search, cv2.BORDER_CONSTANT, value=0)
    region = Gp[ty0:ty1 + 2 * search, tx0:tx1 + 2 * search]
    res = cv2.matchTemplate(region, tpl, cv2.TM_CCORR_NORMED)
    j, i = np.unravel_index(np.argmax(res), res.shape)
    peak = float(res[j, i])
    # sub-pixel refinement (parabola) on each axis
    def refine(a, k, n):
        if 0 < k < n - 1:
            den = a[k - 1] - 2 * a[k] + a[k + 1]
            return k + (0.5 * (a[k - 1] - a[k + 1]) / den if abs(den) > 1e-12 else 0.0)
        return float(k)
    fi, fj = refine(res[j, :], i, res.shape[1]), refine(res[:, i], j, res.shape[0])
    # second-best *distinct* local maximum (ridge shoulders along a straight edge are not maxima)
    k = 2 * max(2, int(0.1 * search)) + 1
    is_max = res == cv2.dilate(res, np.ones((k, k), np.uint8))
    is_max[max(0, j - k):j + k + 1, max(0, i - k):i + k + 1] = False
    second = float(res[is_max].max()) if is_max.any() else float(np.median(res))
    med = float(np.median(res))
    prom = (peak - second) / (peak - med + 1e-9)
    boundary = bool(i in (0, res.shape[1] - 1) or j in (0, res.shape[0] - 1))
    return GlobalAlign(dx=(fi - search) / s, dy=(fj - search) / s, peak=peak,
                       prominence=float(np.clip(prom, 0, 1)), at_boundary=boundary)


# ---------------------------------------------------------------------------------------------
# Scale-aware global alignment (D30). Fitted from the global outline ONLY - never from per-part
# results - so per-part searches stay tight and cannot be pulled around by part-level evidence.
# ---------------------------------------------------------------------------------------------
@dataclass
class GlobalTransform:
    """Maps CAD/mask coordinates to photo coordinates: p' = A + S (p - O), S = diag(sx, sy). Full-res px."""
    sx: float
    sy: float
    ax: float
    ay: float
    ox: float
    oy: float
    centre: tuple          # outline bounding-box centre (full-res)
    peak: float
    prominence: float
    at_boundary: bool
    mode: str              # 'translation' | 'scaled'

    def offset_at(self, x: float, y: float) -> tuple:
        """Displacement (dx, dy) the transform applies at mask point (x, y)."""
        return (self.ax + self.sx * (x - self.ox) - x, self.ay + self.sy * (y - self.oy) - y)

    def centre_shift(self) -> tuple:
        return self.offset_at(*self.centre)


def _outline_maps(real_rgb, label_img, cfg):
    s = cfg.align_global.scale
    gray = cv2.cvtColor(real_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    G = gradient_magnitude(gray, cfg.align_global.blur_sigma)
    G = np.minimum(G / (np.percentile(G, 99) + 1e-6), 1.0)
    sil = cv2.resize((label_img > 0).astype(np.uint8), (G.shape[1], G.shape[0]), interpolation=cv2.INTER_NEAREST)
    cnts, _ = cv2.findContours(sil, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    outline = np.zeros_like(G)
    cv2.drawContours(outline, cnts, -1, 1.0, 1)
    return G, cv2.GaussianBlur(outline, (0, 0), 1.5)


def _match_scaled(G, outline, sx, sy, search):
    """Correlate the outline, scaled about its bbox centre, with G. Returns (peak, res, geometry)."""
    ys, xs = np.nonzero(outline > 1e-3)
    tx0, tx1, ty0, ty1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    tpl = outline[ty0:ty1, tx0:tx1].astype(np.float32)
    h0, w0 = tpl.shape
    w, h = max(8, int(round(w0 * sx))), max(8, int(round(h0 * sy)))
    if (w, h) != (w0, h0):
        tpl = cv2.resize(tpl, (w, h), interpolation=cv2.INTER_LINEAR)
    cx, cy = tx0 + w0 / 2.0, ty0 + h0 / 2.0
    x0, y0 = int(round(cx - w / 2.0)), int(round(cy - h / 2.0))
    P = search + int(0.1 * max(h0, w0)) + 5
    Gp = cv2.copyMakeBorder(G, P, P, P, P, cv2.BORDER_CONSTANT, value=0)
    region = Gp[P + y0 - search:P + y0 + h + search, P + x0 - search:P + x0 + w + search]
    res = cv2.matchTemplate(region, tpl, cv2.TM_CCORR_NORMED)
    j, i = np.unravel_index(np.argmax(res), res.shape)
    geo = dict(x0=x0, y0=y0, sx=w / w0, sy=h / h0, ox=float(tx0), oy=float(ty0), cx=cx, cy=cy)
    return float(res[j, i]), res, geo


def _subpixel(res, j, i):
    def r1(a, k, n):
        if 0 < k < n - 1:
            den = a[k - 1] - 2 * a[k] + a[k + 1]
            return k + (0.5 * (a[k - 1] - a[k + 1]) / den if abs(den) > 1e-12 else 0.0)
        return float(k)
    return r1(res[j, :], i, res.shape[1]), r1(res[:, i], j, res.shape[0])


def _to_transform(res, geo, search, s, mode, peak):
    j, i = np.unravel_index(np.argmax(res), res.shape)
    fi, fj = _subpixel(res, j, i)
    k = 2 * max(2, int(0.1 * search)) + 1
    is_max = res == cv2.dilate(res, np.ones((k, k), np.uint8))
    is_max[max(0, j - k):j + k + 1, max(0, i - k):i + k + 1] = False
    second = float(res[is_max].max()) if is_max.any() else float(np.median(res))
    prom = float(np.clip((peak - second) / (peak - float(np.median(res)) + 1e-9), 0, 1))
    Ax_h, Ay_h = geo["x0"] + fi - search, geo["y0"] + fj - search
    return GlobalTransform(sx=geo["sx"], sy=geo["sy"], ax=Ax_h / s, ay=Ay_h / s, ox=geo["ox"] / s, oy=geo["oy"] / s,
                           centre=(geo["cx"] / s, geo["cy"] / s), peak=peak, prominence=prom,
                           at_boundary=bool(i in (0, res.shape[1] - 1) or j in (0, res.shape[0] - 1)), mode=mode)


def estimate_global_transform(real_rgb, label_img, cfg, scaled: bool = True) -> GlobalTransform:
    """Translation-only (scaled=False, the old behaviour) or anisotropic scale + translation (D30).

    Scale grid: +-4 % in 1 % steps, refined +-0.5 % in 0.25 % steps. Peak = normalised correlation of the
    union-silhouette outline with the photo's gradient magnitude.
    """
    s = cfg.align_global.scale
    search = int(round(cfg.align_global.search_px * s))
    G, outline = _outline_maps(real_rgb, label_img, cfg)
    if not scaled:
        peak, res, geo = _match_scaled(G, outline, 1.0, 1.0, search)
        return _to_transform(res, geo, search, s, "translation", peak)
    best = (-1.0, None, None)
    coarse = 1.0 + np.arange(-4, 5) * 0.01
    for sx in coarse:
        for sy in coarse:
            peak, res, geo = _match_scaled(G, outline, sx, sy, search)
            if peak > best[0]:
                best = (peak, res, geo)
    c = best[2]
    fine = np.arange(-2, 3) * 0.0025
    for dsx in fine:
        for dsy in fine:
            peak, res, geo = _match_scaled(G, outline, c["sx"] + dsx, c["sy"] + dsy, search)
            if peak > best[0]:
                best = (peak, res, geo)
    return _to_transform(best[1], best[2], search, s, "scaled", best[0])


def sector_residuals(real_rgb, label_img, cfg, tf: GlobalTransform, n_sectors: int = 8, search_px: int = 12):
    """Residual of a transform measured on the outline only (never on parts).

    The warped outline is split into angular sectors; each sector is re-matched locally and its offset is
    projected on the sector's outline normal (the along-edge component is unconstrained: aperture problem).
    Returns list of dicts and the RMS of the normal residuals in full-res px.
    """
    s = cfg.align_global.scale
    G, outline = _outline_maps(real_rgb, label_img, cfg)
    M = np.float32([[tf.sx, 0, tf.ax * s - tf.sx * tf.ox * s], [0, tf.sy, tf.ay * s - tf.sy * tf.oy * s]])
    warped = cv2.warpAffine(outline, M, (outline.shape[1], outline.shape[0]))
    ys, xs = np.nonzero(warped > 0.05)
    cx, cy = xs.mean(), ys.mean()
    ang = np.arctan2(ys - cy, xs - cx)
    out = []
    search = int(round(search_px * s))
    Gp = cv2.copyMakeBorder(G, search, search, search, search, cv2.BORDER_CONSTANT, value=0)
    for k in range(n_sectors):
        lo, hi = -np.pi + k * 2 * np.pi / n_sectors, -np.pi + (k + 1) * 2 * np.pi / n_sectors
        sel = (ang >= lo) & (ang < hi)
        if sel.sum() < 50:
            continue
        sx_, sy_ = xs[sel], ys[sel]
        x0, x1, y0, y1 = sx_.min(), sx_.max() + 1, sy_.min(), sy_.max() + 1
        tpl = np.zeros((y1 - y0, x1 - x0), np.float32)
        tpl[sy_ - y0, sx_ - x0] = warped[sy_, sx_]
        region = Gp[y0:y1 + 2 * search, x0:x1 + 2 * search]
        res = cv2.matchTemplate(region, tpl, cv2.TM_CCORR_NORMED)
        j, i = np.unravel_index(np.argmax(res), res.shape)
        fi, fj = _subpixel(res, j, i)
        r = np.array([fi - search, fj - search]) / s
        pts = np.stack([sx_, sy_], 1).astype(float)
        pts -= pts.mean(0)
        w, v = np.linalg.eigh(np.cov(pts.T))
        normal = v[:, 0]                      # smallest-variance direction ~ outline normal
        out.append({"sector": k, "centre_deg": round(np.degrees((lo + hi) / 2), 0),
                    "res_dx": float(r[0]), "res_dy": float(r[1]), "res_normal": float(r @ normal),
                    "peak": float(res[j, i])})
    rms = float(np.sqrt(np.mean([o["res_normal"] ** 2 for o in out]))) if out else float("nan")
    return out, rms
