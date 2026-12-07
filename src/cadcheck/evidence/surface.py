"""M2 - appearance / surface-likeness evidence (reference-free, D20, D34).

Compares the part's CORE (mask eroded by the local window radius so residual misalignment cannot pull
surround pixels into it) with the surrounding ANNULUS on the neighbouring surface part. Every cue is
computed and reported separately; nothing is combined and no threshold is applied here.

Cues (direction = what a *present fastener-like part* is expected to do, declared in advance, D34):
  edge/texture statistics   log_grad_ratio(+) ks_grad(+) lbp_chi2(+)
  colour distance           hist_dist(+) dE_med(+)
  brightness / metal        dL(+) specular_frac(+) dark_frac(-)
  chromaticity              dChroma(-) hue_shift_deg(-)
The prior "present = brighter, more textured, more specular, less coloured/dark than the painted
surround" is an ASSUMPTION about metal fasteners on painted bodies (limit documented in the review).
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

# present-part direction per cue: +1 means "larger value = more part-like", -1 the opposite.
CUE_DIRECTION = {
    "log_grad_ratio": +1, "ks_grad": +1, "lbp_chi2": +1,
    "hist_dist": +1, "dE_med": +1,
    "dL": +1, "specular_frac": +1, "dark_frac": -1,
    "dChroma": -1, "hue_shift_deg": -1,
}
CUE_FAMILY = {
    "log_grad_ratio": "edge/texture", "ks_grad": "edge/texture", "lbp_chi2": "edge/texture",
    "hist_dist": "colour distance", "dE_med": "colour distance",
    "dL": "brightness", "specular_frac": "brightness", "dark_frac": "brightness",
    "dChroma": "chroma", "hue_shift_deg": "chroma",
}


def shift_mask(mask: np.ndarray, dx: float, dy: float) -> np.ndarray:
    M = np.float32([[1, 0, round(dx)], [0, 1, round(dy)]])
    return cv2.warpAffine(mask.astype(np.uint8), M, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST) > 0


def appearance_masks(ctx, offset, cfg):
    """Core and annulus masks in window coordinates, placed at the global offset (no per-part search)."""
    if ctx.surface is None or ctx.free_w is None:
        return None, None, "NO_SURFACE_PART"
    sc = cfg.surface
    half_thick = ctx.part.thickness / 2.0
    e = int(max(2, min(ctx.r_win + sc.core_margin_px, sc.core_max_frac * half_thick)))
    core = cv2.erode(ctx.solid_w.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1))) > 0
    d_part = cv2.distanceTransform((~ctx.solid_w).astype(np.uint8), cv2.DIST_L2, 3)
    d0 = ctx.r_win + sc.ann_gap_px
    R = float(np.clip(cfg.roi.annulus_frac * ctx.part.diameter, cfg.roi.annulus_min_px, cfg.roi.annulus_max_px))
    ann = ctx.free_w & (d_part > d0) & (d_part <= d0 + R)
    core, ann = shift_mask(core, *offset), shift_mask(ann, *offset)
    if core.sum() < sc.min_core_px:
        return core, ann, "CORE_TOO_SMALL"
    if ann.sum() < sc.min_annulus_px:
        return core, ann, "ANNULUS_TOO_SMALL"
    return core, ann, ""


def _hist3(lab, mask, bins):
    h, _ = np.histogramdd(lab[mask], bins=(bins, bins, bins), range=((0, 100), (-60, 60), (-60, 60)))
    return h / max(h.sum(), 1)


def _ks(a, b):
    a, b = np.sort(a), np.sort(b)
    allv = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, allv, "right") / len(a) - np.searchsorted(b, allv, "right") / len(b))))


def appearance_cues(ctx, rgb_w: np.ndarray, offset, cfg) -> dict:
    """All M2 cues for one part on one image window. Returns raw numbers (NaN + reason if unavailable)."""
    sc = cfg.surface
    nan = {k: float("nan") for k in CUE_DIRECTION}
    core, ann, reason = appearance_masks(ctx, offset, cfg)
    if reason in ("NO_SURFACE_PART", "CORE_TOO_SMALL", "ANNULUS_TOO_SMALL"):
        return {**nan, "n_core": int(core.sum()) if core is not None else 0,
                "n_ann": int(ann.sum()) if ann is not None else 0, "reason": reason}
    lab = cv2.cvtColor(rgb_w.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    Lc, La = L[core], L[ann]
    mL_c, mL_a = float(np.median(Lc)), float(np.median(La))
    out = {"n_core": int(core.sum()), "n_ann": int(ann.sum()), "reason": ""}
    out["dL"] = mL_c - mL_a
    out["dChroma"] = float(np.median(C[core]) - np.median(C[ann]))
    vc, va = np.array([a[core].mean(), b[core].mean()]), np.array([a[ann].mean(), b[ann].mean()])
    dh = abs(np.degrees(np.arctan2(vc[1], vc[0]) - np.arctan2(va[1], va[0])))
    out["hue_shift_deg"] = float(min(dh, 360 - dh))
    med_c = np.array([mL_c, np.median(a[core]), np.median(b[core])])
    med_a = np.array([mL_a, np.median(a[ann]), np.median(b[ann])])
    spread = np.median(np.linalg.norm(np.stack([La, a[ann], b[ann]], 1) - med_a, axis=1)) + 1.0
    out["dE_med"] = float(np.linalg.norm(med_c - med_a) / spread)
    out["specular_frac"] = float(np.mean((Lc > mL_a + sc.bright_margin_L) & (C[core] < sc.spec_max_chroma)))
    out["dark_frac"] = float(np.mean(Lc < mL_a - sc.dark_margin_L))
    Lb = cv2.GaussianBlur(L, (0, 0), sc.grad_sigma_px)
    G = np.hypot(cv2.Sobel(Lb, cv2.CV_32F, 1, 0), cv2.Sobel(Lb, cv2.CV_32F, 0, 1))
    out["log_grad_ratio"] = float(np.log((G[core].mean() + 1e-3) / (G[ann].mean() + 1e-3)))
    out["ks_grad"] = _ks(G[core], G[ann])
    lbp = local_binary_pattern(np.clip(L * 2.55, 0, 255).astype(np.uint8), 8, 1, "uniform")
    hc = np.bincount(lbp[core].astype(int), minlength=10)[:10] / core.sum()
    ha = np.bincount(lbp[ann].astype(int), minlength=10)[:10] / ann.sum()
    out["lbp_chi2"] = float(0.5 * np.sum((hc - ha) ** 2 / (hc + ha + 1e-9)))
    bc = float(np.sum(np.sqrt(_hist3(lab, core, sc.hist_bins) * _hist3(lab, ann, sc.hist_bins))))
    out["hist_dist"] = float(np.sqrt(max(0.0, 1 - bc)))
    return out
