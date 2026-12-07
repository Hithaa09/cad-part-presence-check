"""Reference-based pose measurement for the ORIENTATION_CHANGED flag (D45 OP4).

The reference window is rotated about the part centroid and matched (NCC, small translation search) to the test
window inside the part's bounding box. This is independent of M3's selected angle. Parts whose appearance is
rotation-symmetric give a flat NCC curve (gain ~ 0) and are never flagged.
"""
from __future__ import annotations

import cv2
import numpy as np


def estimate_rotation(ctx, test_w: np.ndarray, ref_w: np.ndarray, offset, cfg) -> dict:
    sig = cfg.pose.blur_sigma_px
    g = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), sig)
    gt, gr = g(test_w), g(ref_w)
    H, W = gt.shape
    ys, xs = np.nonzero(ctx.solid_w)
    pad_s = int(np.ceil(ctx.r_win)) + 2
    x0, x1 = int(xs.min() + offset[0]), int(xs.max() + 1 + offset[0])
    y0, y1 = int(ys.min() + offset[1]), int(ys.max() + 1 + offset[1])
    x0, y0, x1, y1 = max(x0, pad_s), max(y0, pad_s), min(x1, W - pad_s), min(y1, H - pad_s)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return {"theta": float("nan"), "gain": float("nan"), "ncc0": float("nan"), "reason": "BOX_TOO_SMALL"}
    tmpl = gt[y0:y1, x0:x1]
    if tmpl.std() < 1e-3:
        return {"theta": float("nan"), "gain": float("nan"), "ncc0": float("nan"), "reason": "FLAT_TEMPLATE"}
    cx = ctx.part.centroid[0] - ctx.win[0] + offset[0]
    cy = ctx.part.centroid[1] - ctx.win[1] + offset[1]
    thetas = np.arange(-cfg.decide.rot_range_deg, cfg.decide.rot_range_deg + 1e-6, cfg.decide.rot_step_deg)
    ncc = []
    for th in thetas:
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(th), 1.0)
        rot = cv2.warpAffine(gr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        region = rot[y0 - pad_s:y1 + pad_s, x0 - pad_s:x1 + pad_s]
        ncc.append(float(cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED).max()))
    ncc = np.array(ncc)
    k = int(np.argmax(ncc))
    i0 = int(np.argmin(np.abs(thetas)))
    return {"theta": float(thetas[k]), "gain": float(ncc[k] - ncc[i0]), "ncc0": float(ncc[i0]), "reason": ""}
