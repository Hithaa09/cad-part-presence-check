"""M1 - change versus an intact reference photo (optional path, D20, D23).

Answers only "did this region change?". It does NOT answer "is the part gone?" - a rotated bolt changes
too (D11). Reported raw, no threshold. Test and reference must be pixel-aligned (checked elsewhere).
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .surface import shift_mask

CHANGE_CUES = ("ssim_loss_norm", "ssim_loss_raw", "edge_change", "mad_raw", "hist_change")


def change_cues(ctx, test_w: np.ndarray, ref_w: np.ndarray, offset, cfg) -> dict:
    """Change cues for one part window. ROI = part mask at the global offset, dilated by the local window."""
    r = int(round(ctx.r_win + cfg.change.roi_dilate_extra_px))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    roi = shift_mask(cv2.dilate(ctx.solid_w.astype(np.uint8), k), *offset)
    if roi.sum() < 50:
        return {c: float("nan") for c in CHANGE_CUES} | {"reason": "ROI_TOO_SMALL"}
    gt = cv2.cvtColor(test_w, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gr = cv2.cvtColor(ref_w, cv2.COLOR_RGB2GRAY).astype(np.float32)
    out = {"reason": ""}
    # photometric normalisation: gain/offset fitted on the surrounding annulus (robust to lighting change)
    if ctx.annulus_w is not None:
        ann = shift_mask(ctx.annulus_w, *offset)
        if ann.sum() > 200:
            A = np.stack([gr[ann], np.ones(ann.sum())], 1)
            gain, off = np.linalg.lstsq(A, gt[ann], rcond=None)[0]
        else:
            gain, off = 1.0, 0.0
    else:
        gain, off = 1.0, 0.0
    gr_n = np.clip(gr * gain + off, 0, 255)
    w = cfg.change.ssim_win
    for name, ref in (("ssim_loss_norm", gr_n), ("ssim_loss_raw", gr)):
        _, smap = structural_similarity(gt, ref, data_range=255, win_size=w, full=True)
        out[name] = float(1.0 - smap[roi].mean())
    out["mad_raw"] = float(np.abs(gt - gr)[roi].mean() / 255.0)
    et = cv2.Canny(cv2.GaussianBlur(gt.astype(np.uint8), (0, 0), 1.5), cfg.structure.canny_low, cfg.structure.canny_high) > 0
    er = cv2.Canny(cv2.GaussianBlur(gr.astype(np.uint8), (0, 0), 1.5), cfg.structure.canny_low, cfg.structure.canny_high) > 0
    d = np.ones((3, 3), np.uint8)
    et, er = cv2.dilate(et.astype(np.uint8), d) > 0, cv2.dilate(er.astype(np.uint8), d) > 0
    union = ((et | er) & roi).sum()
    out["edge_change"] = float(1.0 - ((et & er) & roi).sum() / union) if union else 0.0
    lt = cv2.cvtColor(test_w.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lr = cv2.cvtColor(ref_w.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    def h3(lab):
        h, _ = np.histogramdd(lab[roi], bins=(8, 8, 8), range=((0, 100), (-60, 60), (-60, 60)))
        return h / max(h.sum(), 1)
    out["hist_change"] = float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(h3(lt) * h3(lr))))))
    return out
