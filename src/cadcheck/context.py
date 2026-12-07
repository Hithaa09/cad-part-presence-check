"""Per-part analysis context: window, masks, contour samples, search grid (D16, D22).

Built once per (case, part) from CAD/mask geometry only (no photo pixels), then reused for every
image (real held-out cases and synthetic edits alike).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .parts import Part, clamp_window, contour_samples, find_surface, solid_in_window


@dataclass
class PartContext:
    part: Part
    surface: Part | None
    win: tuple                  # x0, y0, x1, y1 in full-res coordinates
    solid_w: np.ndarray         # bool, window coords
    roi_w: np.ndarray           # eroded part mask (D16)
    annulus_w: np.ndarray | None  # surface pixels around the part (None if the part is itself the surface)
    free_w: np.ndarray | None   # surface pixels where an unrelated copy of the part could sit (null)
    pts: np.ndarray             # (N,2) contour samples, full-res
    ang: np.ndarray             # (N,) axial normal angle
    cid: np.ndarray             # (N,) contour id
    interior: np.ndarray        # (M,2) sample pixels inside the part, full-res (null validity test)
    r_win: float                # local shift radius
    shifts: np.ndarray          # (Ns,2) candidate shifts (disc)
    thetas: np.ndarray          # (Nt,) degrees
    tau: float                  # edge distance tolerance in px

    def crop(self, rgb: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self.win
        return rgb[y0:y1, x0:x1]


def build_context(part: Part, parts, label_img: np.ndarray, cfg) -> PartContext:
    shape = label_img.shape
    surface = find_surface(part, parts, label_img, cfg)
    d = part.diameter
    r_win = float(np.clip(cfg.align_local.r_frac * d, cfg.align_local.r_min_px, cfg.align_local.r_max_px))
    if surface is not None:
        m = int(cfg.structure.null_r_max * d + 0.5 * d + r_win + 12)
        cx, cy = part.centroid
        win = clamp_window(cx - m, cy - m, cx + m, cy + m, shape)
    else:
        b = part.bbox
        pad = int(r_win + 15)
        win = clamp_window(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad, shape)
    x0, y0, x1, y1 = win
    solid_w = solid_in_window(part, win)
    e = max(2, int(round(cfg.roi.erode_frac * d)))
    roi_w = cv2.erode(solid_w.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1))).astype(bool)
    if not roi_w.any():  # very thin part: keep it rather than lose it (D16)
        roi_w = solid_w.copy()

    annulus_w = free_w = None
    if surface is not None:
        lab_w = label_img[y0:y1, x0:x1]
        surf = lab_w == surface.id
        gap = cfg.roi.annulus_gap_px
        d_nonsurf = cv2.distanceTransform(surf.astype(np.uint8), cv2.DIST_L2, 3)
        free_w = surf & (d_nonsurf > gap)
        d_part = cv2.distanceTransform((~solid_w).astype(np.uint8), cv2.DIST_L2, 3)
        R = float(np.clip(cfg.roi.annulus_frac * d, cfg.roi.annulus_min_px, cfg.roi.annulus_max_px))
        annulus_w = free_w & (d_part > gap) & (d_part <= R)

    pts, ang, cid = contour_samples(part, cfg.structure.n_points)
    ys, xs = np.nonzero(roi_w)
    rng = np.random.default_rng([1234, part.id])
    sel = rng.choice(len(ys), size=min(80, len(ys)), replace=False)
    interior = np.stack([xs[sel] + x0, ys[sel] + y0], 1).astype(np.float32)

    step = cfg.align_local.shift_step_px
    g = np.arange(-r_win, r_win + 1e-6, step)
    sx, sy = np.meshgrid(g, g)
    keep = np.hypot(sx, sy) <= r_win + 1e-6
    shifts = np.stack([sx[keep], sy[keep]], 1).astype(np.float32)
    th = cfg.align_local.theta_max_deg
    thetas = np.arange(-th, th + 1e-6, cfg.align_local.theta_step_deg).astype(np.float32)
    tau = float(np.clip(cfg.structure.tau_frac * d, cfg.structure.tau_min_px, cfg.structure.tau_max_px))
    return PartContext(part, surface, win, solid_w, roi_w, annulus_w, free_w, pts, ang, cid, interior,
                       r_win, shifts, thetas, tau)
