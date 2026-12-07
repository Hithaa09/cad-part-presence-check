"""Part extraction from the label mask: cleaning, visibility, geometry, ROIs (D3, D4, D16, D21)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Part:
    id: int
    name: str
    visible: bool
    reason: str                      # 'ok' | 'not_in_mask' | 'only_slivers'
    raw_pixels: int
    bbox: tuple | None = None        # x0, y0, x1, y1 (x1/y1 exclusive), solid pixels only
    solid: np.ndarray | None = None  # bool crop of cleaned part pixels
    area: int = 0
    centroid: tuple = (0.0, 0.0)     # full-resolution (x, y)
    diameter: float = 0.0            # equivalent diameter of the solid area
    thickness: float = 0.0           # 2 * max distance transform
    contours: list = field(default_factory=list)  # each (N,2) float32, full-res coords


def extract_parts(mask_ids: np.ndarray, metas, cfg) -> list:
    """Build Part objects. A part with no solid component is NOT VISIBLE (D4)."""
    k = cfg.mask.open_kernel_px
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    parts = []
    for m in metas:
        ys, xs = np.nonzero(mask_ids == m.id)
        raw = int(len(ys))
        if raw == 0:
            parts.append(Part(m.id, m.name, False, "not_in_mask", 0))
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        crop = np.zeros((y1 - y0 + 4, x1 - x0 + 4), np.uint8)
        crop[ys - y0 + 2, xs - x0 + 2] = 1
        opened = cv2.morphologyEx(crop, cv2.MORPH_OPEN, kernel)
        n, lab, st, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        keep = np.zeros_like(opened, dtype=bool)
        max_dt = 0.0
        for i in range(1, n):
            comp = lab == i
            if st[i, cv2.CC_STAT_AREA] < cfg.mask.min_area_px:
                continue
            dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3).max()
            if 2 * dt < cfg.mask.min_thickness_px:
                continue
            keep |= comp
            max_dt = max(max_dt, float(dt))
        if not keep.any():
            parts.append(Part(m.id, m.name, False, "only_slivers", raw))
            continue
        yy, xx = np.nonzero(keep)
        bx0, bx1, by0, by1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
        solid = keep[by0:by1, bx0:bx1]
        ox, oy = x0 - 2 + bx0, y0 - 2 + by0
        area = int(solid.sum())
        cnts, _ = cv2.findContours(solid.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cnts = [(c[:, 0, :].astype(np.float32) + np.float32([ox, oy])).astype(np.float32) for c in cnts if len(c) >= 8]
        cy, cx = np.nonzero(solid)
        parts.append(Part(m.id, m.name, True, "ok", raw, (ox, oy, ox + solid.shape[1], oy + solid.shape[0]),
                          solid, area, (float(cx.mean() + ox), float(cy.mean() + oy)),
                          float(2 * np.sqrt(area / np.pi)), 2 * max_dt, cnts))
    return parts


def label_image(parts, shape) -> np.ndarray:
    """Cleaned label image (uint16): only solid components of visible parts."""
    lab = np.zeros(shape, np.uint16)
    for p in parts:
        if p.visible:
            x0, y0, x1, y1 = p.bbox
            lab[y0:y1, x0:x1][p.solid] = p.id
    return lab


def clamp_window(x0, y0, x1, y1, shape):
    h, w = shape
    return int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1))


def solid_in_window(part: Part, win) -> np.ndarray:
    x0, y0, x1, y1 = win
    out = np.zeros((y1 - y0, x1 - x0), bool)
    bx0, by0, bx1, by1 = part.bbox
    ix0, iy0, ix1, iy1 = max(x0, bx0), max(y0, by0), min(x1, bx1), min(y1, by1)
    if ix1 > ix0 and iy1 > iy0:
        out[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = part.solid[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
    return out


def find_surface(part: Part, parts, label_img, cfg):
    """The larger neighbouring part this part sits on (e.g. box for a bolt), or None (D16).

    Chosen as the most common neighbouring id near the part that is at least
    `surface_min_ratio` times larger. Generic: no names, no ids hardcoded.
    """
    r = int(max(cfg.roi.annulus_min_px, min(cfg.roi.annulus_max_px, cfg.roi.annulus_frac * part.diameter)))
    win = clamp_window(part.bbox[0] - r, part.bbox[1] - r, part.bbox[2] + r, part.bbox[3] + r, label_img.shape)
    solid = solid_in_window(part, win)
    dist = cv2.distanceTransform((~solid).astype(np.uint8), cv2.DIST_L2, 3)
    ring = (dist > 0) & (dist <= r)
    ids = label_img[win[1]:win[3], win[0]:win[2]][ring]
    ids = ids[(ids != 0) & (ids != part.id)]
    if ids.size == 0:
        return None
    by_id = {p.id: p for p in parts if p.visible}
    vals, counts = np.unique(ids, return_counts=True)
    for pid in vals[np.argsort(-counts)]:
        cand = by_id.get(int(pid))
        if cand is not None and cand.area >= cfg.roi.surface_min_ratio * part.area:
            return cand
    return None


def contour_samples(part: Part, n_points: int):
    """Arc-length-uniform contour points, tangent-based axial normals and contour ids.

    Returns pts (N,2) float32, normal angle (N,) in radians (axial, mod pi), cid (N,) int.
    """
    lens = np.array([cv2.arcLength(c.reshape(-1, 1, 2), True) for c in part.contours])
    alloc = np.maximum(8, np.round(n_points * lens / lens.sum())).astype(int)
    pts, ang, cid = [], [], []
    for ci, (c, n) in enumerate(zip(part.contours, alloc)):
        seg = np.sqrt(((np.roll(c, -1, 0) - c) ** 2).sum(1))
        s = np.concatenate([[0], np.cumsum(seg)])
        t = np.linspace(0, s[-1], n, endpoint=False)
        cc = np.vstack([c, c[:1]])
        x = np.interp(t, s, cc[:, 0])
        y = np.interp(t, s, cc[:, 1])
        k = max(1, n // 40)  # tangent over +-k samples
        tx = np.roll(x, -k) - np.roll(x, k)
        ty = np.roll(y, -k) - np.roll(y, k)
        a = np.arctan2(ty, tx) + np.pi / 2
        pts.append(np.stack([x, y], 1))
        ang.append(np.mod(a, np.pi))
        cid.append(np.full(n, ci))
    return np.vstack(pts).astype(np.float32), np.concatenate(ang).astype(np.float32), np.concatenate(cid)


def symmetry_spectrum(part: Part):
    """Normalised amplitudes of radial-signature harmonics 2..12 of the outer contour (None if the
    contour does not wrap the centroid, e.g. partly occluded or cut-off parts)."""
    c = max(part.contours, key=lambda q: cv2.contourArea(q.reshape(-1, 1, 2)))
    cx, cy = part.centroid
    ang = np.arctan2(c[:, 1] - cy, c[:, 0] - cx)
    rad = np.hypot(c[:, 0] - cx, c[:, 1] - cy)
    idx = np.clip(np.digitize(ang, np.linspace(-np.pi, np.pi, 361)) - 1, 0, 359)
    prof = np.full(360, np.nan)
    for b in range(360):
        sel = rad[idx == b]
        if sel.size:
            prof[b] = sel.max()
    good = ~np.isnan(prof)
    if good.sum() < 300:
        return None
    prof = np.interp(np.arange(360), np.flatnonzero(good), prof[good], period=360)
    spec = np.abs(np.fft.rfft(prof - prof.mean())) / 360 * 2 / prof.mean()
    return spec[2:13]


def symmetry_order(part: Part, circle_amp: float) -> int:
    """Rotational symmetry order from the outer contour's radial signature (D21).

    0 => circular (rotation unobservable); k>=2 => k-fold; 1 => asymmetric / unknown.
    Generic: derived from the part's own mask, no assumption about bolt heads.
    """
    harm = symmetry_spectrum(part)
    if harm is None:
        return 1
    if harm.max() < circle_amp:
        return 0
    return int(np.argmax(harm) + 2)
