"""Seeded synthetic edits of the INTACT main photograph (tuning set, D15, D35).

Source image: the main case's intact photo only. TestCase2 and the provided edited images are never used
as sources, so nothing here is tuned on held-out data. Edits are placed where the part actually sits in the
photo (global offset + the intact photo's own best local shift), with random palettes/parameters so rules
are not fitted to one colour (e.g. scribbles are not only brown; holes are dark OR bright).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from cadcheck.evidence.surface import shift_mask

ABSENT_EDITS = ("flat_paint", "inpaint", "texture_swap", "scribble_dense", "hole")
AMBIGUOUS_EDITS = ("scribble_partial", "scribble_mid")
PRESENT_EDITS = ("none", "rotate", "shift", "brightness_contrast", "blur", "noise", "jpeg")
ALL_EDITS = ABSENT_EDITS + AMBIGUOUS_EDITS + PRESENT_EDITS
CONTENT_CHANGED = set(ABSENT_EDITS) | set(AMBIGUOUS_EDITS) | {"rotate", "shift"}
PALETTE = {"brown": (90, 70, 50), "black": (25, 25, 28), "dark_red": (110, 35, 35),
           "navy": (30, 40, 95), "dark_green": (35, 80, 45)}


@dataclass
class SynthSample:
    part_id: int
    edit: str
    rep: int
    klass: str            # present | absent | ambiguous (what the edit is MEANT to be)
    changed: bool         # content changed versus the intact crop
    img: np.ndarray       # edited window (RGB)
    ref: np.ndarray       # unedited window (RGB)
    params: dict = field(default_factory=dict)


def klass_of(edit: str) -> str:
    return "absent" if edit in ABSENT_EDITS else ("ambiguous" if edit in AMBIGUOUS_EDITS else "present")


def _blend(img, fill, alpha):
    a = alpha[..., None]
    return np.clip(img.astype(np.float32) * (1 - a) + fill.astype(np.float32) * a, 0, 255).astype(np.uint8)


def _disc_alpha(shape, centre, radius, feather=3.0):
    m = np.zeros(shape[:2], np.float32)
    cv2.circle(m, (int(round(centre[0])), int(round(centre[1]))), int(round(radius)), 1.0, -1)
    return np.clip(cv2.GaussianBlur(m, (0, 0), feather), 0, 1)


def _surface_stats(img, ann, rng_noise_floor=1.0):
    px = img[ann]
    colour = np.median(px, axis=0)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 3)
    sigma = 1.4826 * np.median(np.abs(hp[ann] - np.median(hp[ann]))) + rng_noise_floor * 0.0
    return colour, float(sigma)


def _scribble(img, roi, region, rng, target, thick, colour):
    h, w = roi.shape
    mask = np.zeros((h, w), np.uint8)
    confine = cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ys, xs = np.nonzero(roi)
    p = np.array([xs[rng.integers(len(xs))], ys[rng.integers(len(ys))]], float)
    ang = rng.uniform(0, 2 * np.pi)
    cx, cy = xs.mean(), ys.mean()
    area = roi.sum()
    cover = 0.0
    for step in range(900):
        ang += rng.normal(0, 0.9)
        q = p + rng.uniform(10, 22) * np.array([np.cos(ang), np.sin(ang)])
        qi = (int(np.clip(q[0], 0, w - 1)), int(np.clip(q[1], 0, h - 1)))
        if not confine[qi[1], qi[0]]:
            ang = np.arctan2(cy - p[1], cx - p[0]) + rng.normal(0, 0.5)
            continue
        cv2.line(mask, (int(p[0]), int(p[1])), qi, 255, int(thick))
        p = np.array(qi, float)
        if step % 4 == 0:
            cover = float(((mask > 0) & roi).sum() / area)
            if cover >= target:
                break
    a = np.clip(cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 0.8), 0, 1)
    col = np.clip(np.array(colour, float) + rng.normal(0, 6, 3), 0, 255)
    fill = np.broadcast_to(col, img.shape).copy()
    return _blend(img, fill, a), cover


def apply_edit(kind, ref_w, ctx, place, rgb_full, bg_xy, rng, cfg):
    """Return (edited_window, params). All geometry is in window coordinates."""
    sy = cfg.synth
    img = ref_w.copy()
    h, w = img.shape[:2]
    part = ctx.part
    cen = np.array([part.centroid[0] - ctx.win[0] + place[0], part.centroid[1] - ctx.win[1] + place[1]])
    solid = shift_mask(ctx.solid_w, *place)
    region = cv2.dilate(solid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    roi = shift_mask(ctx.roi_w, *place)
    ann = shift_mask(ctx.annulus_w, *place) if ctx.annulus_w is not None else None
    if ann is None or ann.sum() < 50:
        ann = shift_mask(ctx.free_w, *place)
    colour, sigma = _surface_stats(ref_w, ann)
    alpha = np.clip(cv2.GaussianBlur(region.astype(np.float32), (0, 0), 2.5), 0, 1)
    ext = 0.5 * max(part.bbox[2] - part.bbox[0], part.bbox[3] - part.bbox[1])
    params = {}

    def flat(base):
        fill = np.clip(colour + rng.normal(0, max(sigma, 0.5), base.shape), 0, 255)
        return _blend(base, fill, alpha)

    if kind == "none":
        return img, params
    if kind == "flat_paint":
        return flat(img), params
    if kind == "inpaint":
        m = (cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255).astype(np.uint8)
        return cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA), params
    if kind == "texture_swap":
        ys, xs = np.nonzero(region)
        py0, px0 = int(ys.min()) - 10, int(xs.min()) - 10
        bh, bw = int(ys.max() - ys.min()) + 21, int(xs.max() - xs.min()) + 21      # patch covers the whole region
        H, W = rgb_full.shape[:2]
        ok = [(cx, cy) for cx, cy in bg_xy if cy - bh // 2 >= 0 and cx - bw // 2 >= 0 and cy - bh // 2 + bh <= H and cx - bw // 2 + bw <= W]
        if not ok:
            raise RuntimeError("no background patch large enough for texture_swap")
        cx, cy = ok[rng.integers(len(ok))]
        y0, x0 = int(cy - bh // 2), int(cx - bw // 2)
        patch = rgb_full[y0:y0 + bh, x0:x0 + bw]
        fill = np.zeros_like(img)
        ya, yb, xa, xb = max(py0, 0), min(py0 + bh, h), max(px0, 0), min(px0 + bw, w)
        fill[ya:yb, xa:xb] = patch[ya - py0:yb - py0, xa - px0:xb - px0]
        assert fill[region].any(axis=-1).all() or (patch.min() == 0), "texture fill does not cover the region"
        return _blend(img, fill, alpha), {"bg_xy": (int(cx), int(cy))}
    if kind in ("scribble_dense", "scribble_mid", "scribble_partial"):
        lo, hi = {"scribble_dense": sy.scribble_dense_cov, "scribble_mid": sy.scribble_mid_cov,
                  "scribble_partial": sy.scribble_partial_cov}[kind]
        target = float(rng.uniform(lo, hi))
        name = list(PALETTE)[rng.integers(len(PALETTE))]
        out, cover = _scribble(img, roi, region, rng, target, rng.uniform(*sy.stroke_px), PALETTE[name])
        return out, {"colour": name, "coverage": cover, "target": target}
    if kind == "hole":
        base = flat(img)
        r_h = float(rng.uniform(*sy.hole_radius_frac)) * ext
        bright = rng.random() < 0.3
        k = rng.uniform(1.1, 1.4) if bright else rng.uniform(0.3, 0.7)
        tint = np.array([-8, 0, 10]) * rng.uniform(0, 1)          # slight blue shift
        inner = np.clip(colour * k + tint, 0, 255)
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.hypot(xx - cen[0], yy - cen[1])
        disc = np.clip(1.0 - (dist - r_h) / 1.5, 0, 1)
        grad = 1.0 + 0.25 * np.clip((yy - cen[1]) / max(r_h, 1), -1, 1)   # inner shading
        fill = np.clip(inner[None, None, :] * grad[..., None], 0, 255)
        out = _blend(base, fill, disc)
        rim = np.clip(1.0 - np.abs(dist - r_h - 1.5) / 2.0, 0, 1) * 0.5
        out = _blend(out, np.clip(colour * 1.18, 0, 255) * np.ones_like(out, dtype=np.float32), rim)
        return out, {"radius": r_h, "interior_gain": float(k), "bright_interior": bool(bright)}
    if kind in ("rotate", "shift"):
        disc = _disc_alpha(img.shape, cen, ext * 1.1)
        if kind == "rotate":
            th = float(rng.choice([-1, 1]) * rng.uniform(*sy.rotate_deg))
            M = cv2.getRotationMatrix2D((float(cen[0]), float(cen[1])), th, 1.0)
            params = {"theta_deg": th}
        else:
            ang = rng.uniform(0, 2 * np.pi)
            d = float(rng.uniform(*sy.shift_px))
            M = np.float32([[1, 0, d * np.cos(ang)], [0, 1, d * np.sin(ang)]])
            params = {"shift_px": d}
        moved = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return _blend(img, moved, disc), params
    if kind == "brightness_contrast":
        a, b = float(rng.uniform(0.8, 1.25)), float(rng.uniform(-25, 25))
        return np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8), {"alpha": a, "beta": b}
    if kind == "blur":
        s = float(rng.uniform(1.5, 3.0))
        return cv2.GaussianBlur(img, (0, 0), s), {"sigma": s}
    if kind == "noise":
        s = float(rng.uniform(3, 8))
        return np.clip(img.astype(np.float32) + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8), {"sigma": s}
    if kind == "jpeg":
        q = int(rng.uniform(30, 60))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED), {"quality": q}
    raise ValueError(kind)


def background_pool(lab: np.ndarray, margin_px: int = 100):
    """Pixel coordinates of photo background (outside all parts, away from them) for 'texture_swap'."""
    free = cv2.erode((lab == 0).astype(np.uint8), np.ones((2 * margin_px + 1, 2 * margin_px + 1), np.uint8))
    ys, xs = np.nonzero(free[::8, ::8])
    return np.stack([xs * 8, ys * 8], 1)


def placements(cd, fname, cfg, seed):
    """Where each part really sits in the INTACT photo: global offset + the unedited M3 best local shift."""
    from cadcheck.evidence.structure import run_structure
    from .common import global_transforms, primary_mode
    rgb = cd.image(fname)
    tf = global_transforms(cd, fname, cfg)[primary_mode(cfg)][0]
    offs, place = {}, {}
    for pid, ctx in cd.ctxs.items():
        offs[pid] = tf.offset_at(*ctx.part.centroid)
        if ctx.surface is not None:
            r = run_structure(ctx, ctx.crop(rgb), offs[pid], cfg, seed)
            place[pid] = (offs[pid][0] + r.shift[0], offs[pid][1] + r.shift[1])
    return offs, place


def generate(cd, fname, cfg, place_by_part: dict, rgb_full: np.ndarray, part_ids=None):
    """Yield SynthSample for every (part, edit, rep). Fully determined by cfg.synth.seed."""
    bg_xy = background_pool(cd.lab)
    for pid, ctx in cd.ctxs.items():
        if ctx.surface is None or (part_ids and pid not in part_ids):
            continue
        ref_w = ctx.crop(rgb_full)
        for ei, kind in enumerate(ALL_EDITS):
            for rep in range(1 if kind == "none" else cfg.synth.reps):   # 'none' is deterministic
                rng = np.random.default_rng([cfg.synth.seed, pid, ei, rep])
                img, params = apply_edit(kind, ref_w, ctx, place_by_part[pid], rgb_full, bg_xy, rng, cfg)
                klass = klass_of(kind)
                if kind == "scribble_dense" and params.get("coverage", 1.0) < 0.80:
                    klass = "ambiguous"            # could not reach dense coverage: do not count as 'absent'
                yield SynthSample(pid, kind, rep, klass, kind in CONTENT_CHANGED, img, ref_w, params)
