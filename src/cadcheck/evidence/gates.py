"""Quality gates that decide whether M2 evidence is usable at all (D42, D43). No labels are produced here."""
from __future__ import annotations

import cv2
import numpy as np

from .surface import appearance_masks


def annulus_inhomogeneity(ctx, rgb_w: np.ndarray, offset, cfg) -> float:
    """Share of annulus pixels clearly unlike the annulus median colour (spans another object/surface => large)."""
    core, ann, reason = appearance_masks(ctx, offset, cfg)
    if ann is None or ann.sum() < 10:
        return float("nan")
    d = cfg.decide
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb_w, (0, 0), d.inhom_sigma_px).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    px = lab[ann]
    med = np.median(px, axis=0)
    return float(np.mean(np.linalg.norm(px - med, axis=1) > d.dE_inhom))


def saturation_fraction(ctx, rgb_w: np.ndarray, offset, cfg) -> float:
    """Share of core pixels with every channel clipped (>= sat_level)."""
    core, ann, reason = appearance_masks(ctx, offset, cfg)
    if core is None or core.sum() == 0:
        return float("nan")
    return float(np.mean((rgb_w[core] >= cfg.decide.sat_level).all(axis=1)))
