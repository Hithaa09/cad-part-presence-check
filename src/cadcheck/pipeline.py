"""Per-image analysis: evidence from M1/M2/M3 + gates + pose, then the rule table (classify.decide).

Never reads labels, filenames or part names. The reference path runs only if a reference photograph is supplied.
"""
from __future__ import annotations

import math

import numpy as np

from .classify import decide
from .evidence.change import change_cues
from .evidence.gates import annulus_inhomogeneity, saturation_fraction
from .evidence.pose import estimate_rotation
from .evidence.structure import run_structure
from .evidence.surface import CUE_DIRECTION, appearance_cues

NAN = float("nan")


def build_evidence(ctx, rgb, tf, cfg, seed, ref=None) -> dict:
    """All evidence for one visible part on one image. `ref` = (reference_rgb, reference_transform) or None."""
    off = tf.offset_at(*ctx.part.centroid)
    w = ctx.crop(rgb)
    cues = appearance_cues(ctx, w, off, cfg)
    ev = {"visible": True, "surface": ctx.surface is not None, "m2_reason": cues["reason"], "cues": cues,
          "align_boundary": bool(tf.at_boundary), "align_prom": float(tf.prominence), "offset": off,
          "r_win": ctx.r_win, "inhom": annulus_inhomogeneity(ctx, w, off, cfg), "sat": saturation_fraction(ctx, w, off, cfg),
          "p": NAN, "S_ori": NAN, "z": NAN, "shift_norm": NAN, "m3_gate": "", "hist_change": NAN, "theta": NAN, "gain": NAN}
    if ctx.surface is not None:
        r = run_structure(ctx, w, off, cfg, seed)
        v = r.variants["ori"]
        ev.update(p=v["p"], S_ori=v["S"], z=v["z"], shift_norm=float(np.hypot(*r.shift)), m3_gate=r.gate, m3_shift=r.shift)
    if ref is not None:
        ref_rgb, ref_tf = ref
        roff = ref_tf.offset_at(*ctx.part.centroid)
        rw = ctx.crop(ref_rgb)
        c = change_cues(ctx, w, rw, roff, cfg)
        ev.update({"m1": c, "hist_change": c["hist_change"]})
        pose = estimate_rotation(ctx, w, rw, roff, cfg)
        ev.update(theta=pose["theta"], gain=pose["gain"], ncc0=pose["ncc0"])
    return ev


def analyze(parts, ctxs: dict, rgb, tf, cfg, seed, ref=None) -> list:
    """One record per part (visible or not): evidence + the decision of each applicable path."""
    out = []
    for part in parts:
        rec = {"id": part.id, "name": part.name}
        if part.id not in ctxs:
            ev = {"visible": False}
            rec.update(evidence=ev, noref=decide(ev, "noref", cfg), ref=None)
        else:
            ev = build_evidence(ctxs[part.id], rgb, tf, cfg, seed, ref)
            rec.update(evidence=ev, noref=decide(ev, "noref", cfg),
                       ref=decide(ev, "reference", cfg) if ref is not None else None)
        out.append(rec)
    return out
