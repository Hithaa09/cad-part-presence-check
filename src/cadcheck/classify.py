"""Combined classifier: the rule table of D43-D45 as ONE pure function of an evidence record.

Contains no label, filename, part name or expected outcome. Thresholds come from config (a-priori constants in
default.toml, calibrated values in thresholds.toml produced from the synthetic set + BG_00 only).
"""
from __future__ import annotations

import math

PRESENT, ABSENT, UNCERTAIN, NOT_VISIBLE = "PRESENT", "ABSENT", "UNCERTAIN", "NOT VISIBLE IN THIS VIEW"

# direction in which each cue ARGUES AGAINST PRESENCE: "low" = value <= threshold, "high" = value >= threshold
AGAINST = {"dL": "low", "log_grad_ratio": "low", "dark_frac": "high", "hist_dist": "high", "dChroma": "high"}
ANOMALY = ("hist_dist", "dChroma")
REPLACE = ("dL", "log_grad_ratio", "dark_frac")


def _fin(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def fired(cues: dict, thr: dict, names) -> list:
    out = []
    for n in names:
        v, t = cues.get(n), thr.get(n)
        if not (_fin(v) and _fin(t)):
            continue
        if (AGAINST[n] == "low" and v <= t) or (AGAINST[n] == "high" and v >= t):
            out.append(n)
    return out


def gates(ev: dict, cfg) -> list:
    d, g = cfg.decide, []
    if ev.get("surface") is False:
        g.append("NO_SURFACE_REFERENCE")
    if ev.get("m2_reason") in ("CORE_TOO_SMALL", "ANNULUS_TOO_SMALL"):
        g.append("TINY_ROI")
    if ev.get("align_boundary") or (_fin(ev.get("align_prom")) and ev["align_prom"] < cfg.thr.align_prom_min):
        g.append("WEAK_ALIGNMENT")
    if _fin(ev.get("inhom")) and ev["inhom"] > cfg.thr.inhom_max:
        g.append("ANNULUS_INHOMOGENEOUS")
    if _fin(ev.get("sat")) and ev["sat"] > d.sat_max_frac:
        g.append("SATURATED")
    # D31: a part with a surface reference but no usable null distribution has no M3 evidence at all
    if ev.get("surface") and not _fin(ev.get("p")):
        g.append("NULL_UNAVAILABLE")
    return g


def decide(ev: dict, path: str, cfg) -> dict:
    """ev keys: visible, surface, m2_reason, align_boundary, align_prom, inhom, sat, cues (M2 dict), p (M3 null p),
    shift_norm, r_win, hist_change (reference path), theta, gain (reference path pose).
    Returns {status, reasons, flags, trace, sets}."""
    d = cfg.decide
    thr = {**vars(cfg.thr), "pres": vars(cfg.thr.pres), "abs": vars(cfg.thr.abs)}
    trace, flags = [], []
    if not ev.get("visible", True):
        return {"status": NOT_VISIBLE, "reasons": ["NO_SOLID_MASK_REGION"], "flags": [], "trace": ["rule 0"], "sets": {}}
    gs = gates(ev, cfg)
    if gs:
        return {"status": UNCERTAIN, "reasons": gs, "flags": [], "trace": ["rule 1: gates " + ",".join(gs)], "sets": {}}

    cues = ev["cues"]
    K = fired(cues, thr["pres"], AGAINST)
    A = [c for c in K if c in ANOMALY]
    R = fired(cues, thr["abs"], REPLACE)
    p = ev.get("p")
    support = _fin(p) and p <= d.gate_p
    edge = _fin(ev.get("shift_norm")) and ev["shift_norm"] >= d.window_edge_frac * ev["r_win"]
    sets = {"M3": "SUPPORT" if support else "NONE", "K": K, "A": A, "R": R, "window_edge": bool(edge)}
    if edge and support:
        flags.append("WINDOW_EDGE")

    def out(status, reasons, rule):
        return {"status": status, "reasons": reasons, "flags": flags, "trace": trace + [rule], "sets": sets}

    if path == "reference":
        hc = ev.get("hist_change")
        changed = _fin(hc) and hc >= thr["hist_change"]
        sets["M1"] = "CHANGED" if changed else "UNCHANGED"
        if not changed:
            if (not support) and R:
                return out(UNCERTAIN, ["M1_UNCHANGED_BUT_M2_M3_SURFACE_LIKE"] + R, "ref rule 3")
            th, gn = ev.get("theta"), ev.get("gain")
            if _fin(th) and _fin(gn) and abs(th) >= d.theta_min_deg and gn >= thr["pose_gain"]:
                flags.append("ORIENTATION_CHANGED")
            return out(PRESENT, ["UNCHANGED_VS_REFERENCE"], "ref rule 2")
        if support:
            return out(UNCERTAIN, ["M1_CHANGED_M3_SUPPORT"] + K, "ref rule 4")
        if A:
            return out(ABSENT, ["OVERWRITTEN"] + A, "ref rule 5")
        if R:
            return out(ABSENT, ["REPLACED_BY_SURFACE"] + R, "ref rule 6")
        return out(UNCERTAIN, ["CHANGED_NO_STRUCTURE_INCONCLUSIVE"], "ref rule 7")

    # no-reference path: M2 + M3 only
    if support:
        if K:
            return out(UNCERTAIN, ["M3_SUPPORT_CONTRADICTED_BY"] + K, "rule 4")
        if edge:
            return out(UNCERTAIN, ["WINDOW_EDGE"], "rule 3")
        return out(PRESENT, ["STRUCTURE_SUPPORTED_NO_CONTRADICTION"], "rule 2")
    if A:
        return out(UNCERTAIN, ["ANOMALOUS_APPEARANCE"] + A, "rule 5")
    if R:
        return out(ABSENT, ["NO_STRUCTURE_SURFACE_LIKE"] + R, "rule 6")
    return out(UNCERTAIN, ["NO_STRUCTURE_APPEARANCE_INCONCLUSIVE"], "rule 7")
