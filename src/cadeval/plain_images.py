"""Plain-language output images (option B, D54): the same frozen decisions, drawn so a reader who has not seen the README can follow them.

Differences from `output_images.render` (D51/D52, left unchanged so `run_all` still reproduces the old images):
  * UNCERTAIN parts are also drawn, as dashed yellow outlines at their expected location (never solid unless the part's own match is verified);
    the large housing parts are not outlined (they would cover the whole object).
  * Plain titles, legend and summary lines; no configuration hash or module names on the image.
  * A list of the parts per status, with part names for ABSENT parts.
Nothing here changes a decision: status, reasons and flags come from `cadcheck.pipeline.analyze` exactly as before. Ground truth is NOT used.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from cadcheck.classify import ABSENT, NOT_VISIBLE, PRESENT, UNCERTAIN

from .evaluate import PKEY
from .output_images import COL, _fill, _hex, _placement

STATUS_HELP = {
    PRESENT: "PRESENT = found where the CAD says it should be",
    ABSENT: "ABSENT = not visibly present at the expected place",
    UNCERTAIN: "UNCERTAIN = the code could not decide (not a claim that the part is missing)",
}
PRESENT_REFERENCE_HELP = "PRESENT = looks the same as in the intact reference photo (and a part is there)"


def _ids(ids):
    return ", ".join(str(i) for i in sorted(ids)) if ids else "none"


def render_plain(cd, cfg, fname, path, recs, tf, ref_rgb, ref_tf, out: Path, label: str | None = None,
                 method: str = "", note: str = "", stem_base: str | None = None) -> dict:
    """Draw one photo for one path. Returns a small summary dict (ids per status, how each part is drawn)."""
    label = label or fname
    rgb = cd.image(fname)
    seed = cfg.synth.seed
    image_ok = (not tf.at_boundary) and tf.prominence >= cfg.thr.align_prom_min
    photo = rgb.copy()
    cad = cv2.cvtColor(cv2.imread(str(cd.case.cad_path)), cv2.COLOR_BGR2RGB)
    cad = (cad.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
    total_vis = sum(q.area for q in cd.parts if q.visible)
    solid, dashed, status_of, rot, names = [], [], {}, set(), {}
    drawn, dashed_ids, housing = [], [], []
    for r in recs:
        dec = r[PKEY[path]] or r["noref"]
        pid, st = r["id"], dec["status"]
        status_of[pid], names[pid] = st, r["name"]
        if "ORIENTATION_CHANGED" in dec["flags"]:
            rot.add(pid)
        if pid not in cd.ctxs:
            continue
        ctx, part = cd.ctxs[pid], cd.part(pid)
        full = np.zeros(cd.lab.shape, bool)
        x0, y0, x1, y1 = part.bbox
        full[y0:y1, x0:x1] = part.solid[: y1 - y0, : x1 - x0] if part.solid.shape[0] >= y1 - y0 else False
        big = part.area > 0.25 * total_vis
        if big:
            housing.append(pid)                 # large housing part: no tint, no outline (would cover the whole object)
        else:
            _fill(cad, full, COL[st], 0.70)
        off = tf.offset_at(*part.centroid)
        if path == "reference":
            ok, sh = _placement(cd, ctx, ctx.crop(ref_rgb), ref_tf.offset_at(*part.centroid), cfg, seed)
        else:
            ev = r["evidence"]
            ok = ctx.surface is not None and ev.get("m3_gate") == "ACCEPTED"
            sh = ev.get("m3_shift", (0.0, 0.0)) if ok else (0.0, 0.0)
        if big or not image_ok:
            continue
        verified = ok
        dx, dy = (off[0] + sh[0], off[1] + sh[1]) if verified else (off[0], off[1])
        M = np.float32([[1, 0, round(dx)], [0, 1, round(dy)]])
        m = cv2.warpAffine(full.astype(np.uint8), M, (full.shape[1], full.shape[0]), flags=cv2.INTER_NEAREST) > 0
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not len(cs) or not m.any():
            continue
        c = (float(np.nonzero(m)[1].mean()), float(np.nonzero(m)[0].mean()))
        if verified:
            _fill(photo, m, COL[st], 0.20)
            solid.append((cs, COL[st], pid, c))
            drawn.append(pid)
        else:
            dashed.append((cs, COL[st], pid, c))
            dashed_ids.append(pid)
    for cs, col, *_ in solid:
        cv2.drawContours(photo, cs, -1, col, 5)

    by = {k: [p for p, s in status_of.items() if s == k] for k in (PRESENT, ABSENT, UNCERTAIN, NOT_VISIBLE)}

    def dodge(pts, gap):
        placed, res = [], {}
        for pid, (x, y) in sorted(pts.items(), key=lambda kv: (kv[1][1], kv[1][0])):
            yy = y
            while any(abs(x - px) < gap * 1.7 and abs(yy - py) < gap for px, py in placed):
                yy += gap
            placed.append((x, yy)); res[pid] = (x, yy)
        return res

    def label_pts(ax, pts):
        for pid, (x, y) in dodge(pts, 105 * photo.shape[1] / 4000).items():
            ax.text(x, y, f"{pid}" + (" ↻" if pid in rot else ""), color="white", fontsize=10.5, ha="center", va="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc=_hex(COL[status_of[pid]]), ec="white", lw=0.8, alpha=0.96))

    def draw_dashed(ax):
        for cs, col, *_ in dashed:
            for c in cs:
                xy = np.vstack([c[:, 0, :], c[:1, 0, :]])
                ax.plot(xy[:, 0], xy[:, 1], color="white", lw=4.2, solid_capstyle="round")
                ax.plot(xy[:, 0], xy[:, 1], color=_hex(col), lw=3.0, ls=(0, (4, 2.5)))

    photo_pts = {pid: c for _, _, pid, c in solid + dashed}
    cad_pts = {pid: cd.part(pid).centroid for pid in cd.ctxs if pid not in housing}

    # ---------------- text
    head = f"Real photo vs CAD model: which parts are present?   Photo: {label}"
    if method:
        head += f"   |   Method: {method}"
    absent_txt = "; ".join(f"{p} ({names[p]})" for p in sorted(by[ABSENT])) if by[ABSENT] else "none"
    lines = [f"PRESENT ({len(by[PRESENT])}): {_ids(by[PRESENT])}",
             f"ABSENT ({len(by[ABSENT])}): {absent_txt}",
             f"UNCERTAIN ({len(by[UNCERTAIN])}): {_ids(by[UNCERTAIN])}" + (f"   (large housing part{'s' if len(housing) > 1 else ''} not outlined: {_ids(housing)})" if housing else ""),
             f"NOT VISIBLE IN THIS VIEW ({len(by[NOT_VISIBLE])}): the CAD view has no visible area for these parts, so they cannot be checked or drawn."]
    if rot:
        lines.append(f"↻ = the part looks present but turned compared with the reference photo (parts {_ids(rot)}); a flag only, no angle is measured.")
    if not image_ok:
        lines.append("The overall CAD-to-photo alignment was not confident for this photo, so no outlines are drawn on it.")
    if note:
        lines.append(note)

    legend_items = [plt.Rectangle((0, 0), 1, 1, fc=_hex(COL[k])) for k in (PRESENT, ABSENT, UNCERTAIN)]
    legend_items += [Line2D([0], [0], color="#333333", lw=3), Line2D([0], [0], color="#333333", lw=3, ls=(0, (4, 2.5)))]
    legend_text = [PRESENT_REFERENCE_HELP if path == "reference" else STATUS_HELP[PRESENT], STATUS_HELP[ABSENT], STATUS_HELP[UNCERTAIN],
                   "solid outline = this part's own location was checked in the photo",
                   "dashed outline = expected place from the overall alignment, not checked for this part"]

    stem = f"{stem_base or Path(label).stem}_{path}"
    out.mkdir(parents=True, exist_ok=True)
    asp = photo.shape[0] / photo.shape[1]

    # ---------------- side by side: photo | CAD
    W = 18.0
    ph = W / 2 * asp
    wl = [textwrap.fill(ln, 190) for ln in lines]
    nl = sum(1 + w.count("\n") for w in wl)
    txt_h = 1.45 + 0.30 * nl
    H = ph + 0.8 + txt_h
    fig = plt.figure(figsize=(W, H))
    ax1 = fig.add_axes([0.01, txt_h / H, 0.485, ph / H]); ax2 = fig.add_axes([0.505, txt_h / H, 0.485, ph / H])
    ax1.imshow(photo); ax1.axis("off"); draw_dashed(ax1); label_pts(ax1, photo_pts)
    ax1.set_title("REAL PHOTO with the code's result", fontsize=13, loc="left")
    ax2.imshow(cad); ax2.axis("off"); label_pts(ax2, cad_pts)
    ax2.set_title("CAD model, parts coloured by the same result", fontsize=13, loc="left")
    fig.text(0.01, 1 - 0.30 / H, head, fontsize=14, va="top", fontweight="bold")
    fig.legend(legend_items, legend_text, loc="upper left", bbox_to_anchor=(0.01, txt_h / H - 0.05 / H), ncol=2, fontsize=11.5, handlelength=3.2, frameon=False)
    y = txt_h / H - 1.08 / H
    for w in wl:
        fig.text(0.01, y, w, fontsize=11.5, va="top")
        y -= (0.30 * (1 + w.count("\n"))) / H
    fig.savefig(out / f"{stem}_sidebyside.png", dpi=100, facecolor="white"); plt.close(fig)

    # ---------------- photo only
    wl = [textwrap.fill(ln, 118) for ln in lines]
    nl = sum(1 + w.count("\n") for w in wl)
    tb = 1.75 + 0.25 * nl
    fh = 11 * asp + 0.8 + tb
    fig = plt.figure(figsize=(11, fh))
    ax = fig.add_axes([0.01, tb / fh, 0.98, 11 * asp / fh])
    ax.imshow(photo); ax.axis("off"); draw_dashed(ax); label_pts(ax, photo_pts)
    fig.text(0.01, 1 - 0.20 / fh, textwrap.fill(head, 88), fontsize=11.5, va="top", fontweight="bold")
    fig.legend(legend_items, legend_text, loc="upper left", bbox_to_anchor=(0.01, tb / fh - 0.03 / fh), ncol=1, fontsize=9.5, handlelength=3.0, frameon=False)
    y = tb / fh - 1.28 / fh
    for w in wl:
        fig.text(0.01, y, w, fontsize=9.5, va="top")
        y -= (0.25 * (1 + w.count("\n"))) / fh
    fig.savefig(out / f"{stem}_photo.png", dpi=100, facecolor="white"); plt.close(fig)

    return {"image": stem, "present": sorted(by[PRESENT]), "absent": sorted(by[ABSENT]), "uncertain": sorted(by[UNCERTAIN]),
            "not_visible": sorted(by[NOT_VISIBLE]), "solid": sorted(drawn), "dashed": sorted(dashed_ids), "housing": sorted(housing), "image_ok": image_ok}
