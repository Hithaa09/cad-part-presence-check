"""(c) Output images: four-colour highlighted photo and side-by-side (photo | CAD/mask), per case, image and path (D51).

    python -m cadeval.output_images --data ~/Downloads/AI_sample_CAD --out outputs/images

Uses the frozen classifier; the overlay-confidence rule is declared in DECISIONS.md D51. Ground truth is NOT used here.
"""
from __future__ import annotations

import argparse
import logging
import textwrap
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from cadcheck.classify import ABSENT, NOT_VISIBLE, PRESENT, UNCERTAIN
from cadcheck.config import load_config
from cadcheck.dataset import infer_reference
from cadcheck.evidence.structure import run_structure
from cadcheck.pipeline import analyze

from .common import global_transforms, load_cases, primary_mode
from .evaluate import PATH_NAME, PKEY, frozen_hash

log = logging.getLogger("cadeval.images")
COL = {PRESENT: (42, 157, 74), ABSENT: (217, 54, 54), UNCERTAIN: (232, 185, 0), NOT_VISIBLE: (140, 140, 140)}
LET = {PRESENT: "P", ABSENT: "A", UNCERTAIN: "U", NOT_VISIBLE: "N"}


def _hex(c):
    return "#%02x%02x%02x" % c


def _fill(img, mask, colour, alpha):
    img[mask] = (img[mask].astype(np.float32) * (1 - alpha) + np.array(colour, np.float32) * alpha).astype(np.uint8)


def _placement(cd, ctx, rgb_w, off, cfg, seed):
    r = run_structure(ctx, rgb_w, off, cfg, seed)
    ok = ctx.surface is not None and r.gate == "ACCEPTED"
    return ok, (r.shift if ok else (0.0, 0.0))


def render(cd, cfg, fname, path, recs, tf, ref_rgb, ref_tf, out: Path, mode: str, run_label: str, role: str = ""):
    rgb = cd.image(fname)
    seed = cfg.synth.seed
    image_ok = (not tf.at_boundary) and tf.prominence >= cfg.thr.align_prom_min
    photo = rgb.copy()
    overlay = rgb.copy()
    cad = cv2.cvtColor(cv2.imread(str(cd.case.cad_path)), cv2.COLOR_BGR2RGB)
    cad = (cad.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)            # pale CAD render under the colours
    drawn, dashed, not_drawn, status_of, rot = [], [], [], {}, set()
    lines, dlines = [], []                                                        # solid (verified) / dashed (expected location)
    for r in recs:
        dec = r[PKEY[path]] or r["noref"]          # NOT VISIBLE parts carry only the (path-independent) no-reference record
        pid = r["id"]
        st = dec["status"]
        status_of[pid] = st
        if "ORIENTATION_CHANGED" in dec["flags"]:
            rot.add(pid)
        if pid not in cd.ctxs:
            continue
        ctx, part = cd.ctxs[pid], cd.part(pid)
        # CAD panel: exact geometry at mask coordinates
        full = np.zeros(cd.lab.shape, bool)
        x0, y0, x1, y1 = part.bbox
        full[y0:y1, x0:x1] = part.solid[: y1 - y0, : x1 - x0] if part.solid.shape[0] >= y1 - y0 else False
        big = part.area > 0.25 * sum(q.area for q in cd.parts if q.visible)
        _fill(cad, full, COL[st], 0.30 if big else 0.70)
        # photo panel: only where placement is verified (D51)
        off = tf.offset_at(*part.centroid)
        if path == "reference":
            roff = ref_tf.offset_at(*part.centroid)
            ok, sh = _placement(cd, ctx, ctx.crop(ref_rgb), roff, cfg, seed)
        else:
            ev = r["evidence"]
            ok = ctx.surface is not None and ev.get("m3_gate") == "ACCEPTED"
            sh = ev.get("m3_shift", (0.0, 0.0)) if ok else (0.0, 0.0)
        if image_ok and ok:
            dx, dy = off[0] + sh[0], off[1] + sh[1]
            M = np.float32([[1, 0, round(dx)], [0, 1, round(dy)]])
            m = cv2.warpAffine(full.astype(np.uint8), M, (full.shape[1], full.shape[0]), flags=cv2.INTER_NEAREST) > 0
            _fill(photo, m, COL[st], 0.20)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            lines.append((cs, COL[st], pid, st, (float(np.nonzero(m)[1].mean()), float(np.nonzero(m)[0].mean()))))
            drawn.append(pid)
        elif image_ok and st in (ABSENT, PRESENT):
            # expected location from the global alignment only; not verified per part (D52)
            M = np.float32([[1, 0, round(off[0])], [0, 1, round(off[1])]])
            m = cv2.warpAffine(full.astype(np.uint8), M, (full.shape[1], full.shape[0]), flags=cv2.INTER_NEAREST) > 0
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            dlines.append((cs, COL[st], pid, st, (float(np.nonzero(m)[1].mean()), float(np.nonzero(m)[0].mean()))))
            dashed.append(pid)
        else:
            not_drawn.append(pid)
    for cs, c, *_ in lines:
        cv2.drawContours(photo, cs, -1, c, 5)
    invisible = [r["id"] for r in recs if r["id"] not in cd.ctxs]
    counts = {k: sum(v == k for v in status_of.values()) for k in (PRESENT, ABSENT, UNCERTAIN, NOT_VISIBLE)}
    tag = f"{cd.key} / {fname}  -  {PATH_NAME[path]}  -  alignment {mode}  -  " + (
        "TUNING SOURCE (intact photo, used for calibration; not a test)" if role.startswith("tuning") else "HELD-OUT test image (exposed, see README)")
    cap = (f"{PRESENT}: {counts[PRESENT]}   {ABSENT}: {counts[ABSENT]}   {UNCERTAIN}: {counts[UNCERTAIN]}   {NOT_VISIBLE}: {counts[NOT_VISIBLE]}"
           f"   |   {run_label}")
    conf = (f"global alignment confidence: prominence {tf.prominence:.2f} (limit {cfg.thr.align_prom_min:.2f}), "
            f"search-boundary hit: {'yes' if tf.at_boundary else 'no'} -> {'confident' if image_ok else 'NOT confident'}")
    cap += "   |   " + conf
    note = ("Solid outline = verified per-part match. Dashed outline* = expected location from the global alignment, not verified (ABSENT parts and PRESENT parts without a verified match)."
            if image_ok else "Global alignment NOT confident for this image: nothing is drawn on the photo.")
    if dashed:
        note += f"  Dashed ids: {sorted(dashed)}."
    if not_drawn:
        note += f"  Not drawn at all (UNCERTAIN, placement not verified): ids {sorted(not_drawn)}."
    if invisible:
        note += f"  {NOT_VISIBLE} (no solid mask region): ids {sorted(invisible)}."
    if rot:
        note += f"  ↻ = ORIENTATION_CHANGED flag (ids {sorted(rot)}; flag only, no angle)."

    def _dodge(pts_by_id, gap):
        placed, out_pts = [], {}
        for pid, (x, y) in sorted(pts_by_id.items(), key=lambda kv: (kv[1][1], kv[1][0])):
            yy = y
            while any(abs(x - px) < gap * 1.6 and abs(yy - py) < gap for px, py in placed):
                yy += gap
            placed.append((x, yy)); out_pts[pid] = (x, yy)
        return out_pts

    def label(ax, pts_by_id, scale=1.0):
        pts_by_id = _dodge(pts_by_id, 34 * scale * photo.shape[1] / 2000)
        for pid, (x, y) in pts_by_id.items():
            ax.text(x, y, f"{pid}·{LET[status_of[pid]]}" + ("*" if pid in dashed_ids else "") + (" ↻" if pid in rot else ""), color="white", fontsize=7 * scale, ha="center", va="center",
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc=_hex(COL[status_of[pid]]), ec="white", lw=0.6, alpha=0.95))

    dashed_ids = set(dashed)
    pho_lab = {pid: c for cs, col, pid, st, c in lines + dlines}

    def dash(ax):
        for cs, col, *_ in dlines:
            for c in cs:
                xy = c[:, 0, :]
                xy = np.vstack([xy, xy[:1]])
                ax.plot(xy[:, 0], xy[:, 1], color="white", lw=3.8, solid_capstyle="round")
                ax.plot(xy[:, 0], xy[:, 1], color=_hex(col), lw=2.8, ls=(0, (4, 2.5)))
    cad_lab = {pid: (cd.part(pid).centroid) for pid in cd.ctxs}
    from matplotlib.lines import Line2D
    legend = [plt.Rectangle((0, 0), 1, 1, fc=_hex(COL[k])) for k in (PRESENT, ABSENT, UNCERTAIN, NOT_VISIBLE)]
    legend.append(Line2D([0], [0], color="#333333", lw=2.4, ls=(0, (4, 2.5))))
    names = [f"{k}  ({LET[k]})" for k in (PRESENT, ABSENT, UNCERTAIN, NOT_VISIBLE)]
    names.append("dashed* = expected location (global alignment), not verified")
    stem = f"{cd.key}_{Path(fname).stem}_{path}"
    out.mkdir(parents=True, exist_ok=True)
    # --- four-colour highlighted photo ---
    fig, ax = plt.subplots(figsize=(11, 11 * photo.shape[0] / photo.shape[1] + 1.4))
    ax.imshow(photo); ax.axis("off"); dash(ax); label(ax, pho_lab, 1.0)
    ax.set_title(tag, fontsize=10, loc="left")
    fig.legend(legend, names, loc="lower center", bbox_to_anchor=(0.5, 0.085), ncol=3, fontsize=8, handlelength=3.4)
    fig.text(0.01, 0.052, textwrap.fill(cap, 190), fontsize=7, color="#444"); fig.text(0.01, 0.012, textwrap.fill(note, 170), fontsize=6.5, color="#444")
    fig.subplots_adjust(bottom=0.17, top=0.95, left=0.01, right=0.99)
    fig.savefig(out / f"fourcolour_{stem}.png", dpi=110, facecolor="white"); plt.close(fig)
    # --- side by side: photo | CAD ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 18 / 2 * photo.shape[0] / photo.shape[1] + 1.6))
    axes[0].imshow(photo); axes[0].axis("off"); dash(axes[0]); label(axes[0], pho_lab, 0.9)
    axes[0].set_title(f"REAL PHOTO ({fname}) - solid outline = verified match; dashed* = expected location, not verified", fontsize=9, loc="left")
    axes[1].imshow(cad); axes[1].axis("off"); label(axes[1], cad_lab, 0.9)
    axes[1].set_title("CAD render, parts coloured by decision (exact geometry)", fontsize=9, loc="left")
    fig.suptitle(tag, fontsize=11, x=0.01, ha="left")
    fig.legend(legend, names, loc="lower center", bbox_to_anchor=(0.5, 0.085), ncol=3, fontsize=8, handlelength=3.4)
    fig.text(0.01, 0.056, textwrap.fill(cap, 300), fontsize=7, color="#444"); fig.text(0.01, 0.008, textwrap.fill(note, 250), fontsize=6.5, color="#444")
    fig.subplots_adjust(bottom=0.17, top=0.92, left=0.01, right=0.99, wspace=0.02)
    fig.savefig(out / f"sidebyside_{stem}.png", dpi=100, facecolor="white"); plt.close(fig)
    return {"image": stem, "drawn": sorted(drawn), "dashed": sorted(dashed), "not_drawn": sorted(not_drawn), "invisible": sorted(invisible), "image_ok": image_ok}


def run(data: Path, out: Path, cfg_path=None):
    cfg = load_config(cfg_path)
    cases = load_cases(data, cfg, Path(__file__).resolve().parents[2] / "eval" / "ground_truth.json")
    mode = primary_mode(cfg)
    run_label = f"classifier config {frozen_hash()}"
    summary = []
    for cd in cases:
        tfs = {f: global_transforms(cd, f, cfg)[mode][0] for f, _ in cd.images}
        ref_path, _, _ = infer_reference(cd.case)
        ref_name = ref_path.name if ref_path else None
        ref = (cd.image(ref_name), tfs[ref_name]) if ref_name in tfs else None
        for fname, role in cd.images:
            use_ref = ref if (ref and fname != ref_name) else None
            recs = analyze(cd.parts, cd.ctxs, cd.image(fname), tfs[fname], cfg, cfg.synth.seed, use_ref)
            for path in ("noref", "reference"):
                if path == "reference" and use_ref is None:
                    continue
                s = render(cd, cfg, fname, path, recs, tfs[fname], use_ref[0] if use_ref else None, use_ref[1] if use_ref else None, out, mode, run_label, role)
                log.info("%s", s)
                summary.append(s)
    lines = ["# Output images (D51)\n", "| image | solid (verified) | dashed (expected location) | not drawn (UNCERTAIN, unverified) | NOT VISIBLE | global alignment confident |", "|---|---|---|---|---|---|"]
    lines += [f"| {s['image']} | {s['drawn']} | {s['dashed']} | {s['not_drawn']} | {s['invisible']} | {s['image_ok']} |" for s in summary]
    (out / "README.md").write_text("\n".join(lines))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "Downloads" / "AI_sample_CAD"))
    ap.add_argument("--out", default="outputs/images")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(Path(a.data), Path(a.out))


if __name__ == "__main__":
    main()
