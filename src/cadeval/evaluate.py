"""Phase 3b evaluation: run the frozen classifier, join evaluation-only labels, write every table and diagnostic.

    python -m cadeval.evaluate --data ~/Downloads/AI_sample_CAD --out outputs/classifier [--tuning-only]

--tuning-only opens ONLY the tuning-source image (BG_00): used to debug the harness without touching held-out data.
The first full run also snapshots outputs/heldout_first_run/ together with a hash of the frozen configuration; later
runs compare the hash and label every number "EXPOSED TO HELD-OUT" if anything changed (user rule, D45/D46).
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shutil
import stat
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from cadcheck.classify import AGAINST, ABSENT, NOT_VISIBLE, PRESENT, UNCERTAIN
from cadcheck.config import load_config
from cadcheck.dataset import infer_reference
from cadcheck.evidence.relative import type_key
from cadcheck.evidence.surface import appearance_masks
from cadcheck.pipeline import analyze

from .common import BLUE, GREY, INK, INK2, ORANGE, expected_label, global_transforms, load_cases, md_table, write_csv
from .figs_module import _outline, _save

log = logging.getLogger("cadeval.evaluate")
ROOT = Path(__file__).resolve().parents[2]
PKEY = {"noref": "noref", "reference": "ref"}
PATH_NAME = {"noref": "no-reference (M2+M3)", "reference": "reference (M1+M2+M3)"}


def frozen_hash() -> str:
    h = hashlib.sha256()
    files = [ROOT / "config" / "default.toml", ROOT / "config" / "thresholds.toml"] + sorted((ROOT / "src" / "cadcheck").rglob("*.py"))
    for f in files:
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:16]


def outcome(expected: str, status: str) -> str:
    if status == NOT_VISIBLE:
        return "not_visible"
    if expected == "ambiguous":
        return "ambiguous_not_scored"
    if status == UNCERTAIN:
        return "uncertain_accepted" if expected == "absent_or_uncertain" else "uncertain"
    if expected == "present":
        return "correct" if status == PRESENT else "false_ABSENT"
    return "correct" if status == ABSENT else "false_PRESENT"       # absent / absent_or_uncertain


def run_images(cd, cfg, seed, mode, only_tuning):
    """Analyse every real image of one case. Reference path only where a reference photo is inferred from content."""
    ref_path, ref_conf, _ = infer_reference(cd.case)
    ref_name = ref_path.name if ref_path else None
    scaled = mode == "scaled"
    from cadcheck.align import estimate_global_transform
    out, tfs = [], {}
    for fname, role in cd.images:
        if only_tuning and not role.startswith("tuning"):
            continue
        rgb = cd.image(fname)
        tfs[fname] = estimate_global_transform(rgb, cd.lab, cfg, scaled)
    ref = (cd.image(ref_name), tfs[ref_name]) if (ref_name and ref_name in tfs) else None
    for fname, role in cd.images:
        if fname not in tfs:
            continue
        use_ref = ref if (ref and fname != ref_name) else None
        recs = analyze(cd.parts, cd.ctxs, cd.image(fname), tfs[fname], cfg, seed, use_ref)
        out.append((fname, role, recs, use_ref is not None))
    return out, ref_name, ref_conf


def flat_rows(cd, fname, role, recs, mode, types):
    rows = []
    for r in recs:
        exp = expected_label(cd, fname, r["id"])
        ev = r["evidence"]
        for path in ("noref", "reference"):
            dec = r[PKEY[path]]
            if dec is None:
                continue
            st = dec["status"]
            rows.append({"set": "tuning_source" if role.startswith("tuning") else "held_out", "case": cd.key, "image": fname,
                         "alignment": mode, "path": path, "id": r["id"], "name": r["name"][:24], "type": types[r["id"]],
                         "expected": exp, "status": st, "outcome": outcome(exp, st), "reasons": ";".join(dec["reasons"]),
                         "flags": ";".join(dec["flags"]), "rule": dec["trace"][-1], "M3": dec["sets"].get("M3", ""),
                         "K": ",".join(dec["sets"].get("K", [])), "R": ",".join(dec["sets"].get("R", [])),
                         "p": ev.get("p"), "S_ori": ev.get("S_ori"), "shift_over_r": (ev.get("shift_norm", np.nan) / ev["r_win"]) if ev.get("visible") and ev.get("r_win") else np.nan,
                         "hist_change": ev.get("hist_change"), "theta": ev.get("theta"), "gain": ev.get("gain"),
                         "inhom": ev.get("inhom"), "sat": ev.get("sat")})
    return rows


def count_table(rows, title):
    out = [f"### {title}\n"]
    for (st, path), grp in sorted({(r["set"], r["path"]): None for r in rows}.items()):
        pass
    sets = sorted({(r["set"], r["path"]) for r in rows})
    for s, path in sets:
        sub = [r for r in rows if r["set"] == s and r["path"] == path]
        tab = []
        for t in sorted({r["type"] for r in sub}) + ["ALL"]:
            g = sub if t == "ALL" else [r for r in sub if r["type"] == t]
            c = lambda k: sum(r["outcome"] == k for r in g)
            correct, fp, fa = c("correct"), c("false_PRESENT"), c("false_ABSENT")
            unc = c("uncertain") + c("uncertain_accepted")
            tab.append({"part type": t, "parts": len(g), "correct": correct, "false-PRESENT": fp, "false-ABSENT": fa,
                        "UNCERTAIN": unc, "decided": correct + fp + fa, "correct/decided": f"{correct}/{correct + fp + fa}",
                        "ambiguous (not scored)": c("ambiguous_not_scored"), "NOT VISIBLE": c("not_visible")})
        out.append(f"**{s} - {PATH_NAME[path]}** (counts, no percentage)\n\n" + md_table(tab, list(tab[0].keys())) + "\n")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------------
def fig_decisions(cd, cfg, fname, path, recs, rgb, ref_rgb, out, mode):
    thr_p, thr_a = vars(cfg.thr.pres), vars(cfg.thr.abs)
    sel = []
    for r in recs:
        dec = r[PKEY[path]]
        if dec is None or not r["evidence"].get("visible") or r["id"] not in cd.ctxs or cd.ctxs[r["id"]].surface is None:
            continue
        o = outcome(expected_label(cd, fname, r["id"]), dec["status"])
        if o != "correct" or dec["flags"] or expected_label(cd, fname, r["id"]) != "present":
            sel.append((r, o))
    if not sel:
        return
    sel = sel[:16]
    ncol = 3 if ref_rgb is not None else 2
    fig, axes = plt.subplots(len(sel), ncol + 1, figsize=(3.0 * ncol + 4.6, 2.5 * len(sel)),
                             gridspec_kw={"width_ratios": [1] * ncol + [1.9]}, squeeze=False)
    for i, (r, o) in enumerate(sel):
        ctx, ev, dec = cd.ctxs[r["id"]], r["evidence"], r[PKEY[path]]
        off = ev["offset"]
        core, ann, _ = appearance_masks(ctx, off, cfg)
        ys, xs = np.nonzero(ctx.solid_w)
        pad = 28
        H, W = ctx.solid_w.shape
        x0, x1 = int(max(xs.min() + off[0] - pad, 0)), int(min(xs.max() + off[0] + pad, W))
        y0, y1 = int(max(ys.min() + off[1] - pad, 0)), int(min(ys.max() + off[1] + pad, H))
        crop = (slice(y0, y1), slice(x0, x1))
        w = ctx.crop(rgb)
        panels = [("photo", w)]
        if ref_rgb is not None:
            panels.append(("reference", ctx.crop(ref_rgb)))
        g = cv2.GaussianBlur(cv2.cvtColor(w, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)
        gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        panels.append(("|grad|", gm))
        for k, (ttl, im) in enumerate(panels):
            ax = axes[i, k]
            ax.imshow(im[crop], cmap=None if im.ndim == 3 else "gray")
            if core is not None:
                _outline(ax, core, "#00b8d9", 1.0, crop); _outline(ax, ann, "#ffd400", 0.7, crop)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(ttl, fontsize=7, color=INK)
        ax = axes[i, ncol]; ax.axis("off")
        exp = expected_label(cd, fname, r["id"])
        cues = ev["cues"]
        lines = [f"part {r['id']}  {r['name'][:26]}", f"expected (eval-only): {exp}",
                 f"STATUS {dec['status']}  [{o}]", "reasons: " + ", ".join(dec["reasons"][:4]),
                 "flags: " + (", ".join(dec["flags"]) or "-"), f"rule: {dec['trace'][-1]}",
                 f"M3 p={ev['p']:.3f}  S={ev['S_ori']:.2f}  |shift|/r={ev['shift_norm'] / ev['r_win']:.2f}  -> {dec['sets'].get('M3', '')}",
                 f"gates: inhom={ev['inhom']:.2f}(max {cfg.thr.inhom_max:.2f}) sat={ev['sat']:.2f} prom={ev['align_prom']:.2f}"]
        for n in AGAINST:
            v = cues.get(n, float("nan"))
            mark = "K" if n in dec["sets"].get("K", []) else " "
            mark += "R" if n in dec["sets"].get("R", []) else " "
            t = thr_a.get(n, thr_p[n]) if n in dec["sets"].get("R", []) else thr_p[n]
            lines.append(f"  [{mark}] {n:14s} {v:+7.2f}  ({'<=' if AGAINST[n] == 'low' else '>='} {thr_p[n]:+.2f})")
        if path == "reference":
            lines.append(f"M1 hist_change={ev['hist_change']:.2f} (changed >= {cfg.thr.hist_change:.2f}); pose theta={ev['theta']:+.0f} gain={ev['gain']:.3f}")
        ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=6.2, family="monospace", color=INK, transform=ax.transAxes)
    fig.suptitle(f"{cd.key} / {fname}  -  {PATH_NAME[path]}  (alignment: {mode}). Non-trivial decisions only. Cyan = core, yellow = annulus; "
                 "K = against-presence cue, R = replacement cue.", fontsize=8, color=INK, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    _save(fig, out / "diagnostics", f"decisions_{cd.key}_{Path(fname).stem}_{path}.png")


def run(data: Path, out: Path, cfg_path=None, tuning_only=False):
    t0 = time.time()
    cfg = load_config(cfg_path)
    if not hasattr(cfg, "thr"):
        raise SystemExit("config/thresholds.toml missing: run `python -m cadeval.calibrate` first")
    seed = cfg.synth.seed
    cases = load_cases(data, cfg, ROOT / "eval" / "ground_truth.json")
    if tuning_only:
        cases = cases[:1]
    h = frozen_hash()
    first_dir = ROOT / "outputs" / "heldout_first_run"
    if tuning_only:
        label = "TUNING-ONLY DEBUG RUN (no held-out image was opened)"
    elif not first_dir.exists():
        label = f"FIRST HELD-OUT RUN (frozen configuration {h})"
    elif (first_dir / "RUN_INFO.md").read_text().split("frozen configuration ")[1][:16] == h:
        label = f"RE-RUN of the frozen configuration {h} (same hash as the first held-out run)"
    else:
        label = f"EXPOSED TO HELD-OUT: configuration changed after the first held-out run (now {h}); first-run numbers are in outputs/heldout_first_run/"
    log.info(label)
    out.mkdir(parents=True, exist_ok=True)
    primary = cfg.align.model
    rows_all, per_image = [], []
    for cd in cases:
        types = {p.id: type_key(p.name) for p in cd.parts}
        for mode in (primary, "scaled" if primary == "translation" else "translation"):
            if tuning_only and mode != primary:
                continue
            log.info("%s alignment=%s", cd.key, mode)
            results, ref_name, ref_conf = run_images(cd, cfg, seed, mode, tuning_only)
            for fname, role, recs, has_ref in results:
                rows_all += flat_rows(cd, fname, role, recs, mode, types)
                if mode == primary:
                    per_image.append((cd, fname, role, recs, has_ref, ref_name))
    write_csv(out / "tables" / "decisions_per_part.csv", rows_all)
    prim_rows = [r for r in rows_all if r["alignment"] == primary]
    (out / "tables" / "counts_by_part_type.md").write_text(
        f"{label}\n\nPrimary alignment model: {primary}. Expected labels come from eval/ground_truth.json (evaluation only; R1: the author has seen the edits).\n\n"
        + count_table(prim_rows, "Counts per path and part type"))
    # held-out table: per image, parts x (no-reference | reference)
    md = [label, "", "Statuses with reason codes. `expected` is evaluation-only. Alignment: " + primary + ".\n"]
    for cd, fname, role, recs, has_ref, ref_name in per_image:
        md.append(f"### {cd.key} / {fname}  ({'tuning source' if role.startswith('tuning') else 'HELD-OUT'})\n")
        tab = []
        for r in recs:
            exp = expected_label(cd, fname, r["id"])
            f = lambda d: "" if d is None else f"{d['status']} [{'; '.join(d['reasons'][:3])}]" + (f" +{','.join(d['flags'])}" if d["flags"] else "")
            tab.append({"id": r["id"], "name": r["name"][:22], "expected": exp, "no-reference": f(r["noref"]),
                        "reference": f(r["ref"]) if has_ref else "n/a (no reference)"})
        md.append(md_table(tab, list(tab[0].keys())) + "\n")
    (out / "tables" / "heldout_table.md").write_text("\n".join(md))
    # alignment sensitivity (statuses under both models)
    sens = []
    for r in rows_all:
        if r["alignment"] != primary:
            o = next((q for q in rows_all if q["alignment"] == primary and (q["case"], q["image"], q["path"], q["id"]) == (r["case"], r["image"], r["path"], r["id"])), None)
            if o:
                sens.append({"case": r["case"], "image": r["image"], "path": r["path"], "id": r["id"], "expected": r["expected"],
                             primary: o["status"], r["alignment"]: r["status"], "same": o["status"] == r["status"]})
    if sens:
        write_csv(out / "tables" / "alignment_sensitivity.csv", sens)
    # head 25 block
    h25 = [r for r in prim_rows if r["image"].endswith("TestImage3.png") and r["id"] == 25]
    if h25:
        (out / "tables" / "head25.md").write_text("Head 25 (scribbled) in TestImage3; expected: ABSENT or UNCERTAIN accepted, PRESENT = miss.\n\n"
            + md_table(h25, ["path", "status", "outcome", "reasons", "rule", "M3", "K", "R", "p", "S_ori", "shift_over_r", "hist_change"]))
    # diagnostics
    for cd, fname, role, recs, has_ref, ref_name in per_image:
        rgb = cd.image(fname)
        for path in ("noref", "reference"):
            if path == "reference" and not has_ref:
                continue
            fig_decisions(cd, cfg, fname, path, recs, rgb, cd.image(ref_name) if path == "reference" else None, out, primary)
    info = f"{label}\n\nrun time {time.time() - t0:.0f}s; primary alignment {primary}; seed {seed}\n"
    (out / "RUN_INFO.md").write_text(info)
    if not tuning_only and not first_dir.exists():
        shutil.copytree(out, first_dir)
        for f in first_dir.rglob("*"):
            if f.is_file():
                os.chmod(f, stat.S_IREAD)
        log.info("first held-out run snapshot -> %s (read-only)", first_dir)
    log.info("done in %.0fs", time.time() - t0)
    return rows_all


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "Downloads" / "AI_sample_CAD"))
    ap.add_argument("--out", default="outputs/classifier")
    ap.add_argument("--config", default=None)
    ap.add_argument("--tuning-only", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(Path(a.data), Path(a.out), a.config, a.tuning_only)


if __name__ == "__main__":
    main()
