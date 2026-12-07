"""Module-first evaluation of the corner-support cues (D50). Synthetic set + intact tuning photo ONLY; held-out never opened here.

    python -m cadeval.holecue_eval --data ~/Downloads/AI_sample_CAD --out outputs/holecue
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from cadcheck.config import load_config
from .holecue_cue import corner_cues
from cadcheck.evidence.structure import run_structure

from . import synth as S
from .common import global_transforms, load_cases, md_table, primary_mode, write_csv
from .module_review import auc

log = logging.getLogger("cadeval.holecue")
CUES = ("corner_support", "edge_minus_corner")
HOLE_LIKE = {"corner_support": "low", "edge_minus_corner": "high"}     # declared before running (D50)
REACH = ("flat_paint", "inpaint", "scribble_dense", "hole")


def collect(data: Path, cfg_path=None):
    cfg = load_config(cfg_path)
    root = Path(__file__).resolve().parents[2]
    main = load_cases(data, cfg, root / "eval" / "ground_truth.json")[0]
    rgb = main.image("BG_00.png")
    tf = global_transforms(main, "BG_00.png", cfg)[primary_mode(cfg)][0]
    offs, place = S.placements(main, "BG_00.png", cfg, cfg.synth.seed)
    rows = []

    def row(pid, edit, rep, klass, img):
        ctx, off = main.ctxs[pid], offs[pid]
        r = run_structure(ctx, img, off, cfg, cfg.synth.seed)
        cc = corner_cues(ctx.pts, ctx.cid, r.hit_mask)
        return {"id": pid, "name": ctx.part.name[:22], "edit": edit, "rep": rep, "klass": klass, "S": r.variants["ori"]["S"],
                "p": r.variants["ori"]["p"], "gate": r.gate, **cc}

    for pid, ctx in main.ctxs.items():                                   # intact tuning photo itself (13 parts)
        if ctx.surface is not None:
            rows.append(row(pid, "INTACT_PHOTO", 0, "present", ctx.crop(rgb)))
    for s in S.generate(main, "BG_00.png", cfg, place, rgb):
        rows.append(row(s.part_id, s.edit, s.rep, s.klass, s.img))
    return cfg, rows


def run(data: Path, out: Path, cfg_path=None):
    cfg, rows = collect(data, cfg_path)
    write_csv(out / "tables" / "holecue_samples.csv", rows)
    hexr = [r for r in rows if np.isfinite(r["corner_support"])]
    parts = sorted({(r["id"], r["name"], r["n_corners"]) for r in hexr})
    pres = [r for r in hexr if r["klass"] == "present"]
    hole = [r for r in hexr if r["edit"] == "hole"]
    rng = np.random.default_rng(cfg.synth.seed)
    tab, res = [], {}
    for c in CUES:
        sign = -1.0 if HOLE_LIKE[c] == "low" else 1.0                     # score so that larger = more hole-like
        h = np.array([sign * r[c] for r in hole]); p = np.array([sign * r[c] for r in pres])
        a = auc(h, p)
        bs = [auc(rng.choice(h, len(h)), rng.choice(p, len(p))) for _ in range(500)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        others = {e: auc(np.array([sign * r[c] for r in hexr if r["edit"] == e]), p) for e in REACH if e != "hole"}
        tab.append({"cue": c, "hole-like direction": HOLE_LIKE[c], "n_hole": len(h), "n_present_pool": len(p), "AUC hole vs present": round(a, 3),
                    "95% CI": f"[{lo:.2f}, {hi:.2f}]", **{f"AUC {e} vs present": round(v, 3) for e, v in others.items()}})
        res[c] = {"auc": a, "lo": lo, "hi": hi}
    # per-edit distributions
    dist = []
    for e in sorted({r["edit"] for r in hexr}):
        g = [r for r in hexr if r["edit"] == e]
        dist.append({"edit": e, "n": len(g), **{f"{c} median": round(float(np.median([r[c] for r in g])), 3) for c in CUES}})
    md = ["# Hole-vs-plate-bolt corner cue (D50): module-only evaluation\n",
          "Synthetic set + intact tuning photo. Parts with >= 3 outline corners only: " + "; ".join(f"id {i} {n} ({k} corners)" for i, n, k in parts) + ".\n",
          "## AUC (hole = positive, in the declared hole-like direction)\n", md_table(tab, list(tab[0].keys())), "",
          "## Median cue per edit type (hex parts)\n", md_table(dist, list(dist[0].keys()))]
    (out / "holecue.md").write_text("\n".join(md))
    log.info("done: %s", {c: round(v["auc"], 3) for c, v in res.items()})
    return cfg, rows, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "Downloads" / "AI_sample_CAD"))
    ap.add_argument("--out", default="outputs/holecue")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(Path(a.data), Path(a.out))


if __name__ == "__main__":
    main()


def testcase2_diagnostic(data: Path, out: Path, cfg_path=None):
    """D50 reporting commitment: cue values for TestCase2 parts, EXPOSED TO HELD-OUT, used for no decision."""
    cfg = load_config(cfg_path)
    root = Path(__file__).resolve().parents[2]
    case = [c for c in load_cases(data, cfg, root / "eval" / "ground_truth.json") if c.key == "testcase2"][0]
    rgb = case.image("BG_00.png")
    tf = global_transforms(case, "BG_00.png", cfg)[primary_mode(cfg)][0]
    rows = []
    for pid, ctx in case.ctxs.items():
        if ctx.surface is None:
            continue
        off = tf.offset_at(*ctx.part.centroid)
        r = run_structure(ctx, ctx.crop(rgb), off, cfg, cfg.synth.seed)
        rows.append({"id": pid, "name": ctx.part.name[:14], "S": round(r.variants["ori"]["S"], 3), **{k: (round(v, 3) if isinstance(v, float) else v)
                     for k, v in corner_cues(ctx.pts, ctx.cid, r.hit_mask).items()}})
    (out / "holecue_testcase2_EXPOSED.md").write_text("# D50 diagnostic on TestCase2 (EXPOSED TO HELD-OUT; used for no decision)\n\n" + md_table(rows, list(rows[0].keys())))
    return rows
