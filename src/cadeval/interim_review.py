"""Interim review (Phase 3a): alignment before/after, M3 structure results, scribble forensics,
TestCase2 hole-vs-edge-bolt analysis. One command regenerates every table and image:

    python -m cadeval.interim_review --data ~/Downloads/AI_sample_CAD --out outputs/interim_review

Nothing here tunes a parameter. Held-out = TestImage*, TestCase2 (D26); BG_00 (main) is the tuning SOURCE.
"""
from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from . import figs_interim as F
from cadcheck.config import load_config
from .common import (CaseData, expected_label, global_transforms, load_cases, md_table, primary_mode, write_csv)
from cadcheck.evidence.structure import run_structure

log = logging.getLogger("cadeval.interim")


def alignment_tables(cases, cfg, out: Path):
    rows = []
    for cd in cases:
        for fname, role in cd.images:
            d = global_transforms(cd, fname, cfg)
            for mode in ("translation", "scaled"):
                tf, sec, rms = d[mode]
                cs = tf.centre_shift()
                rows.append({"case": cd.key, "image": fname, "role": role, "model": mode,
                             "sx": tf.sx, "sy": tf.sy, "centre_shift_x": cs[0], "centre_shift_y": cs[1],
                             "ncc_peak": tf.peak, "peak_prominence": tf.prominence, "at_search_boundary": tf.at_boundary,
                             "outline_sector_residual_rms_px": rms})
    write_csv(out / "tables" / "A_alignment_before_after.csv", rows)
    return rows


def m3_rows(cd: CaseData, fname: str, role: str, cfg, transform_mode: str, seed: int):
    tf = global_transforms(cd, fname, cfg)[transform_mode][0]
    rgb = cd.image(fname)
    rows, results = [], {}
    for pid, ctx in cd.ctxs.items():
        off = tf.offset_at(*ctx.part.centroid)
        r = run_structure(ctx, ctx.crop(rgb), off, cfg, seed)
        results[pid] = r
        v = r.variants
        rows.append({"case": cd.key, "image": fname, "role": role, "transform": transform_mode, "id": pid,
                     "name": ctx.part.name[:22], "expected": expected_label(cd, fname, pid),
                     "S_ori": v["ori"]["S"], "null_mean": v["ori"]["null_mean"], "null_std": v["ori"]["null_std"],
                     "p": v["ori"]["p"], "z": v["ori"]["z"],
                     "S_plain": v["plain"]["S"], "z_plain": v["plain"]["z"], "S_arc": v["arc"]["S"],
                     "z_arc": v["arc"]["z"], "S_gm": v["gm"]["S"], "z_gm": v["gm"]["z"],
                     "S_theta0": r.S_theta0, "shift_dx": r.shift[0], "shift_dy": r.shift[1],
                     "shift_norm": float(np.hypot(*r.shift)), "r_window": ctx.r_win, "theta": r.theta,
                     "align_conf": r.align_conf, "null_n": r.null_n, "tau_px": r.tau, "match_gate": r.gate})
    return rows, results


def run(data: Path, out: Path, cfg_path=None):
    t0 = time.time()
    cfg = load_config(cfg_path)
    seed = cfg.synth.seed
    root = Path(__file__).resolve().parents[2]
    cases = load_cases(data, cfg, root / "eval" / "ground_truth.json")
    out.mkdir(parents=True, exist_ok=True)

    # --- roles & parts -------------------------------------------------------------------------
    role_rows = [{"case": cd.key, **r} for cd in cases for r in cd.case.role_report]
    write_csv(out / "tables" / "0_roles_from_content.csv", role_rows,
              ["case", "file", "role", "shape", "carrier_channel", "iou_nonblack_vs_mask", "exact_black_frac",
               "distinct_colours_in_sample"])
    part_rows = [{"case": cd.key, "id": p.id, "name": p.name[:30], "visible": p.visible, "reason": p.reason,
                  "raw_px": p.raw_pixels, "area": p.area, "diameter": p.diameter,
                  "surface_part": (cd.ctxs[p.id].surface.name if p.visible and cd.ctxs[p.id].surface else "")}
                 for cd in cases for p in cd.parts]
    write_csv(out / "tables" / "0_parts.csv", part_rows)

    # --- A. alignment --------------------------------------------------------------------------
    log.info("A. alignment")
    arows = alignment_tables(cases, cfg, out)
    F.fig_alignment(cases, cfg, out)

    # --- B. scale evidence (diagnostic wide window; NOT used to fit anything) -------------------
    log.info("B. per-part shift evidence")
    F.fig_shift_vs_position(cases, cfg, out, seed)

    # --- C. M3 results --------------------------------------------------------------------------
    log.info("C. M3 per-part results")
    all_rows, all_res = [], {}
    for cd in cases:
        for fname, role in cd.images:
            for mode in ("translation", "scaled"):
                rows, res = m3_rows(cd, fname, role, cfg, mode, seed)
                all_rows += rows
                if mode == primary_mode(cfg):
                    all_res[(cd.key, fname)] = res
                    F.fig_tiles(cd, fname, role, res, out, cfg)
    write_csv(out / "tables" / "C_m3_per_part.csv", all_rows)
    cols = ["id", "name", "expected", "S_ori", "null_mean", "null_std", "p", "z", "shift_dx", "shift_dy", "theta",
            "align_conf", "match_gate"]
    md = []
    for (key, fname), _ in all_res.items():
        sub = [r for r in all_rows if r["case"] == key and r["image"] == fname and r["transform"] == primary_mode(cfg)]
        role = sub[0]["role"]
        md.append(f"### {key} / {fname}  ({role})\n\n" + md_table(sub, cols))
    (out / "tables" / "C_m3_per_part.md").write_text("\n\n".join(md))

    # --- D. scribble forensics ------------------------------------------------------------------
    log.info("D. scribble forensics")
    F.forensics_scribble(cases, cfg, out, all_res, seed)

    # --- E. TestCase2 hole vs edge bolt -------------------------------------------------------------
    log.info("E. TestCase2 analysis")
    F.analysis_testcase2(cases, cfg, out, all_res, seed)

    log.info("done in %.0fs -> %s", time.time() - t0, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "Downloads" / "AI_sample_CAD"))
    ap.add_argument("--out", default="outputs/interim_review")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(Path(a.data), Path(a.out), a.config)


if __name__ == "__main__":
    main()
