"""Annulus-straddle test for T_inhom (D49). Intact tuning photo only; no held-out image is opened.

For each intact part that has an annulus we repaint a fraction f of the annulus (one side of a seeded line) with a colour
unlike the surface, then measure `inhom` with the production gate function. The geometry, colours, fractions and the
decision rule were written into DECISIONS.md (D49) before this file existed.

    python -m cadeval.straddle --data ~/Downloads/AI_sample_CAD --out outputs/calibration
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from cadcheck.config import load_config
from cadcheck.evidence.gates import annulus_inhomogeneity
from cadcheck.evidence.surface import appearance_masks

from .common import global_transforms, load_cases, md_table, primary_mode, write_csv

log = logging.getLogger("cadeval.straddle")

# --- declared in D49 before any run -------------------------------------------------------------------------------
FRACTIONS = (0.25, 0.50, 0.75)
COLOURS = {"green": (50, 160, 70), "purple": (130, 50, 150), "shade": None}   # shade = annulus median x 0.6
ANGLE_REPS = 2
FEATHER_PX = 1.5
T_GRID = tuple(round(0.10 + 0.05 * i, 2) for i in range(16))                 # 0.10 ... 0.85
COVERAGE = 0.90                                                              # >= 90 % of straddle samples must be gated
MAX_INTACT_GATED = 1                                                         # of the intact annuli


def paint_straddle(w: np.ndarray, ann: np.ndarray, frac: float, phi: float, colour) -> np.ndarray:
    ys, xs = np.nonzero(ann)
    u = (xs - xs.mean()) * np.cos(phi) + (ys - ys.mean()) * np.sin(phi)
    cut = np.quantile(u, 1.0 - frac)
    sel = np.zeros(ann.shape, np.uint8)
    sel[ys[u > cut], xs[u > cut]] = 1
    alpha = cv2.GaussianBlur(sel.astype(np.float32), (0, 0), FEATHER_PX)[..., None]
    alpha = np.where(ann[..., None], alpha, 0.0)                              # never touch core or gap
    if colour is None:
        base = (np.median(w[ann], axis=0) * 0.6)
    else:
        base = np.array(colour, np.float32)
    out = w.astype(np.float32) * (1 - alpha) + base[None, None, :] * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def run(data: Path, out: Path, cfg_path=None) -> dict:
    cfg = load_config(cfg_path)
    root = Path(__file__).resolve().parents[2]
    main = load_cases(data, cfg, root / "eval" / "ground_truth.json")[0]
    rgb = main.image("BG_00.png")
    tf = global_transforms(main, "BG_00.png", cfg)[primary_mode(cfg)][0]
    intact, rows = [], []
    for pid, ctx in main.ctxs.items():
        if ctx.surface is None:
            continue
        off = tf.offset_at(*ctx.part.centroid)
        w = ctx.crop(rgb)
        core, ann, reason = appearance_masks(ctx, off, cfg)
        if reason or ann is None:
            continue
        intact.append({"id": pid, "name": ctx.part.name[:22], "inhom": annulus_inhomogeneity(ctx, w, off, cfg)})
        for ci, (cname, col) in enumerate(COLOURS.items()):
            for fi, f in enumerate(FRACTIONS):
                for rep in range(ANGLE_REPS):
                    rng = np.random.default_rng([cfg.synth.seed, pid, ci, fi, rep, 49])
                    phi = float(rng.uniform(0, 2 * np.pi))
                    img = paint_straddle(w, ann, f, phi, col)
                    rows.append({"id": pid, "name": ctx.part.name[:22], "colour": cname, "frac": f, "rep": rep,
                                 "phi_deg": round(np.degrees(phi), 1), "inhom": annulus_inhomogeneity(ctx, img, off, cfg)})
    inh = np.array([r["inhom"] for r in rows], float)
    int_v = np.array([r["inhom"] for r in intact], float)
    curve = []
    for t in T_GRID:
        curve.append({"T": t, "straddle_gated": float(np.mean(inh > t)), "intact_gated": int((int_v > t).sum()),
                      **{f"f{f}": float(np.mean(inh[[r["frac"] == f for r in rows]] > t)) for f in FRACTIONS}})
    ok = [c for c in curve if c["straddle_gated"] >= COVERAGE]
    t_best = max(c["T"] for c in ok) if ok else None
    gated_intact = next(c["intact_gated"] for c in curve if c["T"] == t_best) if ok else None
    clean = bool(ok) and gated_intact <= MAX_INTACT_GATED
    by_f = [{"frac": f, "colour": c, "n": int(((np.array([r["frac"] for r in rows]) == f) & (np.array([r["colour"] for r in rows]) == c)).sum()),
             "median_inhom": float(np.median([r["inhom"] for r in rows if r["frac"] == f and r["colour"] == c])),
             "min_inhom": float(min(r["inhom"] for r in rows if r["frac"] == f and r["colour"] == c)),
             "max_inhom": float(max(r["inhom"] for r in rows if r["frac"] == f and r["colour"] == c))}
            for f in FRACTIONS for c in COLOURS]
    write_csv(out / "tables" / "straddle_samples.csv", rows)
    write_csv(out / "tables" / "straddle_T_curve.csv", curve)
    write_csv(out / "tables" / "straddle_by_fraction.csv", by_f)
    res = {"clean": clean, "T": t_best, "intact_gated": gated_intact, "n": len(rows), "n_intact": len(intact),
           "max_inhom": float(inh.max()), "curve": curve, "by_f": by_f, "intact": intact}
    md = ["# Annulus-straddle test for `T_inhom` (D49; intact tuning photo only)\n",
          f"{len(rows)} samples = {len(intact)} parts x {len(COLOURS)} colours x {len(FRACTIONS)} fractions x {ANGLE_REPS} angles.",
          f"Rule (declared first): largest T on the grid with >= {COVERAGE:.0%} of samples gated; clean iff that T gates <= {MAX_INTACT_GATED} of {len(intact)} intact annuli.\n",
          f"**Result: {'CLEAN, T_inhom = ' + str(t_best) if clean else 'NOT CLEAN'}** (largest T meeting coverage = {t_best}, intact annuli gated at that T = {gated_intact}).",
          f"Largest `inhom` seen on any straddle sample: {inh.max():.3f}.\n", "## inhom by painted fraction\n",
          md_table(by_f, list(by_f[0].keys())), "", "## T curve\n", md_table(curve, list(curve[0].keys())), "",
          "## intact annuli\n", md_table(intact, ["id", "name", "inhom"])]
    (out / "straddle.md").write_text("\n".join(md))
    _fig(rows, intact, res, out)
    log.info("straddle: clean=%s T=%s intact_gated=%s max=%.3f", clean, t_best, gated_intact, inh.max())
    return res


def _fig(rows, intact, res, out: Path):
    import matplotlib.pyplot as plt
    from .common import BLUE, GREY, INK2, ORANGE
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    cols = {"green": "#2a8a4a", "purple": "#7a3a9a", "shade": INK2}
    for c in COLOURS:
        for f in FRACTIONS:
            v = [r["inhom"] for r in rows if r["colour"] == c and r["frac"] == f]
            ax.scatter(np.full(len(v), f) + {"green": -0.02, "purple": 0.0, "shade": 0.02}[c], v, s=14, color=cols[c], alpha=0.7,
                       label=c if f == FRACTIONS[0] else None)
    ax.axhline(0.836, color=ORANGE, ls="--", lw=1)
    ax.text(0.99, 0.836 + 0.012, "T_inhom now 0.836", color=ORANGE, fontsize=7, ha="right", transform=ax.get_yaxis_transform())
    ax.text(0.5, 0.64, "50/50 split: the median colour is a blend,\nso both halves count as 'different' (~1.0)", color=GREY, fontsize=7, ha="center", va="center")
    ax.text(0.76, 0.46, "unequal split: only the minority counts\n(0.25 / 0.75 painted => ~0.3)", color=GREY, fontsize=7, ha="center")
    iv = [i["inhom"] for i in intact]
    ax.scatter(np.full(len(iv), 0.0), iv, s=18, marker="D", color=BLUE, label="intact annuli (no painting)")
    ax.set_xticks([0.0, *FRACTIONS]); ax.set_xticklabels(["0 (intact)", "0.25", "0.50", "0.75"])
    ax.set_xlabel("fraction of the annulus painted with a different colour"); ax.set_ylabel("inhom (share of annulus clearly unlike its median)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.02, 1.0), frameon=False)
    ax.set_title("D49: what the annulus-homogeneity metric does on a straddling annulus (synthetic, intact photo)", fontsize=8, loc="left")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_N_straddle_inhom.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "Downloads" / "AI_sample_CAD"))
    ap.add_argument("--out", default="outputs/calibration")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(Path(a.data), Path(a.out))


if __name__ == "__main__":
    main()
