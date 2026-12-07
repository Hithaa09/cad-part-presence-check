"""Figures for the module review (Phase 3a). Palette: validated default slots 1-3 (blue/orange/grey);
blue = present-like, orange = absent-like, grey = ambiguous. Text uses neutral inks."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from cadcheck.evidence.surface import CUE_DIRECTION, appearance_cues, appearance_masks
from . import synth as S
from .common import BLUE, GREY, GRID, INK, INK2, ORANGE, global_transforms, primary_mode

CMAP = LinearSegmentedColormap.from_list("ob", [ORANGE, "#f2f2f2", BLUE])
CLASS_COL = {"present": BLUE, "absent": ORANGE, "ambiguous": GREY}


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _outline(ax, mask, colour, lw=1.0, crop=None):
    m = mask if crop is None else mask[crop]
    for c in cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[:, 0, :]
        if len(c) > 2:
            ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=colour, lw=lw)


# ---------------------------------------------------------------------------------------------------
def fig_gallery(cd, cfg, out: Path, parts=(25, 6)):
    """Every synthetic edit on two parts (rep 0). The edits are seeded, so this image is reproducible."""
    rgb = cd.image("BG_00.png")
    offs, place = S.placements(cd, "BG_00.png", cfg, cfg.synth.seed)
    tiles = {p: {} for p in parts}
    for s in S.generate(cd, "BG_00.png", cfg, place, rgb, part_ids=list(parts)):
        if s.rep == 0:
            tiles[s.part_id][s.edit] = s
    n = len(S.ALL_EDITS)
    cols = 7
    rows_per = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_per * len(parts), cols, figsize=(2.0 * cols, 2.1 * rows_per * len(parts)))
    for pi, pid in enumerate(parts):
        ctx = cd.ctxs[pid]
        cx, cy = ctx.part.centroid[0] - ctx.win[0], ctx.part.centroid[1] - ctx.win[1]
        h = int(1.25 * ctx.part.diameter / 2 + 18)
        for k, kind in enumerate(S.ALL_EDITS):
            ax = axes[pi * rows_per + k // cols, k % cols]
            s = tiles[pid][kind]
            x0, y0 = int(max(cx - h, 0)), int(max(cy - h, 0))
            ax.imshow(s.img[y0:int(cy + h), x0:int(cx + h)])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(CLASS_COL[s.klass]); sp.set_linewidth(2)
            extra = ""
            if "coverage" in s.params:
                extra = f" ({s.params['colour']}, cov {s.params['coverage']:.2f})"
            ax.set_title(f"{kind}{extra}", fontsize=6.5, color=INK)
        for k in range(n, rows_per * cols):
            axes[pi * rows_per + k // cols, k % cols].axis("off")
        axes[pi * rows_per, 0].set_ylabel(f"part {pid}", color=INK2)
    fig.suptitle("Synthetic edits of the INTACT main photo (tuning set, seed fixed). Frame: blue = meant present, "
                 "orange = meant absent, grey = ambiguous by design. TestCase2 / TestImage* are never sources.",
                 fontsize=8, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    _save(fig, out, "fig_F_synthetic_gallery.png")


# ---------------------------------------------------------------------------------------------------
def cue_maps(ctx, img_w, offset, cfg):
    core, ann, reason = appearance_masks(ctx, offset, cfg)
    cues = appearance_cues(ctx, img_w, offset, cfg)
    lab = cv2.cvtColor(img_w.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    C = np.hypot(lab[..., 1], lab[..., 2])
    Lb = cv2.GaussianBlur(L, (0, 0), cfg.surface.grad_sigma_px)
    G = np.hypot(cv2.Sobel(Lb, cv2.CV_32F, 1, 0), cv2.Sobel(Lb, cv2.CV_32F, 0, 1))
    mLa = float(np.median(L[ann])) if ann is not None and ann.any() else float(np.median(L))
    spec = (L > mLa + cfg.surface.bright_margin_L) & (C < cfg.surface.spec_max_chroma)
    dark = L < mLa - cfg.surface.dark_margin_L
    return dict(core=core, ann=ann, L=L, C=C, G=G, spec=spec, dark=dark, cues=cues)


def fig_cue_diagnostics(cases, cfg, out: Path, seed: int):
    """Each appearance cue made visible on one head (part 25): intact, three synthetic edits, and the REAL
    scribbled head / real hole / real bolt from the held-out images (labelled held-out, no thresholds)."""
    main, tc2 = cases[0], cases[1]
    mode = primary_mode(cfg)
    rgb = main.image("BG_00.png")
    offs, place = S.placements(main, "BG_00.png", cfg, seed)
    pid = 25
    ctx = main.ctxs[pid]
    samp = {}
    for s in S.generate(main, "BG_00.png", cfg, place, rgb, part_ids=[pid]):
        samp.setdefault(s.edit, []).append(s)
    pick = lambda e, f=lambda s: True: next((s for s in samp[e] if f(s)), samp[e][0])
    states = [
        ("INTACT part 25 (BG_00, tuning source)", ctx, ctx.crop(rgb), offs[pid]),
        ("synthetic: flat paint", ctx, pick("flat_paint").img, offs[pid]),
        ("synthetic: dense scribble (brown if drawn)", ctx, pick("scribble_dense", lambda s: s.params["colour"] == "brown").img, offs[pid]),
        ("synthetic: dark hole", ctx, pick("hole", lambda s: not s.params["bright_interior"]).img, offs[pid]),
    ]
    bright = [s for s in samp["hole"] if s.params["bright_interior"]]
    if bright:
        states.append(("synthetic: bright hole", ctx, bright[0].img, offs[pid]))
    t3 = "BG_00_TestImage3.png"
    tf3 = global_transforms(main, t3, cfg)[mode][0]
    states.append(("HELD-OUT TestImage3 part 25 (real scribble)", ctx, ctx.crop(main.image(t3)), tf3.offset_at(*ctx.part.centroid)))
    tf2 = global_transforms(tc2, "BG_00.png", cfg)[mode][0]
    for q, lab_ in ((30, "real hole (bolt missing)"), (15, "real bolt present")):
        if q in tc2.ctxs:
            c = tc2.ctxs[q]
            states.append((f"HELD-OUT TestCase2 part {q} ({lab_})", c, c.crop(tc2.image("BG_00.png")), tf2.offset_at(*c.part.centroid)))
    heads = ["RGB + core (cyan) / annulus (yellow)", "|grad L| (edge/texture cues)", "specular: bright & low chroma",
             "dark: L << annulus", "chroma C* (chroma/hue cues)", "cue values (raw)"]
    fig, axes = plt.subplots(len(states), 6, figsize=(15.5, 2.35 * len(states)),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1.15]})
    for r, (title, c, img, off) in enumerate(states):
        m = cue_maps(c, img, off, cfg)
        core, ann = m["core"], m["ann"]
        both = core | ann
        ys, xs = np.nonzero(both)
        pad = 8
        crop = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
        gmax = np.percentile(m["G"][both], 99)
        layers = [img[crop], m["G"][crop], m["spec"][crop].astype(float), m["dark"][crop].astype(float), m["C"][crop]]
        for k, lay in enumerate(layers):
            ax = axes[r, k]
            if k == 0:
                ax.imshow(lay)
            elif k in (2, 3):
                ax.imshow(cv2.cvtColor(img[crop], cv2.COLOR_RGB2GRAY), cmap="gray", alpha=0.55)
                ov = np.zeros(lay.shape + (4,)); ov[..., :3] = (0.96, 0.45, 0.19); ov[..., 3] = 0.85 * (lay > 0)
                ax.imshow(np.where((core[crop])[..., None], ov, 0))
            else:
                ax.imshow(lay, cmap="gray", vmin=0, vmax=gmax if k == 1 else None)
            _outline(ax, core, "#00b8d9", 1.0, crop); _outline(ax, ann, "#ffd400", 0.8, crop)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(heads[k], fontsize=7, color=INK)
        ax = axes[r, 5]; ax.axis("off")
        cu = m["cues"]
        txt = "\n".join(f"{n:>14s} {cu[n]:+7.2f}" for n in CUE_DIRECTION)
        ax.text(0.0, 1.0, title + "\n\n" + txt, va="top", ha="left", fontsize=6.3, family="monospace", color=INK,
                transform=ax.transAxes)
    fig.suptitle("Appearance cues made visible (M2). Core = part mask eroded by the alignment window, annulus = surrounding surface, "
                 "both placed at the global offset only. Held-out rows are real images (R1 applies).", fontsize=8, color=INK, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    _save(fig, out, "fig_G_cue_diagnostics.png")


# ---------------------------------------------------------------------------------------------------
def fig_auc(am, out: Path):
    from .module_review import COLUMNS
    mods = ["M2 appearance", "M1 change", "M3 structure"]
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9.2), gridspec_kw={"height_ratios": [10, 5, 8]})
    for ax, mod in zip(axes, mods):
        sub = [r for r in am if r["module"] == mod]
        M = np.array([[r[k] for k, _ in COLUMNS] for r in sub], float)
        im = ax.imshow(M, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if (not np.isnan(v) and abs(v - 0.5) > 0.32) else INK)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([f"{r['cue']} ({r['declared_direction']})" for r in sub], fontsize=7)
        ax.set_xticks(range(len(COLUMNS)))
        ax.set_xticklabels([l for _, l in COLUMNS] if mod == mods[0] else [], fontsize=7, rotation=25, ha="left")
        ax.xaxis.tick_top() if mod == mods[0] else ax.xaxis.set_visible(False)
        ax.axvline(6.5, color="white", lw=3); ax.axvline(7.5, color="white", lw=3)
        ax.set_title(mod, loc="left", fontsize=8, color=INK, pad=2 if mod != mods[0] else 38)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02)
    cb.set_label("AUC (1 = cue ranks present above absent in its declared direction; 0.5 = none; <0.5 = reversed)", fontsize=7)
    fig.suptitle("Each cue on its own, synthetic tuning set. Columns 1-5: that edit vs ALL present edits. "
                 "Right block: pooled absent, then rotated / shifted / unchanged parts vs absent.", fontsize=8, color=INK, y=0.995)
    _save(fig, out, "fig_H_auc_by_cue.png")


# ---------------------------------------------------------------------------------------------------
PANELS = [("M2 appearance", c) for c in CUE_DIRECTION] + [("M1 change", c) for c in
          ("ssim_loss_norm", "ssim_loss_raw", "edge_change", "mad_raw", "hist_change")] + [("M3 structure", "S_ori"), ("M3 structure", "z")]
CATS = [("present", "present\n(7 edits)", lambda r: r["klass"] == "present"),
        ("absent", "paint/\ninpaint/\ntexture", lambda r: r["edit"] in ("flat_paint", "inpaint", "texture_swap")),
        ("absent", "scribble\ndense", lambda r: r["edit"] == "scribble_dense"),
        ("ambiguous", "scribble\nmid", lambda r: r["edit"] == "scribble_mid"),
        ("ambiguous", "scribble\npartial", lambda r: r["edit"] == "scribble_partial"),
        ("absent", "hole", lambda r: r["edit"] == "hole")]


def fig_distributions(syn, held, prim, out: Path):
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(4, 5, figsize=(16, 12))
    axes = axes.ravel()
    ho = [r for r in held if r["transform"] == prim and r["set"] == "held_out"]
    for ax, (mod, cue) in zip(axes, PANELS):
        for i, (kl, lab, f) in enumerate(CATS):
            v = np.array([r[cue] for r in syn if f(r)], float)
            v = v[np.isfinite(v)]
            ax.scatter(i + rng.uniform(-0.28, 0.28, len(v)), v, s=7, color=CLASS_COL[kl], alpha=0.45, lw=0)
            if len(v):
                ax.hlines(np.median(v), i - 0.34, i + 0.34, color=INK, lw=1.2)
        for r in ho:
            if not np.isfinite(r[cue]):
                continue
            kl = {"present": "present", "absent": "absent", "absent_or_uncertain": "absent", "ambiguous": "ambiguous"}[r["expected"]]
            ax.scatter(len(CATS) + rng.uniform(-0.28, 0.28), r[cue], s=28, marker="D", color=CLASS_COL[kl], edgecolor=INK, lw=0.7, zorder=3)
        ax.set_xticks(range(len(CATS) + 1)); ax.set_xticklabels([c[1] for c in CATS] + ["HELD-OUT\nreal (R1)"], fontsize=5.5)
        ax.axvline(len(CATS) - 0.5, color=GRID, lw=1)
        d = {**CUE_DIRECTION}.get(cue, -1 if mod == "M1 change" else +1)
        ax.set_title(f"{cue}   [{mod[:2]}; present-like = {'high' if d > 0 else 'low'}]", fontsize=7, color=INK, loc="left")
        ax.tick_params(axis="y", labelsize=6)
    for ax in axes[len(PANELS):]:
        ax.axis("off")
    ax = axes[len(PANELS)]
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="present (synthetic / held-out present)"),
                       Line2D([], [], marker="o", ls="", color=ORANGE, label="absent (synthetic / held-out absent or uncertain-accepted)"),
                       Line2D([], [], marker="o", ls="", color=GREY, label="ambiguous"),
                       Line2D([], [], marker="D", ls="", color="white", markeredgecolor=INK, label="diamond = held-out REAL part (R1)"),
                       Line2D([], [], color=INK, lw=1.2, label="median")], loc="upper left", fontsize=7)
    fig.suptitle("Cue distributions: synthetic edits (tuning, seed fixed) vs held-out real parts, no thresholds. "
                 "M1 held-out points exist only for the main-case TestImages (reference available).", fontsize=8, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    _save(fig, out, "fig_I_cue_distributions.png")


def fig_m3_failures(syn, held, prim, out: Path):
    """M3 on edits it should / should not separate (R6, R7): intact -> edited S_ori per part."""
    cases = [("flat_paint", "flat paint (structure removed)"), ("scribble_dense", "dense scribble (R6)"),
             ("hole", "hole (R7)"), ("rotate", "rotated (present)")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    base = {r["id"]: r["S_ori"] for r in syn if r["edit"] == "none"}
    for ax, (e, title) in zip(axes, cases):
        ys = []
        for pid, b in base.items():
            v = [r["S_ori"] for r in syn if r["id"] == pid and r["edit"] == e]
            if v:
                ys.append((b, float(np.mean(v))))
                ax.plot([0, 1], [b, np.mean(v)], color=GREY, lw=0.9, alpha=0.8)
        a = np.array(ys)
        ax.plot([0, 1], a.mean(0), color=INK, lw=2.2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["intact", "edited"])
        ax.set_title(title, fontsize=8, color=INK, loc="left")
    axes[0].set_ylabel("M3 support S (oriented chamfer)")
    ho = {(r["image"], r["id"]): r["S_ori"] for r in held if r["transform"] == prim and r["case"] == "main"}
    if ("BG_00_TestImage3.png", 25) in ho:
        axes[1].plot([0, 1], [ho[("BG_00.png", 25)], ho[("BG_00_TestImage3.png", 25)]], color=ORANGE, lw=2, marker="D", mfc="white")
        axes[1].text(1.02, ho[("BG_00_TestImage3.png", 25)], "real head 25\n(held-out)", fontsize=6.5, color=INK, va="center")
    fig.suptitle("M3 sees painted-over parts disappear, rotation barely matters, but a dense scribble or a hole keeps "
                 "contour support: grey = one part (mean of reps), black = mean.", fontsize=8, color=INK, y=1.02)
    fig.tight_layout()
    _save(fig, out, "fig_J_m3_scribble_hole_limit.png")


def fig_relative(am_abs, am_rel, bd, held, prim, out: Path):
    """Relative cue CANDIDATES (D40): absolute vs sibling-median vs CAD-expected, and where the sibling median breaks down."""
    from .module_review import COLUMNS
    cues = ["dL", "specular_frac", "dark_frac", "log_grad_ratio", "dChroma", "hist_dist", "lbp_chi2"]
    blocks = [("absolute (as before)", [r for c in cues for r in am_abs if r["cue"] == c]),
              ("relative to same-type siblings (candidate a)", [next(r for r in am_rel if r["cue"] == c + "__sib") for c in cues]),
              ("relative to CAD-expected appearance (candidate b)", [next(r for r in am_rel if r["cue"] == c + "__cad") for c in cues])]
    fig = plt.figure(figsize=(13, 17))
    gs = fig.add_gridspec(4, 4, height_ratios=[7, 7, 7, 6.5], hspace=0.55, wspace=0.35)
    for bi, (title, sub) in enumerate(blocks):
        ax = fig.add_subplot(gs[bi, :])
        M = np.array([[r[k] for k, _ in COLUMNS] for r in sub], float)
        im = ax.imshow(M, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if (not np.isnan(v) and abs(v - 0.5) > 0.32) else INK)
        ax.set_yticks(range(len(cues))); ax.set_yticklabels(cues, fontsize=7)
        ax.set_xticks(range(len(COLUMNS)))
        ax.set_xticklabels([l for _, l in COLUMNS] if bi == 0 else [], fontsize=7, rotation=20, ha="left")
        if bi == 0:
            ax.xaxis.tick_top()
        else:
            ax.xaxis.set_visible(False)
        ax.axvline(6.5, color="white", lw=3); ax.axvline(7.5, color="white", lw=3)
        ax.set_title(title, loc="left", fontsize=8, color=INK, pad=30 if bi == 0 else 3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    # sibling-median breakdown: the DRIFT of the relative dL as more siblings are also absent (not AUC)
    ax = fig.add_subplot(gs[3, 0])
    types = sorted({r["type"] for r in bd})
    cols = {t: c for t, c in zip(types, (BLUE, ORANGE, GREY, INK2))}
    for t in types:
        sub = sorted([r for r in bd if r["type"] == t and r["cue"] == "dL"], key=lambda r: r["frac_siblings_absent"])
        x = [r["frac_siblings_absent"] for r in sub]
        ax.plot(x, [r["median_rel_intact"] for r in sub], "-", color=cols[t], lw=1.6)
        ax.plot(x, [r["median_rel_edited"] for r in sub], "--", color=cols[t], lw=1.6)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("share of same-type siblings also absent", fontsize=7)
    ax.set_ylabel("dL minus sibling median (median)", fontsize=7)
    ax.set_title("sibling median drift (synthetic)", loc="left", fontsize=8, color=INK)
    ax.legend(handles=[Line2D([], [], color=cols[t], label=t[:20]) for t in types] +
              [Line2D([], [], color=INK, ls="-", label="intact target"), Line2D([], [], color=INK, ls="--", label="edited target")],
              fontsize=5.5, loc="upper left")
    # held-out TestCase2 parts
    ho = {r["id"]: r for r in held if r["case"] == "testcase2" and r["transform"] == prim and r["image"] == "BG_00.png"}
    ids = [i for i in (15, 19, 28, 29, 30, 31) if i in ho]
    for k, cue in enumerate(("dL", "specular_frac", "log_grad_ratio")):
        ax = fig.add_subplot(gs[3, k + 1])
        for xi, pid in enumerate(ids):
            kl = {"present": "present", "absent": "absent"}.get(ho[pid]["expected"], "ambiguous")
            for off, (suffix, mk) in zip((-0.25, 0, 0.25), (("", "o"), ("__sib", "s"), ("__cad", "^"))):
                v = ho[pid][cue + suffix]
                if np.isfinite(v):
                    ax.scatter(xi + off, v, marker=mk, s=26, color=CLASS_COL[kl], edgecolor=INK, lw=0.6)
        ax.axhline(0, color=GRID, lw=1)
        ax.set_xticks(range(len(ids))); ax.set_xticklabels([f"{i}\nsib {ho[i]['sib_n']}\nabs {ho[i]['sib_n_absent_expected']}" for i in ids], fontsize=5.5)
        ax.set_title(f"HELD-OUT TestCase2: {cue}", loc="left", fontsize=8, color=INK)
        if k == 0:
            ax.legend(handles=[Line2D([], [], marker=m_, ls="", color="white", markeredgecolor=INK, label=l)
                               for m_, l in (("o", "absolute"), ("s", "minus sibling median"), ("^", "minus CAD-expected"))],
                      fontsize=5.5, loc="upper right")
    fig.suptitle("Relative cue CANDIDATES (D40) - DIAGNOSTIC ONLY, none adopted. The sibling median depends on the other parts' states; CAD-expected is rejected (fails on TestCase2). Top: synthetic AUC (tuning). Bottom: breakdown of the "
                 "sibling median as siblings are also absent (synthetic), and held-out TestCase2 parts (R1; blue = present, orange = absent;\n"
                 "x labels: part id, number of same-type siblings (sib), how many of those are absent by the evaluation ground truth (abs)).",
                 fontsize=8, color=INK, y=0.93)
    _save(fig, out, "fig_K_relative_cues.png")
