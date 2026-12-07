"""Figures and diagnostic tables for the interim review (kept apart from the evidence modules)."""
from __future__ import annotations

import copy
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

from cadcheck.context import build_context
from cadcheck.evidence.structure import _evaluate, prepare_edges, run_structure
from .common import BLUE, GREY, GRID, INK, INK2, ORANGE, expected_label, global_transforms, md_table, primary_mode, write_csv


# ------------------------------------------------------------------------------------------ helpers
def _crop_box(ctx, pad=40):
    x0, y0, x1, y1 = ctx.part.bbox
    wx0, wy0, wx1, wy1 = ctx.win
    return max(wx0, x0 - pad), max(wy0, y0 - pad), min(wx1, x1 + pad), min(wy1, y1 + pad)


def _status_colors(res):
    d = res.detail
    sup = res.hit_mask
    near_only = d["near"] & ~sup
    cols = np.full(len(sup), GREY, dtype=object)
    cols[near_only] = ORANGE
    cols[sup] = BLUE
    return cols


def _legend(fig, loc="upper center", y=0.965):
    h = [Line2D([], [], marker="o", ls="", color=BLUE, label="edge within tolerance AND orientation agrees"),
         Line2D([], [], marker="o", ls="", color=ORANGE, label="edge within tolerance, orientation disagrees"),
         Line2D([], [], marker="o", ls="", color=GREY, label="no edge within tolerance")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=3, fontsize=8)


def _edge_img(ax, ed, box):
    x0, y0, x1, y1 = box
    sub = ed.edges[y0 - ed.y0:y1 - ed.y0, x0 - ed.x0:x1 - ed.x0]
    ax.imshow(1.0 - 0.8 * (sub > 0), cmap="gray", vmin=0, vmax=1, extent=(x0, x1, y1, y0), interpolation="nearest")


def _fmt(v, p=2):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{p}f}"


def point_stats(cd, fname, pid, res, cfg):
    """Descriptive statistics of how a contour is supported (diagnostic only - no thresholds)."""
    ctx = cd.ctxs[pid]
    d = res.detail
    sup, near, cid = res.hit_mask, d["near"], d["cid"]
    N = len(sup)
    longest, n_runs, covered = 0, 0, 0
    L = max(3, int(round(cfg.structure.arc_min_frac * N)))
    for c in np.unique(cid):
        s = sup[cid == c]
        n = len(s)
        if s.all():
            longest, n_runs, covered = max(longest, n), n_runs + 1, covered + n
            continue
        k = int(np.argmin(s))                      # rotate so the sequence starts on a gap
        s = np.roll(s, -k)
        run = 0
        for v in list(s) + [False]:
            if v:
                run += 1
            else:
                if run:
                    n_runs += 1
                    longest = max(longest, run)
                    covered += run if run >= L else 0
                run = 0
    comps = set(int(x) for x in d["comp"][sup] if x > 0)
    err = d["ang_err_deg"][near]
    ed = d["ed"]
    tf = global_transforms(cd, fname, cfg)[primary_mode(cfg)][0]
    off = tf.offset_at(*ctx.part.centroid)
    ox, oy = off[0] + res.shift[0], off[1] + res.shift[1]
    M = np.float32([[1, 0, ox], [0, 1, oy]])
    roi = cv2.warpAffine(ctx.roi_w.astype(np.uint8), M, (ctx.roi_w.shape[1], ctx.roi_w.shape[0])) > 0
    ys, xs = np.nonzero((ed.edges > 0) & roi)
    far = np.nan
    if len(ys):
        dd, _ = cKDTree(res.sel_pts).query(np.stack([xs + ed.x0, ys + ed.y0], 1))
        far = float((dd > res.tau + 3).mean())
    return {"image": fname, "id": pid, "name": ctx.part.name[:14], "expected": expected_label(cd, fname, pid),
            "frac_near_any_orientation": float(near.mean()), "frac_oriented_hit": float(sup.mean()),
            "frac_in_arcs": covered / N, "longest_arc_frac": longest / N, "n_supported_runs": n_runs,
            "n_edge_components_supplying_hits": len(comps),
            "median_orientation_err_deg": float(np.median(err)) if len(err) else float("nan"),
            "roi_edge_px_per_1000px": float(((ed.edges > 0) & roi).sum() / max(roi.sum(), 1) * 1000),
            "roi_edges_unexplained_by_contour": far}


# ------------------------------------------------------------------------------------ A. alignment
def _outline_pts(cd):
    cnts, _ = cv2.findContours((cd.lab > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(cnts, key=len)[:, 0, :].astype(float)


def fig_alignment(cases, cfg, out: Path):
    sel = [(cd, "BG_00.png") for cd in cases]
    fig = plt.figure(figsize=(13, 3.1 * len(sel)))
    gs = fig.add_gridspec(len(sel), 3, width_ratios=[1.15, 1, 1])
    for r, (cd, fname) in enumerate(sel):
        d = global_transforms(cd, fname, cfg)
        ax = fig.add_subplot(gs[r, 0])
        for off, (mode, col) in zip((-0.2, 0.2), (("translation", ORANGE), ("scaled", BLUE))):
            tf, sec, rms = d[mode]
            ax.bar(np.arange(len(sec)) + off, [o["res_normal"] for o in sec], 0.4, color=col,
                   label=f"{mode}: RMS {rms:.1f}px, peak {tf.peak:.3f}")
        ax.set_xticks(range(len(sec)))
        ax.set_xticklabels([f"{int(o['centre_deg'])}°" for o in sec])
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_ylabel("outline residual along normal (px)")
        ax.set_title(f"{cd.key}/{fname}: outline-only residual per 45° sector", loc="left")
        ax.legend(fontsize=7)
        pts = _outline_pts(cd)
        tfs, _, _ = d["scaled"]
        cand = [pts[np.argmin(np.hypot(pts[:, 0] - x, pts[:, 1] - y))] for x, y in
                [(pts[:, 0].min(), pts[:, 1].min()), (pts[:, 0].max(), pts[:, 1].max())]]
        img = cd.image(fname)
        for c, (p, name) in enumerate(zip(cand, ("top-left corner", "bottom-right corner"))):
            ax = fig.add_subplot(gs[r, 1 + c])
            R = 70
            cx, cy = p
            for mode, col in (("translation", ORANGE), ("scaled", BLUE)):
                tf = d[mode][0]
                q = np.stack([tf.ax + tf.sx * (pts[:, 0] - tf.ox), tf.ay + tf.sy * (pts[:, 1] - tf.oy)], 1)
                m = (np.abs(q[:, 0] - cx) < R) & (np.abs(q[:, 1] - cy) < R)
                ax.plot(q[m, 0], q[m, 1], ".", ms=1.6, color=col, label=mode)
            x0, y0 = int(max(cx - R, 0)), int(max(cy - R, 0))
            ax.imshow(img[y0:int(cy + R), x0:int(cx + R)], extent=(x0, x0 + img[y0:int(cy + R), x0:int(cx + R)].shape[1],
                                                                  y0 + img[y0:int(cy + R), x0:int(cx + R)].shape[0], y0), alpha=0.9)
            ax.set_title(name, loc="left")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0 and c == 0:
                ax.legend(fontsize=7, loc="lower right", markerscale=5)
    tf_s = {cd.key: global_transforms(cd, "BG_00.png", cfg)["scaled"][0] for cd in cases}
    fig.suptitle("A. Global CAD→photo alignment from the OUTLINE ONLY: translation-only (orange) vs scale+translation (blue). "
                 + "  ".join(f"{k}: sx={t.sx:.4f} sy={t.sy:.4f} centre shift=({t.centre_shift()[0]:+.1f},{t.centre_shift()[1]:+.1f})px"
                             for k, t in tf_s.items()), fontsize=8, y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig_A_alignment_before_after.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------------- B. shift vs position
def fig_shift_vs_position(cases, cfg, out: Path, seed: int):
    dc = copy.deepcopy(cfg)
    dc.align_local.r_frac, dc.align_local.r_max_px, dc.structure.n_null = 0.5, 32, 0   # DIAGNOSTIC wide window
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    rows = []
    for c, cd in enumerate(cases):
        fname = "BG_00.png"
        tf_t = global_transforms(cd, fname, cfg)["translation"][0]
        tf_s = global_transforms(cd, fname, cfg)["scaled"][0]
        rgb = cd.image(fname)
        cx, cy = tf_s.centre
        data = []
        for pid, ctx0 in cd.ctxs.items():
            if ctx0.surface is None:
                continue
            ctx = build_context(ctx0.part, cd.parts, cd.lab, dc)
            off = tf_t.offset_at(*ctx.part.centroid)
            r = run_structure(ctx, ctx.crop(rgb), off, dc, seed)
            tot = (off[0] + r.shift[0], off[1] + r.shift[1])
            data.append((pid, ctx.part.centroid[0] - cx, ctx.part.centroid[1] - cy, tot[0], tot[1],
                         r.variants["ori"]["S"], expected_label(cd, fname, pid)))
            rows.append({"case": cd.key, "id": pid, "x_minus_cx": data[-1][1], "y_minus_cy": data[-1][2],
                         "best_offset_dx": tot[0], "best_offset_dy": tot[1], "S_ori": data[-1][5],
                         "expected": data[-1][6]})
        D = np.array([(a[1], a[2], a[3], a[4], a[5]) for a in data])
        conf = D[:, 4] >= 0.30            # diagnostic selection only
        for k, (axis_i, lab) in enumerate(((0, "x"), (1, "y"))):
            ax = axes[k, c]
            xs, ys = D[:, axis_i], D[:, 2 + axis_i]
            for (pid, *_), x, y, cf, a in zip(data, xs, ys, conf, data):
                absent = a[6] == "absent"
                ax.scatter(x, y, s=34, facecolors=BLUE if cf and not absent else "none",
                           edgecolors=ORANGE if absent else BLUE, marker="X" if absent else "o", lw=1.2, zorder=3)
                ax.annotate(str(pid), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
            xr = np.linspace(xs.min() - 50, xs.max() + 50, 10)
            if conf.sum() >= 3:
                kf = np.polyfit(xs[conf], ys[conf], 1)
                ax.plot(xr, np.polyval(kf, xr), ls=":", color=GREY, lw=1.2,
                        label=f"fit to confident parts: slope {kf[0]*100:+.1f}%")
            oy_x = [tf_s.offset_at(cx + x if k == 0 else cx, cy + (x if k == 1 else 0))[k] for x in xr]
            ax.plot(xr, oy_x, color=BLUE, lw=1.4, label=f"outline-only scaled fit: slope {((tf_s.sx if k==0 else tf_s.sy)-1)*100:+.1f}%")
            ax.axhline(tf_t.centre_shift()[k], color=ORANGE, lw=1.2, ls="--", label="translation-only (constant)")
            ax.set_xlabel(f"part position {lab} − outline centre (px)")
            ax.set_ylabel(f"best total offset d{lab} (px)")
            ax.set_title(f"{cd.key}: d{lab} vs {lab}" + ("  [tuning source, intact]" if cd.key == "main" else "  [HELD-OUT, diagnostic]"),
                         loc="left")
            ax.grid(color=GRID, lw=0.6)
            ax.legend(fontsize=6.5, loc="best")
    fig.suptitle("B. Evidence for a scale/parallax mismatch: best per-part offset vs position (wide ±32 px diagnostic window). "
                 "● confident match (S≥0.30, selection for display only)   ○ weak   ✕ expected-absent part", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_B_part_shift_vs_position.png", dpi=130)
    plt.close(fig)
    write_csv(out / "tables" / "B_part_shift_evidence.csv", rows)
    layer_diagnostic(cases, cfg, out, rows)


def layer_diagnostic(cases, cfg, out: Path, rows):
    """Do parts sitting on a raised surface (plate) follow the PLATE's own outline better than the box's?

    The layer transform is fitted from the plate silhouette only (surface + hosted parts, no per-part search).
    Compared against the wide-window best offsets already measured in `rows` (evidence only).
    """
    from cadcheck.align import estimate_global_transform
    out_rows = []
    for cd in cases:
        fname = "BG_00.png"
        hosts = {}
        for pid, ctx in cd.ctxs.items():
            if ctx.surface is not None:
                hosts.setdefault(ctx.surface.id, []).append(pid)
        tf_g = global_transforms(cd, fname, cfg)["scaled"][0]
        for sid, pids in hosts.items():
            surf = cd.part(sid)
            if len(pids) < 3 or surf.area > 0.5 * cd.lab.size * 0.25:   # layers hosting >=3 parts, not the whole object
                continue
            sub = np.where(np.isin(cd.lab, [sid] + pids), cd.lab, 0).astype(np.uint16)
            tf_l = estimate_global_transform(cd.image(fname), sub, cfg, True)
            for r in rows:
                if r["case"] != cd.key or r["id"] not in pids:
                    continue
                cen = cd.part(r["id"]).centroid
                og, ol = tf_g.offset_at(*cen), tf_l.offset_at(*cen)
                out_rows.append({"case": cd.key, "layer": surf.name, "layer_sx": tf_l.sx, "layer_sy": tf_l.sy,
                                 "id": r["id"], "expected": r["expected"], "best_dx": r["best_offset_dx"],
                                 "best_dy": r["best_offset_dy"], "S_ori": r["S_ori"],
                                 "pred_global_dx": og[0], "pred_global_dy": og[1],
                                 "pred_layer_dx": ol[0], "pred_layer_dy": ol[1],
                                 "err_global_px": float(np.hypot(r["best_offset_dx"] - og[0], r["best_offset_dy"] - og[1])),
                                 "err_layer_px": float(np.hypot(r["best_offset_dx"] - ol[0], r["best_offset_dy"] - ol[1]))})
    if out_rows:
        write_csv(out / "tables" / "B2_layer_alignment_diagnostic.csv", out_rows)


# ---------------------------------------------------------------------------------------- C. tiles
def _tile(ax_img, ax_h, cd, fname, ctx, res):
    box = _crop_box(ctx, 40)
    ed = res.detail["ed"]
    _edge_img(ax_img, ed, box)
    cols = _status_colors(res)
    ax_img.scatter(res.sel_pts[:, 0], res.sel_pts[:, 1], s=5, c=list(cols), zorder=3, linewidths=0)
    ax_img.set_xlim(box[0], box[2]); ax_img.set_ylim(box[3], box[1])
    ax_img.set_xticks([]); ax_img.set_yticks([])
    v = res.variants["ori"]
    exp = expected_label(cd, fname, ctx.part.id)
    ax_img.set_title(f"id {ctx.part.id} {ctx.part.name[:10]}  [{exp}]\nS={v['S']:.2f}  null {_fmt(v['null_mean'])}±{_fmt(v['null_std'])}  p={_fmt(v['p'])}  z={_fmt(v['z'],1)}",
                     fontsize=6.5, loc="left")
    ax_img.set_xlabel(f"off ({res.shift[0]:+.0f},{res.shift[1]:+.0f}) θ{res.theta:+.0f}°  conf {res.align_conf:.2f}\n{res.gate}", fontsize=6)
    ns = res.null_samples.get("ori", [])
    if ns:
        ax_h.hist(ns, bins=np.linspace(0, 1, 21), color=GREY)
        ax_h.axvline(v["S"], color=BLUE, lw=1.5)
        ax_h.set_xlim(0, 1)
    else:
        ax_h.text(0.5, 0.5, "no null (no surface / too few placements)", ha="center", va="center", fontsize=6, transform=ax_h.transAxes)
    ax_h.set_yticks([]); ax_h.tick_params(labelsize=6)
    ax_h.set_xlabel("null best-support (grey) vs this part (blue)", fontsize=6)


def fig_tiles(cd, fname, role, res_by_id, out: Path, cfg):
    ids = [pid for pid, c in cd.ctxs.items() if c.surface is not None]
    ncol = 4
    nrow = int(np.ceil(len(ids) / ncol))
    fig = plt.figure(figsize=(3.2 * ncol, 3.25 * nrow + 0.5))
    gs = fig.add_gridspec(2 * nrow, ncol, height_ratios=[3, 0.8] * nrow, hspace=0.75, wspace=0.12)
    for i, pid in enumerate(ids):
        r, c = divmod(i, ncol)
        _tile(fig.add_subplot(gs[2 * r, c]), fig.add_subplot(gs[2 * r + 1, c]), cd, fname, cd.ctxs[pid], res_by_id[pid])
    tag = "TUNING SOURCE (intact photo; also used for calibration in D45)" if role.startswith("tuning") else "HELD-OUT"
    fig.suptitle(f"C. M3 structure: CAD outline over the photo's Canny edge map at the best constrained offset - {cd.key}/{fname}  [{tag}]",
                 fontsize=9, y=0.998)
    _legend(fig, y=0.972)
    fig.subplots_adjust(top=0.9, bottom=0.03, left=0.02, right=0.99)
    fig.savefig(out / f"fig_C_m3_{cd.key}_{Path(fname).stem}.png", dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------------- D. scribble
def forensics_scribble(cases, cfg, out: Path, all_res, seed):
    cd = cases[0]
    rows = []
    want = [("BG_00.png", [22, 23, 24, 25, 26, 6, 7, 8, 9, 10]), ("BG_00_TestImage.png", [24, 10]),
            ("BG_00_TestImage2.png", [24, 10]), ("BG_00_TestImage3.png", [25, 7])]
    for fname, ids in want:
        for pid in ids:
            rows.append(point_stats(cd, fname, pid, all_res[("main", fname)][pid], cfg))
    write_csv(out / "tables" / "D_contour_support_statistics.csv", rows)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    for r, fname in enumerate(("BG_00.png", "BG_00_TestImage3.png")):
        pid = 25
        ctx, res = cd.ctxs[pid], all_res[("main", fname)][pid]
        box = _crop_box(ctx, 40)
        ed = res.detail["ed"]
        img = cd.image(fname)
        cols = _status_colors(res)
        ax = axes[r, 0]
        ax.imshow(img[box[1]:box[3], box[0]:box[2]], extent=(box[0], box[2], box[3], box[1]))
        ax.scatter(res.sel_pts[:, 0], res.sel_pts[:, 1], s=6, c=list(cols), linewidths=0)
        ax.set_title(f"{fname}: photo, outline at best offset", loc="left"); ax.set_xticks([]); ax.set_yticks([])
        ax = axes[r, 1]
        _edge_img(ax, ed, box)
        sup_comps = set(int(x) for x in res.detail["comp"][res.hit_mask] if x > 0)
        sub = ed.comp_near
        ys, xs = np.nonzero((ed.edges > 0))
        inbox = (xs + ed.x0 >= box[0]) & (xs + ed.x0 < box[2]) & (ys + ed.y0 >= box[1]) & (ys + ed.y0 < box[3])
        ys, xs = ys[inbox], xs[inbox]
        comp_ids = sub[ys, xs]
        is_sup = np.isin(comp_ids, list(sup_comps))
        ax.scatter(xs[is_sup] + ed.x0, ys[is_sup] + ed.y0, s=1.5, color=BLUE, label="edge components that supply ≥1 oriented hit", linewidths=0)
        ax.scatter(res.sel_pts[:, 0], res.sel_pts[:, 1], s=6, c=list(cols), linewidths=0)
        ax.set_title(f"edges; {len(sup_comps)} edge component(s) supply oriented hits", loc="left")
        ax.set_xticks([]); ax.set_yticks([])
        ax = axes[r, 2]
        err = res.detail["ang_err_deg"][res.detail["near"]]
        ax.hist(err, bins=np.arange(0, 91, 5), color=GREY)
        ax.axvline(cfg.structure.ori_tol_deg, color=BLUE, lw=1.4)
        ax.set_xlabel("orientation error of nearby edges vs CAD contour normal (deg); blue = tolerance")
        ax.set_title(f"{int(res.detail['near'].sum())} of {len(res.hit_mask)} points have an edge nearby", loc="left")
        ax = axes[r, 3]
        for c, col in enumerate(cols):
            ax.add_patch(plt.Rectangle((c, 0), 1, 1, color=col, lw=0))
        ax.set_xlim(0, len(cols)); ax.set_ylim(0, 1); ax.set_yticks([])
        ax.set_xlabel("position along the CAD outline (arc length order)")
        st = point_stats(cd, fname, pid, res, cfg)
        ax.set_title(f"oriented hits {st['frac_oriented_hit']:.2f} | in arcs {st['frac_in_arcs']:.2f} | longest arc {st['longest_arc_frac']:.2f} | runs {st['n_supported_runs']}", loc="left")
    _legend(fig, y=0.955)
    fig.suptitle("D. Head id 25: intact (BG_00, top) vs scribbled (TestImage3, bottom) - what the outline-support score actually sees", fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig_D_scribble_forensics.png", dpi=130)
    plt.close(fig)
    (out / "tables" / "D_contour_support_statistics.md").write_text(md_table(rows, [
        "image", "id", "name", "expected", "frac_near_any_orientation", "frac_oriented_hit", "frac_in_arcs",
        "longest_arc_frac", "n_supported_runs", "n_edge_components_supplying_hits", "median_orientation_err_deg",
        "roi_edge_px_per_1000px", "roi_edges_unexplained_by_contour"]))


# --------------------------------------------------------------------------------- E. TestCase2
def analysis_testcase2(cases, cfg, out: Path, all_res, seed):
    cd = cases[1]
    fname = "BG_00.png"
    rgb = cd.image(fname)
    tf = global_transforms(cd, fname, cfg)[primary_mode(cfg)][0]
    ids = [15, 19, 28, 29, 30, 31]
    tol = np.deg2rad(cfg.structure.ori_tol_deg)
    rows = []
    fig, axes = plt.subplots(len(ids), 3, figsize=(11, 3.1 * len(ids)))
    for r, pid in enumerate(ids):
        ctx, res = cd.ctxs[pid], all_res[("testcase2", fname)][pid]
        off = tf.offset_at(*ctx.part.centroid)
        ed = res.detail["ed"]
        box = _crop_box(ctx, 40)
        # contour points adjacent to another visible part (occlusion boundary)
        x0, y0, x1, y1 = ctx.win
        other = ((cd.lab[y0:y1, x0:x1] > 0) & (cd.lab[y0:y1, x0:x1] != pid)).astype(np.uint8)
        other = cv2.dilate(other, np.ones((9, 9), np.uint8)) > 0
        q = np.rint(ctx.pts - [x0, y0]).astype(int)
        shared = other[np.clip(q[:, 1], 0, other.shape[0] - 1), np.clip(q[:, 0], 0, other.shape[1] - 1)]
        sup = res.hit_mask
        # wide-window support map at the selected rotation
        g = np.arange(-30, 31, 1.0)
        sx, sy = np.meshgrid(g, g)
        shifts = np.stack([sx.ravel(), sy.ravel()], 1).astype(np.float32)
        N = len(ctx.pts)
        arc_L = max(3, int(round(cfg.structure.arc_min_frac * N)))
        sm, _, _ = _evaluate(ed, ctx.pts, ctx.ang, ctx.part.centroid, off, shifts, np.float32([res.theta]), ctx.tau, tol, arc_L)
        M = sm["ori"].reshape(len(g), len(g))
        jj, ii = np.unravel_index(np.argmax(M), M.shape)
        win_mask = np.hypot(sx, sy) <= ctx.r_win
        rows.append({"id": pid, "name": ctx.part.name[:14], "expected": expected_label(cd, fname, pid),
                     "S_ori_in_window": res.variants["ori"]["S"], "S_ori_wide_window_best": float(M.max()),
                     "wide_best_dx": float(g[ii]), "wide_best_dy": float(g[jj]),
                     "null_mean": res.variants["ori"]["null_mean"], "null_std": res.variants["ori"]["null_std"],
                     "p": res.variants["ori"]["p"], "z": res.variants["ori"]["z"],
                     "contour_frac_on_occlusion_boundary": float(shared.mean()),
                     "S_on_free_points": float(sup[~shared].mean()) if (~shared).any() else float("nan"),
                     "S_on_boundary_points": float(sup[shared].mean()) if shared.any() else float("nan"),
                     "diameter_px": ctx.part.diameter, "window_px": ctx.r_win, "match_gate": res.gate})
        ax = axes[r, 0]
        ax.imshow(rgb[box[1]:box[3], box[0]:box[2]], extent=(box[0], box[2], box[3], box[1]))
        ax.scatter(res.sel_pts[:, 0], res.sel_pts[:, 1], s=6, c=list(_status_colors(res)), linewidths=0)
        ax.set_title(f"id {pid} {ctx.part.name[:10]} [{expected_label(cd, fname, pid)}]  S={res.variants['ori']['S']:.2f}", loc="left", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax = axes[r, 1]
        im = ax.imshow(M, extent=(-30.5, 30.5, 30.5, -30.5), vmin=0, vmax=0.8, cmap="Blues")
        th = np.linspace(0, 2 * np.pi, 100)
        ax.plot(ctx.r_win * np.cos(th), ctx.r_win * np.sin(th), color=ORANGE, lw=1.2, label=f"search window r={ctx.r_win:.0f}px")
        ax.plot(res.shift[0], res.shift[1], "o", color=INK, ms=4, label="selected")
        ax.plot(g[ii], g[jj], "x", color=INK, ms=6, label="wide-window maximum")
        ax.set_title(f"support S vs offset (θ={res.theta:+.0f}°)\nwide max {M.max():.2f} at ({g[ii]:+.0f},{g[jj]:+.0f})", loc="left", fontsize=7.5)
        if r == 0:
            ax.legend(fontsize=6, loc="lower right")
        ax = axes[r, 2]
        ns = res.null_samples.get("ori", [])
        ax.hist(ns, bins=np.linspace(0, 1, 21), color=GREY)
        ax.axvline(res.variants["ori"]["S"], color=BLUE, lw=1.6)
        ax.set_yticks([]); ax.set_xlim(0, 1)
        ax.set_title(f"null {_fmt(res.variants['ori']['null_mean'])}±{_fmt(res.variants['ori']['null_std'])}  p={_fmt(res.variants['ori']['p'])}", loc="left", fontsize=8)
    axes[0, 0].figure.suptitle("E. TestCase2 [HELD-OUT]: contour at best offset | support-vs-offset map | null distribution", fontsize=9, y=0.999)
    _legend(fig, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out / "fig_E_testcase2_part15_vs_part30.png", dpi=120)
    plt.close(fig)
    write_csv(out / "tables" / "E_testcase2_diagnostics.csv", rows)

    # sensitivity grid (diagnostic only; no setting is selected from it)
    srows = []
    for m in (0.5, 0.75, 1.0, 1.5):
        for tol_deg in (10, 15, 25):
            c2 = copy.deepcopy(cfg)
            c2.structure.tau_frac *= m; c2.structure.tau_min_px *= m; c2.structure.tau_max_px *= m
            c2.structure.ori_tol_deg = tol_deg
            row = {"tau_multiplier": m, "ori_tol_deg": tol_deg}
            for pid in ids:
                ctx = build_context(cd.part(pid), cd.parts, cd.lab, c2)
                r_ = run_structure(ctx, ctx.crop(rgb), tf.offset_at(*ctx.part.centroid), c2, cfg.synth.seed)
                row[f"S_{pid}"] = r_.variants["ori"]["S"]
                row[f"z_{pid}"] = r_.variants["ori"]["z"]
            srows.append(row)
    write_csv(out / "tables" / "E_testcase2_sensitivity.csv", srows)
    (out / "tables" / "E_testcase2_sensitivity.md").write_text(
        "S_ori (support fraction) by edge tolerance multiplier x orientation tolerance. Parts: 15,19 (left-edge bolts, "
        "expected present), 28,29 (plate bolts present), 30,31 (empty holes).\n\n"
        + md_table(srows, ["tau_multiplier", "ori_tol_deg"] + [f"S_{p}" for p in ids]))
