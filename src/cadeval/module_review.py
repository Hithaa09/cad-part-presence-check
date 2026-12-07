"""Phase 3a module review: each evidence cue evaluated ON ITS OWN, first on seeded synthetic edits (tuning
set, source = intact main photo only), then shown on the held-out real images WITHOUT any threshold.

    python -m cadeval.module_review --data ~/Downloads/AI_sample_CAD --out outputs/module_review

Nothing here combines cues or sets a tolerance (D34, D38). AUC is a rank statistic used only to describe how
well one cue orders present above absent in its PRE-DECLARED direction (AUC 1 = perfect, 0.5 = none,
< 0.5 = the cue moves the opposite way).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from cadcheck.config import load_config
from cadcheck.evidence.change import CHANGE_CUES, change_cues
from cadcheck.dataset import read_rgb
from cadcheck.evidence.relative import cad_expected, relative_cues, sibling_median, type_key
from cadcheck.evidence.structure import run_structure
from cadcheck.evidence.surface import CUE_DIRECTION, appearance_cues

from . import figs_module as FM
from . import synth as S
from .common import expected_label, global_transforms, load_cases, md_table, primary_mode, write_csv
from .interim_review import m3_rows

log = logging.getLogger("cadeval.module")

M2_CUES = list(CUE_DIRECTION)
M1_CUES = list(CHANGE_CUES)
M3_CUES = ["S_ori", "z", "S_plain", "z_plain", "S_arc", "z_arc", "S_gm", "z_gm"]
# present-like direction: M2 as declared in surface.py; M1 (change): low change = present-like; M3: high support
DIRECTION = {**CUE_DIRECTION, **{c: -1 for c in M1_CUES}, **{c: +1 for c in M3_CUES}}
MODULE = {**{c: "M2 appearance" for c in M2_CUES}, **{c: "M1 change" for c in M1_CUES},
          **{c: "M3 structure" for c in M3_CUES}}
ALL_CUES = M2_CUES + M1_CUES + M3_CUES
REL_CUES = [f"{c}__sib" for c in M2_CUES] + [f"{c}__cad" for c in M2_CUES]


def dirn(cue):
    return DIRECTION[cue.split("__")[0]]


def module_of(cue):
    if cue in MODULE:
        return MODULE[cue]
    return "M2 rel: sibling median" if cue.endswith("__sib") else "M2 rel: CAD expected"


def _m3_fields(r, ctx):
    v = r.variants
    return {"S_ori": v["ori"]["S"], "z": v["ori"]["z"], "p": v["ori"]["p"], "S_plain": v["plain"]["S"],
            "z_plain": v["plain"]["z"], "S_arc": v["arc"]["S"], "z_arc": v["arc"]["z"], "S_gm": v["gm"]["S"],
            "z_gm": v["gm"]["z"], "shift_dx": r.shift[0], "shift_dy": r.shift[1],
            "shift_norm": float(np.hypot(*r.shift)), "m3_gate": r.gate}


def collect_synth(cd, cfg, seed, cache: Path | None):
    """Evaluate every module on every synthetic edit of the INTACT main photo (tuning set)."""
    if cache and cache.exists():
        log.info("reusing cached synthetic evaluation %s", cache)
        return json.loads(cache.read_text())
    rgb = cd.image("BG_00.png")
    offs, place = S.placements(cd, "BG_00.png", cfg, seed)
    rows, t0, n = [], time.time(), 0
    for s in S.generate(cd, "BG_00.png", cfg, place, rgb):
        ctx, off = cd.ctxs[s.part_id], offs[s.part_id]
        row = {"set": "tuning_synthetic", "id": s.part_id, "name": ctx.part.name[:22], "edit": s.edit, "rep": s.rep,
               "klass": s.klass, "changed": s.changed, "params": json.dumps(s.params, default=float),
               "place_dx": place[s.part_id][0] - off[0], "place_dy": place[s.part_id][1] - off[1]}
        a = appearance_cues(ctx, s.img, off, cfg)
        row.update({k: a[k] for k in M2_CUES}); row.update({"n_core": a["n_core"], "n_ann": a["n_ann"], "m2_reason": a["reason"]})
        c = change_cues(ctx, s.img, s.ref, off, cfg)
        row.update({k: c[k] for k in M1_CUES}); row["m1_reason"] = c["reason"]
        row.update(_m3_fields(run_structure(ctx, s.img, off, cfg, seed), ctx))
        rows.append(row)
        n += 1
        if n % 40 == 0:
            log.info("  synthetic %d done (%.0fs)", n, time.time() - t0)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows, default=float))
    return rows


def collect_heldout(cases, cfg, seed):
    """Same cues on the real images. M1 only where an intact reference photo exists (main case)."""
    rows = []
    ref_img = None
    for cd in cases:
        for fname, role in cd.images:
            rgb = cd.image(fname)
            has_ref = cd.key == "main"
            for mode in ("translation", "scaled"):
                tf = global_transforms(cd, fname, cfg)[mode][0]
                tf_ref = global_transforms(cd, "BG_00.png", cfg)[mode][0] if has_ref else None
                m3, _ = m3_rows(cd, fname, role, cfg, mode, seed)
                m3 = {r["id"]: r for r in m3}
                for pid, ctx in cd.ctxs.items():
                    off = tf.offset_at(*ctx.part.centroid)
                    row = {"set": "tuning_source_intact" if (role.startswith("tuning")) else "held_out",
                           "case": cd.key, "image": fname, "transform": mode, "id": pid, "name": ctx.part.name[:22],
                           "expected": expected_label(cd, fname, pid)}
                    a = appearance_cues(ctx, ctx.crop(rgb), off, cfg)
                    row.update({k: a[k] for k in M2_CUES}); row["m2_reason"] = a["reason"]
                    if has_ref and fname != "BG_00.png":
                        refw = ctx.crop(cd.image("BG_00.png"))
                        c = change_cues(ctx, ctx.crop(rgb), refw, tf_ref.offset_at(*ctx.part.centroid), cfg)
                        row.update({k: c[k] for k in M1_CUES}); row["m1_reason"] = c["reason"]
                    else:
                        row.update({k: float("nan") for k in M1_CUES}); row["m1_reason"] = "NO_REFERENCE"
                    r3 = m3[pid]
                    row.update({k: r3[kk] for k, kk in (("S_ori", "S_ori"), ("z", "z"), ("p", "p"), ("S_plain", "S_plain"),
                                                         ("z_plain", "z_plain"), ("S_arc", "S_arc"), ("z_arc", "z_arc"),
                                                         ("S_gm", "S_gm"), ("z_gm", "z_gm"), ("shift_norm", "shift_norm"))})
                    row["m3_gate"] = r3["match_gate"]
                    rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------
def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie) for 1-D arrays (Mann-Whitney), NaNs dropped."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


COLUMNS = [("flat_paint", "flat paint"), ("inpaint", "inpaint"), ("texture_swap", "texture swap"),
           ("scribble_dense", "scribble (dense)"), ("hole", "hole"), ("scribble_mid", "scribble (mid)*"), ("scribble_partial", "scribble (partial)*"),
           ("ALL_ABSENT", "all absent edits"), ("rotate>abs", "rotated vs absent"), ("shift>abs", "shifted vs absent"),
           ("unchanged>abs", "unchanged vs absent")]


def auc_matrix(rows, cues=None):
    """AUC per cue per absent-edit type. Positive class = present-like (declared direction applied)."""
    def sel(f):
        return [r for r in rows if f(r)]
    pres = sel(lambda r: r["klass"] == "present")
    absn = sel(lambda r: r["klass"] == "absent")
    unch = sel(lambda r: r["klass"] == "present" and not r["changed"])
    out = []
    for cue in (cues or ALL_CUES):
        d = dirn(cue)
        sc = lambda rs: [d * r[cue] for r in rs]
        row = {"module": module_of(cue), "cue": cue, "declared_direction": "+" if d > 0 else "-"}
        for key, _ in COLUMNS:
            if key in S.ABSENT_EDITS or key in S.AMBIGUOUS_EDITS:
                neg = sel(lambda r, k=key: r["edit"] == k)
                row[key] = auc(sc(pres), sc(neg))
            elif key == "ALL_ABSENT":
                row[key] = auc(sc(pres), sc(absn))
            elif key == "rotate>abs":
                row[key] = auc(sc(sel(lambda r: r["edit"] == "rotate")), sc(absn))
            elif key == "shift>abs":
                row[key] = auc(sc(sel(lambda r: r["edit"] == "shift")), sc(absn))
            else:
                row[key] = auc(sc(unch), sc(absn))
        out.append(row)
    return out


def paired_movement(rows):
    """Per cue per edit: in how many parts does the cue move toward 'absent' relative to the SAME part intact?
    (Diagnostic of sensitivity only: it needs the intact reading, which the reference-free path does not have.)"""
    base = {r["id"]: r for r in rows if r["edit"] == "none"}
    out = []
    for cue in ALL_CUES:
        d = DIRECTION[cue]
        row = {"module": MODULE[cue], "cue": cue}
        for e in S.ABSENT_EDITS + S.AMBIGUOUS_EDITS + ("rotate", "shift"):
            moved = tot = 0
            for pid, b in base.items():
                vals = [d * (r[cue] - b[cue]) for r in rows if r["id"] == pid and r["edit"] == e and np.isfinite(r[cue])]
                if vals and np.isfinite(b[cue]):
                    tot += 1
                    moved += int(np.mean(vals) < 0)
            row[e] = f"{moved}/{tot}"
        out.append(row)
    return out


def class_summary(rows):
    groups = {"present (7 edits)": lambda r: r["klass"] == "present",
              "paint/inpaint/texture": lambda r: r["edit"] in ("flat_paint", "inpaint", "texture_swap"),
              "scribble dense": lambda r: r["edit"] == "scribble_dense",
              "scribble mid": lambda r: r["edit"] == "scribble_mid",
              "scribble partial": lambda r: r["edit"] == "scribble_partial",
              "hole": lambda r: r["edit"] == "hole"}
    out = []
    for cue in ALL_CUES:
        row = {"module": MODULE[cue], "cue": cue}
        for g, f in groups.items():
            v = np.array([r[cue] for r in rows if f(r)], float)
            v = v[np.isfinite(v)]
            row[g] = f"{np.median(v):.2f} [{np.percentile(v, 25):.2f}, {np.percentile(v, 75):.2f}]" if len(v) else "n/a"
        out.append(row)
    return out



def attach_relative(rows, sib_values, types, cad, min_n):
    """Add <cue>__sib / <cue>__cad to rows. sib_values: {part id: cue dict} of the image the siblings come from."""
    for r in rows:
        pid = r["id"]
        sm = {c: sibling_median(c, pid, sib_values, types, min_n)[0] for c in M2_CUES}
        r.update(relative_cues(r, sm, cad.get(pid, {})))
        r["sib_n"] = sibling_median(M2_CUES[0], pid, sib_values, types, min_n)[1]


def sibling_breakdown(syn, types, seed, cues=("dL", "specular_frac", "log_grad_ratio"),
                      edits=("flat_paint", "scribble_dense", "hole"), fracs=(0.0, 0.25, 0.5, 0.75), reps=3):
    """Where does the same-type median break down? Edit a growing share of the SIBLINGS too (same edit) and
    measure how well the relative cue still separates intact from edited target (AUC, declared direction).
    Siblings are the other parts of the same type in the synthetic image; absolute AUC on the same samples is the baseline."""
    val = {(r["id"], r["edit"], r["rep"]): r for r in syn}
    intact = {r["id"]: r for r in syn if r["edit"] == "none"}
    groups = {}
    for pid in intact:
        groups.setdefault(types[pid], []).append(pid)
    out = []
    for tname, ids in groups.items():
        n = len(ids)
        if n < 4:
            continue
        for f in fracs:
            k = int(round(f * (n - 1)))
            for cue in cues:
                d = DIRECTION[cue]
                pos, neg, pos_a, neg_a = [], [], [], []   # d * (target - sibling median) for intact / edited targets
                for t in ids:
                    others = [q for q in ids if q != t]
                    for ei, e in enumerate(edits):
                        for rep in range(reps):
                            rng = np.random.default_rng([seed, t, k, rep, ei])
                            A = set(rng.choice(others, size=k, replace=False).tolist()) if k else set()
                            vals = [val[(q, e, rep)][cue] if q in A else intact[q][cue] for q in others]
                            vals = [v for v in vals if np.isfinite(v)]
                            if not vals:
                                continue
                            med = float(np.median(vals))
                            pos.append(d * (intact[t][cue] - med)); neg.append(d * (val[(t, e, rep)][cue] - med))
                            pos_a.append(d * intact[t][cue]); neg_a.append(d * val[(t, e, rep)][cue])
                out.append({"type": tname, "n_parts": n, "siblings_edited": k, "frac_siblings_absent": k / (n - 1), "cue": cue,
                            "auc_relative_sibling": auc(pos, neg), "auc_absolute_same_samples": auc(pos_a, neg_a),
                            "median_rel_intact": float(np.median(pos)) * d, "median_rel_edited": float(np.median(neg)) * d})
    return out


def _read_rows(path: Path):
    import csv
    def conv(v):
        if v in ("True", "False"):
            return v == "True"
        try:
            f = float(v)
            return int(f) if v.lstrip("-").isdigit() else f
        except ValueError:
            return v
    return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(open(path))]


def run(data: Path, out: Path, cfg_path=None, reuse=False):
    t0 = time.time()
    cfg = load_config(cfg_path)
    seed = cfg.synth.seed
    root = Path(__file__).resolve().parents[2]
    cases = load_cases(data, cfg, root / "eval" / "ground_truth.json")
    main = cases[0]
    tab = out / "tables"
    log.info("synthetic set (tuning; seed %d)", seed)
    f_csv, h_csv = out / "tables" / "F_synthetic_all_samples.csv", out / "tables" / "H_real_images_per_part.csv"
    syn = _read_rows(f_csv) if (reuse and f_csv.exists()) else collect_synth(main, cfg, seed, None)
    min_n = cfg.relative.min_siblings
    cad = {cd.key: {pid: cad_expected(c, read_rgb(cd.case.cad_path), cfg) for pid, c in cd.ctxs.items()} for cd in cases}
    types = {cd.key: {pid: type_key(c.part.name) for pid, c in cd.ctxs.items()} for cd in cases}
    attach_relative(syn, {r["id"]: r for r in syn if r["edit"] == "none"}, types["main"], cad["main"], min_n)
    write_csv(tab / "F_synthetic_all_samples.csv", syn)
    log.info("held-out + tuning-source real images")
    held = _read_rows(h_csv) if (reuse and h_csv.exists()) else collect_heldout(cases, cfg, seed)
    for cd in cases:
        for fname, _ in cd.images:
            for mode in ("translation", "scaled"):
                grp = [r for r in held if r["case"] == cd.key and r["image"] == fname and r["transform"] == mode]
                attach_relative(grp, {r["id"]: r for r in grp}, types[cd.key], cad[cd.key], min_n)
                for r in grp:   # evaluation-only column (reads expected labels; never used by cadcheck)
                    r["sib_n_absent_expected"] = sum(1 for q in grp if q["id"] != r["id"] and types[cd.key][q["id"]] == types[cd.key][r["id"]]
                                                     and q["expected"] in ("absent", "absent_or_uncertain"))
    write_csv(tab / "H_real_images_per_part.csv", held)
    am_rel = auc_matrix(syn, REL_CUES)
    write_csv(tab / "G4_auc_relative_cues.csv", am_rel)
    (tab / "G4_auc_relative_cues.md").write_text(
        "RELATIVE cue candidates (not adopted rules, D40). Same AUC convention. sib = minus median of same-type siblings "
        "(intact siblings in the synthetic image); cad = minus the same cue on the CAD rendering.\n\n"
        + md_table(am_rel, ["module", "cue"] + [k for k, _ in COLUMNS]))
    bd = sibling_breakdown(syn, types["main"], seed, reps=cfg.synth.reps)
    write_csv(tab / "G5_sibling_median_breakdown.csv", bd)
    (tab / "G5_sibling_median_breakdown.md").write_text(
        "Relative-to-sibling-median value for INTACT vs EDITED targets when a share of the same-type siblings is edited too (flat paint, dense scribble, hole pooled). The median_rel_edited column drifting toward 0 is the breakdown: the part no longer looks different from its siblings. Pooled AUC barely moves because both targets share the same median, so it is NOT a breakdown measure.\n\n"
        + md_table(bd, ["type", "n_parts", "frac_siblings_absent", "cue", "median_rel_intact", "median_rel_edited",
                      "auc_relative_sibling", "auc_absolute_same_samples"]))

    am = auc_matrix(syn)
    write_csv(tab / "G_auc_by_cue_and_edit.csv", am)
    (tab / "G_auc_by_cue_and_edit.md").write_text(
        "AUC in the declared present-like direction (1 = perfect, 0.5 = no information, <0.5 = reversed).\n"
        "Synthetic edits of the intact main photo only (tuning set). *partial scribble is ambiguous by design.\n\n"
        + md_table(am, ["module", "cue", "declared_direction"] + [k for k, _ in COLUMNS]))
    pm = paired_movement(syn)
    write_csv(tab / "G2_paired_movement.csv", pm)
    (tab / "G2_paired_movement.md").write_text(
        "Parts (out of those evaluable) whose cue moves toward 'absent' vs the same part intact.\n\n"
        + md_table(pm, ["module", "cue"] + list(S.ABSENT_EDITS + S.AMBIGUOUS_EDITS + ("rotate", "shift"))))
    cs = class_summary(syn)
    write_csv(tab / "G3_cue_summary_by_class.csv", cs)
    (tab / "G3_cue_summary_by_class.md").write_text("median [IQR] of each cue by edit class (synthetic).\n\n"
                                                    + md_table(cs, list(cs[0].keys())))
    # held-out tables per image (no thresholds)
    prim = primary_mode(cfg)
    md = ["Raw cue values per part (no thresholds). `expected` comes from eval/ground_truth.json (evaluation only). "
          "R1: the author has seen these edits, so these tables are optimistic.\n"]
    for (case, image), grp in _group(held, prim):
        md.append(f"### {case} / {image}  ({grp[0]['set']}, transform={prim})\n")
        md.append(md_table(grp, ["id", "name", "expected", "dL", "dChroma", "specular_frac", "dark_frac", "log_grad_ratio",
                                 "lbp_chi2", "hist_dist", "ssim_loss_norm", "edge_change", "S_ori", "z", "m3_gate"]))
        md.append("")
    md.append("\n## Relative candidates per part (real images, no thresholds)\n")
    for (case, image), grp in _group(held, prim):
        md.append(f"### {case} / {image}  ({grp[0]['set']}, transform={prim})\n")
        md.append(md_table(grp, ["id", "name", "expected", "sib_n", "sib_n_absent_expected", "dL", "dL__sib", "dL__cad",
                                 "specular_frac", "specular_frac__sib", "specular_frac__cad", "log_grad_ratio__sib",
                                 "log_grad_ratio__cad"]))
        md.append("")
    (tab / "H_real_images_per_part.md").write_text("\n".join(md))

    log.info("figures")
    FM.fig_gallery(main, cfg, out)
    FM.fig_cue_diagnostics(cases, cfg, out, seed)
    FM.fig_auc(am, out)
    FM.fig_distributions(syn, held, prim, out)
    FM.fig_m3_failures(syn, held, prim, out)
    FM.fig_relative(am, am_rel, bd, held, prim, out)
    log.info("module review done in %.0fs -> %s", time.time() - t0, out)
    return syn, held


def _group(rows, mode):
    seen = {}
    for r in rows:
        if r["transform"] == mode:
            seen.setdefault((r["case"], r["image"]), []).append(r)
    return seen.items()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "Downloads" / "AI_sample_CAD"))
    ap.add_argument("--out", default="outputs/module_review")
    ap.add_argument("--config", default=None)
    ap.add_argument("--reuse-cache", action="store_true", help="rebuild derived tables/figures from the saved F/H csv files (no re-evaluation)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(Path(a.data), Path(a.out), a.config, a.reuse_cache)


if __name__ == "__main__":
    main()
