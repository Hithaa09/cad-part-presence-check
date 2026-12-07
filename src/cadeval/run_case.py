"""Run the frozen classifier on ONE case folder and write highlighted images plus a per-part table (option B, D54).

    cd code
    PYTHONPATH=src python -m cadeval.run_case --case <folder> --out <output folder>

The folder holds one parts JSON, one segmentation mask, one CAD render and one or more real photographs (file names do not matter; roles are
found from content, D27). Output, per photo: `<photo>_noref_sidebyside.png`, `<photo>_noref_photo.png` and `parts_<photo>.csv` (id, part name,
status, reasons, flags). The classifier is exactly the one behind every result in the README (`src/cadcheck/`, unchanged); no ground truth,
file name or part name is used for any decision. With 3 or more photographs `--with-reference` also uses the one inferred to be intact as a
reference photo (optional second path, D19/D20).

Input preparation (before the classifier, never changes a decision rule):
  * a JPEG stored sideways with an EXIF orientation tag is turned upright (the reader does not apply the tag);
  * a photo or CAD render whose pixel size differs from the mask but has the same aspect ratio (within 2 per cent) is resized to the mask size;
    any other size mismatch is reported and the file is left out, as before.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from cadcheck.align import estimate_global_transform
from cadcheck.config import load_config
from cadcheck.dataset import IMAGE_EXT, DatasetError, decode_mask, discover_case, infer_reference, parse_parts_json, read_raw
from cadcheck.pipeline import analyze
from cadcheck.parts import extract_parts, label_image
from cadcheck.context import build_context

from .common import CaseData
from .evaluate import PATH_NAME, PKEY, frozen_hash
from .plain_images import render_plain

log = logging.getLogger("cadeval.run_case")
ASPECT_TOL = 0.02


def prepare(case_dir: Path, work: Path):
    """Build a working folder of links/copies: EXIF-upright JPEGs, photos resized to the mask size when only the scale differs. Returns (notes, names)."""
    files = sorted(p for p in case_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    jsons = [(p, parse_parts_json(p)) for p in files if p.suffix.lower() == ".json"]
    jsons = [(p, r) for p, r in jsons if r]
    if len(jsons) != 1:
        raise DatasetError(f"{case_dir}: expected exactly one parts JSON (a .json with a list of Name/StencilValue entries), found {len(jsons)}. "
                           "One case per folder, please.")
    valid = {m.id for m in jsons[0][1][1]}
    images = [p for p in files if p.suffix.lower() in IMAGE_EXT]
    mask_shape, others, notes, names = None, [], [], {}
    for p in images:
        if decode_mask(read_raw(p), valid) is not None:
            if mask_shape is not None:
                raise DatasetError(f"{case_dir}: more than one segmentation mask found ({p.name}); one case per folder, please.")
            mask_shape = read_raw(p).shape[:2]
            os.symlink(p.resolve(), work / p.name); names[p.name] = p.name
        else:
            others.append(p)
    os.symlink(jsons[0][0].resolve(), work / jsons[0][0].name)
    if mask_shape is None:
        raise DatasetError(f"{case_dir}: no segmentation mask found (an image whose pixel values are the part ids listed in the JSON).")
    for p in others:
        with Image.open(p) as im:
            orient = im.getexif().get(0x0112, 1)
            arr = np.array(ImageOps.exif_transpose(im).convert("RGB")) if orient not in (0, 1) else None
        if orient not in (0, 1):
            notes.append(f"{p.name}: EXIF orientation {orient} applied (turned upright)")
        if arr is None:
            arr = read_raw(p)
            arr = arr if arr.ndim == 3 else np.stack([arr] * 3, 2)
            arr = arr[..., :3]
            shape = arr.shape[:2]
            if shape == mask_shape:
                os.symlink(p.resolve(), work / p.name); names[p.name] = p.name
                continue
        shape = arr.shape[:2]
        h, w = mask_shape
        if shape != mask_shape:
            if abs((shape[0] / shape[1]) / (h / w) - 1) > ASPECT_TOL:
                notes.append(f"{p.name}: size {shape[1]}x{shape[0]} does not match the mask {w}x{h} and the aspect ratio differs: left out")
                continue
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA if arr.shape[0] > h else cv2.INTER_CUBIC)
            notes.append(f"{p.name}: resized from {shape[1]}x{shape[0]} to the mask size {w}x{h}")
        out_name = p.stem + "__prepared.png"
        cv2.imwrite(str(work / out_name), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        names[out_name] = p.name
    return notes, names


def run(case_dir: Path, out: Path, photos=None, with_reference=False, note="", mode=None, prefix=""):
    cfg = load_config(None)
    mode = mode or cfg.align.model
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        notes, names = prepare(case_dir, work)
        for n in notes:
            log.info("input: %s", n)
        try:
            case = discover_case(work)
        except DatasetError as e:
            raise DatasetError(f"{e}. Input notes: {notes or 'none'}") from None
        parts = extract_parts(case.mask_ids, case.parts, cfg)
        lab = label_image(parts, case.mask_ids.shape)
        ctxs = {p.id: build_context(p, parts, lab, cfg) for p in parts if p.visible}
        reals = sorted(case.real_paths, key=lambda q: names.get(q.name, q.name))
        cd = CaseData("case", case, parts, lab, ctxs, [(p.name, "") for p in reals])
        label_of = {p.name: names.get(p.name, p.name) for p in reals}
        wanted = [p.name for p in reals if not photos or label_of[p.name] in photos or Path(label_of[p.name]).stem in photos]
        if not wanted:
            raise DatasetError(f"none of the requested photos {photos} was found; available: {sorted(label_of.values())}")
        scaled = mode == "scaled"
        ref_path, ref_conf, _ = infer_reference(case) if with_reference else (None, 0.0, None)
        if with_reference and ref_path is None:
            log.info("reference path needs at least 3 photographs in the folder; using the no-reference path only")
        tfs = {}
        for fname in set(wanted) | ({ref_path.name} if ref_path else set()):
            tfs[fname] = estimate_global_transform(cd.image(fname), cd.lab, cfg, scaled)
        ref = (cd.image(ref_path.name), tfs[ref_path.name]) if ref_path else None
        rows = []
        for fname in wanted:
            label = label_of[fname]
            shown = f"{prefix} / {label}" if prefix else label
            stem_base = f"{prefix}_{Path(label).stem}" if prefix else Path(label).stem
            use_ref = ref if (ref and fname != ref_path.name) else None
            recs = analyze(cd.parts, cd.ctxs, cd.image(fname), tfs[fname], cfg, cfg.synth.seed, use_ref)
            for path in ("noref", "reference"):
                if path == "reference" and use_ref is None:
                    continue
                method = ("no reference photo needed (real photo + CAD + mask + JSON only)" if path == "noref"
                          else f"also compared with the intact reference photo ({label_of[ref_path.name]})")
                s = render_plain(cd, cfg, fname, path, recs, tfs[fname], use_ref[0] if use_ref else None, use_ref[1] if use_ref else None,
                                 out, label=shown, method=method, note=note, stem_base=stem_base)
                log.info("%s: PRESENT %d, ABSENT %d, UNCERTAIN %d, NOT VISIBLE %d", s["image"], len(s["present"]), len(s["absent"]), len(s["uncertain"]), len(s["not_visible"]))
                summary.append(s)
            for r in recs:
                for path in ("noref", "reference"):
                    dec = r[PKEY[path]]
                    if dec is None or (path == "reference" and use_ref is None):
                        continue
                    rows.append({"photo": shown, "method": PATH_NAME[path], "id": r["id"], "part name": r["name"], "status": dec["status"],
                                 "reasons": ";".join(dec["reasons"]), "flags": ";".join(dec["flags"])})
            with open(out / f"parts_{stem_base}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows([x for x in rows if x["photo"] == shown])
    info = [f"classifier config {frozen_hash()} (decisions identical to the README results)", f"alignment model: {mode}",
            f"case folder: {case_dir.name}"] + [f"input note: {n}" for n in notes]
    (out / "RUN_INFO.txt").write_text("\n".join(info) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, help="folder with one JSON, one mask, one CAD render and the real photo(s)")
    ap.add_argument("--out", default=None, help="output folder (default: outputs/case_<folder name>)")
    ap.add_argument("--photo", action="append", help="only this photo (file name or stem); repeatable")
    ap.add_argument("--with-reference", action="store_true", help="also use the inferred intact reference photo (needs 3+ photographs)")
    ap.add_argument("--label", default="", help="case label shown before the photo name (e.g. TestCase2)")
    ap.add_argument("--note", default="", help="one line printed on every image")
    ap.add_argument("--alignment", choices=["translation", "scaled"], default=None, help="global alignment model (default: the configured one)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    case = Path(a.case).expanduser()
    out = Path(a.out) if a.out else Path("outputs") / f"case_{case.name}"
    try:
        run(case, out, a.photo, a.with_reference, a.note, a.alignment, a.label)
    except DatasetError as e:
        raise SystemExit(f"cannot use this folder: {e}")
    print(f"done: images and tables in {out}")


if __name__ == "__main__":
    main()
