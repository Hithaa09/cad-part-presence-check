"""Dataset adapter: discovers file roles from CONTENT, never from names (D27).

Roles:  parts JSON  |  segmentation mask  |  CAD render  |  real photograph(s).
Handles both layouts in the assignment data (different JSON keys / mask names /
resolutions) and different mask encodings (carrier channel is detected).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
log = logging.getLogger(__name__)

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CAD_IOU_MIN = 0.80  # non-black render pixels must overlap mask foreground at least this much


class DatasetError(RuntimeError):
    """Raised when roles cannot be determined unambiguously."""


@dataclass(frozen=True)
class PartMeta:
    id: int
    name: str


@dataclass
class Case:
    root: Path
    json_path: Path
    mask_path: Path
    cad_path: Path
    real_paths: list
    parts: list
    mask_ids: np.ndarray
    mask_channel: int
    role_report: list = field(default_factory=list)

    def load_rgb(self, path: Path) -> np.ndarray:
        return read_rgb(path)


def read_raw(path: Path) -> np.ndarray:
    """Read an image without altering palette/greyscale values; drop alpha."""
    with Image.open(path) as im:
        if im.mode in ("P", "L", "I", "I;16", "1"):
            return np.array(im)
        return np.array(im.convert("RGB"))


def read_rgb(path: Path) -> np.ndarray:
    arr = read_raw(path)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=2)
    return arr.astype(np.uint8) if arr.dtype != np.uint8 else arr


def parse_parts_json(path: Path):
    """Return (key, [PartMeta]) if the file looks like a stencil/parts map, else None."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data:
        return None
    for key, val in data.items():
        if (isinstance(val, list) and val and
                all(isinstance(v, dict) and "Name" in v and "StencilValue" in v for v in val)):
            metas = [PartMeta(int(v["StencilValue"]), str(v["Name"])) for v in val]
            ids = [m.id for m in metas]
            if len(set(ids)) != len(ids):
                raise DatasetError(f"{path}: duplicate StencilValue entries")
            if len(data) > 1:
                log.warning("%s has %d keys; using %r", path.name, len(data), key)
            return key, metas
    return None


def _unique_values(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.uint8:
        return np.flatnonzero(np.bincount(a.ravel(), minlength=256))
    return np.unique(a)


def decode_mask(arr: np.ndarray, valid_ids: set):
    """Return (ids_image, carrier_channel) if `arr` is a label mask for valid_ids, else None.

    A mask has values only in valid_ids plus 0, carried by exactly one channel
    (other channels all zero) or identically by all channels.
    """
    if arr.ndim == 2:
        vals = set(int(v) for v in _unique_values(arr))
        return (arr.astype(np.uint16), 0) if vals <= valid_ids | {0} else None
    nch = arr.shape[2]
    per = [set(int(v) for v in _unique_values(arr[..., c])) for c in range(nch)]
    nonzero_ch = [c for c in range(nch) if per[c] - {0}]
    if len(nonzero_ch) == 1 and per[nonzero_ch[0]] <= valid_ids | {0}:
        c = nonzero_ch[0]
        return arr[..., c].astype(np.uint16), c
    if len(nonzero_ch) == nch and all(np.array_equal(arr[..., 0], arr[..., c]) for c in range(1, nch)):
        if per[0] <= valid_ids | {0}:
            return arr[..., 0].astype(np.uint16), 0
    return None


def cad_evidence(rgb: np.ndarray, fg: np.ndarray) -> dict:
    """Numbers that separate a flat-shaded render from a photograph."""
    nonblack = rgb.max(axis=2) > 8
    union = (nonblack | fg).sum()
    iou = float((nonblack & fg).sum() / union) if union else 0.0
    exact_black = float((rgb.sum(axis=2) == 0).mean())
    sample = rgb[::16, ::16].reshape(-1, 3)
    colours = len({tuple(x) for x in sample[:20000]})
    return {"iou_nonblack_vs_mask": round(iou, 4), "exact_black_frac": round(exact_black, 3),
            "distinct_colours_in_sample": colours}


def discover_case(folder: str | Path) -> Case:
    """Find JSON, mask, CAD and real images in `folder` by inspecting content."""
    root = Path(folder)
    if not root.is_dir():
        raise DatasetError(f"not a folder: {root}")
    files = sorted(p for p in root.iterdir() if p.is_file() and not p.name.startswith("."))
    jsons = [(p, parse_parts_json(p)) for p in files if p.suffix.lower() == ".json"]
    jsons = [(p, r) for p, r in jsons if r]
    if len(jsons) != 1:
        raise DatasetError(f"{root}: expected exactly one parts JSON, found {len(jsons)}")
    json_path, (_, metas) = jsons[0]
    valid = {m.id for m in metas}

    report, masks, others = [], [], []
    for p in (f for f in files if f.suffix.lower() in IMAGE_EXT):
        arr = read_raw(p)
        dec = decode_mask(arr, valid)
        if dec is not None:
            masks.append((p, dec))
            report.append({"file": p.name, "role": "mask", "shape": arr.shape[:2],
                           "carrier_channel": dec[1], "values": sorted(int(v) for v in np.unique(dec[0]))[:6] + ["..."]})
        else:
            others.append((p, arr))
    if len(masks) != 1:
        raise DatasetError(f"{root}: expected exactly one mask image, found {len(masks)}")
    mask_path, (ids, channel) = masks[0]
    fg = ids > 0

    cads, reals = [], []
    for p, arr in others:
        rgb = arr if arr.ndim == 3 else np.stack([arr] * 3, axis=2)
        if rgb.shape[:2] != ids.shape:
            log.warning("%s: size %s differs from mask %s; excluded", p.name, rgb.shape[:2], ids.shape)
            report.append({"file": p.name, "role": "excluded (size mismatch)", "shape": rgb.shape[:2]})
            continue
        ev = cad_evidence(rgb, fg)
        role = "cad" if ev["iou_nonblack_vs_mask"] >= CAD_IOU_MIN else "real"
        (cads if role == "cad" else reals).append(p)
        report.append({"file": p.name, "role": role, "shape": rgb.shape[:2], **ev})
    if len(cads) != 1:
        raise DatasetError(f"{root}: expected exactly one CAD render, found {len(cads)}")
    if not reals:
        raise DatasetError(f"{root}: no real photograph found")
    return Case(root, json_path, mask_path, cads[0], reals, metas, ids, channel, report)


def infer_reference(case: Case, work_width: int = 504):
    """Optionally infer which real image is the intact reference.

    The reference is the real image with the smallest summed difference to all
    others (edits are local, so the unedited original is closest to everything).
    Needs >= 3 real images; returns (path|None, confidence, diff_matrix).
    """
    n = len(case.real_paths)
    if n < 3:
        return None, 0.0, None
    small = []
    for p in case.real_paths:
        g = read_rgb(p).mean(axis=2)
        step = max(1, g.shape[1] // work_width)
        small.append(g[::step, ::step])
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = float(np.abs(small[i] - small[j]).mean())
    tot = d.sum(axis=1)
    order = np.argsort(tot)
    conf = float(1.0 - tot[order[0]] / tot[order[1]]) if tot[order[1]] > 0 else 0.0
    return case.real_paths[int(order[0])], conf, d
