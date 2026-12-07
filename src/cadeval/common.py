"""Shared helpers for the interim review: case loading, ground-truth annotation, plotting style."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cadcheck.align import estimate_global_transform, sector_residuals  # noqa: E402
from cadcheck.context import build_context  # noqa: E402
from cadcheck.dataset import discover_case, read_rgb  # noqa: E402
from cadcheck.parts import extract_parts, label_image  # noqa: E402

# validated default palette, slots 1-3 (pass all-pairs CVD checks); text inks for light surface
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.titlesize": 8, "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


@dataclass
class CaseData:
    key: str
    case: object
    parts: list
    lab: np.ndarray
    ctxs: dict
    images: list                      # [(filename, role)]
    gt: dict = field(default_factory=dict)
    tf: dict = field(default_factory=dict)       # filename -> {"translation": tf, "scaled": tf}
    rgb: dict = field(default_factory=dict)

    def part(self, pid):
        return next(p for p in self.parts if p.id == pid)

    def image(self, fname):
        if fname not in self.rgb:
            self.rgb[fname] = read_rgb(self.case.root / fname)
        return self.rgb[fname]


def load_cases(data_root: Path, cfg, gt_path: Path):
    gt_all = json.loads(Path(gt_path).read_text())
    out = []
    for key, folder in (("main", data_root), ("testcase2", data_root / "TestCase2")):
        case = discover_case(folder)
        parts = extract_parts(case.mask_ids, case.parts, cfg)
        lab = label_image(parts, case.mask_ids.shape)
        ctxs = {p.id: build_context(p, parts, lab, cfg) for p in parts if p.visible}
        gt = gt_all[key]
        images = []
        for p in sorted(case.real_paths, key=lambda q: q.name):
            role = gt.get(p.name, {}).get("role", "unknown")
            images.append((p.name, role))
        out.append(CaseData(key, case, parts, lab, ctxs, images, gt))
    return out


def expected_label(cd: CaseData, fname: str, pid: int, is_surface: bool = False) -> str:
    """Evaluation-only label from eval/ground_truth.json (never used by cadcheck, see tests)."""
    g = cd.gt.get(fname, {})
    if pid in g.get("absent", []):
        return "absent"
    if pid in g.get("absent_or_uncertain", []):
        return "absent_or_uncertain"
    if pid in g.get("ambiguous", []):
        return "ambiguous"
    return "present"


def primary_mode(cfg) -> str:
    """Alignment model used for the primary tables/figures (config [align].model); both are always reported."""
    return cfg.align.model


def global_transforms(cd: CaseData, fname: str, cfg):
    if fname not in cd.tf:
        rgb = cd.image(fname)
        d = {}
        for mode, scaled in (("translation", False), ("scaled", True)):
            tf = estimate_global_transform(rgb, cd.lab, cfg, scaled)
            sec, rms = sector_residuals(rgb, cd.lab, cfg, tf)
            d[mode] = (tf, sec, rms)
        cd.tf[fname] = d
    return cd.tf[fname]


def write_csv(path: Path, rows: list, cols: list | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def md_table(rows: list, cols: list, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    def cell(r, c):
        v = r.get(c, "")
        if c in fmt:
            return fmt[c](v)
        if isinstance(v, float):
            return "nan" if np.isnan(v) else f"{v:.2f}"
        return str(v)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(cell(r, c) for c in cols) + " |" for r in rows]
    return "\n".join(out)
