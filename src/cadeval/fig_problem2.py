"""Pipeline diagram for docs/PROBLEM2_ARCHITECTURE.md (design figure, no data)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BLUE, GREY, INK, INK2 = "#257de0", "#9c9c9c", "#191919", "#555555"
STAGES = [
    ("S0  Intake and validation", "roles from content, mask cleaning; units / tolerance / scale reference check", "partial"),
    ("S1  Presence gate (Problem 1)", "PRESENT / ABSENT / UNCERTAIN / NOT VISIBLE; only PRESENT + verified placement continue", "exists"),
    ("S2  Global alignment + confidence", "2D CAD-to-photo translation; confidence from peak prominence and boundary check", "exists"),
    ("S3  Position check", "per-part offset exists (pixels); CAD units, tolerance and uncertainty to build", "partial"),
    ("S4  Dimension check", "fit ring / hexagon / contour size, scale from a known dimension (to build)", "todo"),
    ("S5  Tolerance decision with uncertainty", "WITHIN / OUT OF TOLERANCE / UNDETERMINED (+ reason code); never forced", "todo"),
    ("S6  Report", "overlays (verified solid, expected dashed), value +- uncertainty, flags", "partial"),
]


def draw(out: Path):
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(1, 98, "Inputs: photo, CAD render + mask, JSON   [+ 3D CAD with units, camera intrinsics or scale marker for metric output]",
            fontsize=8, color=INK2, va="top")
    n = len(STAGES)
    h, gap, top = 9.4, 3.2, 92
    for i, (title, sub, state) in enumerate(STAGES):
        y = top - i * (h + gap) - h
        fc = {"exists": "#dcebfb", "partial": "#eef4fb", "todo": "white"}[state]
        ec = BLUE if state != "todo" else GREY
        ax.add_patch(FancyBboxPatch((2, y), 70, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=fc, ec=ec, lw=1.6,
                                    ls="-" if state != "todo" else (0, (4, 3))))
        ax.text(4, y + h - 2.6, title, fontsize=9.5, fontweight="bold", color=INK, va="center")
        ax.text(4, y + 2.9, sub, fontsize=7.4, color=INK2, va="center")
        tag = {"exists": "exists today", "partial": "partly exists", "todo": "to build"}[state]
        ax.text(74.5, y + h / 2, tag, fontsize=8, color=BLUE if state != "todo" else INK2, va="center", fontweight="bold" if state != "todo" else "normal")
        if i < n - 1:
            ax.annotate("", xy=(37, y - gap + 0.3), xytext=(37, y - 0.1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    ax.text(2, 1.5, "Solid blue = implemented for Problem 1 or reusable.   Dashed grey = design only.", fontsize=7.6, color=INK2, va="top")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parents[2] / "docs" / "problem2_pipeline.png")
