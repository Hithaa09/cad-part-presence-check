"""Side-by-side held-out table: the FIRST run (frozen, read-only snapshot) next to every later run (D48/D49).

    python -m cadeval.compare_runs

Reads only CSVs already written by cadeval.evaluate. Held-out records, primary alignment (translation). No percentages.
Every later run is labelled EXPOSED TO HELD-OUT.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .common import md_table

PATH_NAME = {"noref": "no-reference (M2+M3)", "reference": "reference (M1+M2+M3)"}
STATUS_KEYS = ("correct", "false_PRESENT", "false_ABSENT", "uncertain", "uncertain_accepted", "ambiguous_not_scored", "not_visible")


def _rows(d: Path, alignment="translation"):
    with open(d / "tables" / "decisions_per_part.csv") as f:
        return [r for r in csv.DictReader(f) if r["set"] == "held_out" and r["alignment"] == alignment]


def _counts(rows, path):
    g = [r for r in rows if r["path"] == path]
    c = lambda k: sum(r["outcome"] == k for r in g)
    corr, fp, fa = c("correct"), c("false_PRESENT"), c("false_ABSENT")
    return {"correct": corr, "false-PRESENT": fp, "false-ABSENT": fa, "UNCERTAIN": c("uncertain") + c("uncertain_accepted"),
            "decided": corr + fp + fa, "ambiguous (unscored)": c("ambiguous_not_scored"), "NOT VISIBLE": c("not_visible")}


def run(root: Path, later: list[tuple[str, Path]], out: Path):
    first = root / "outputs" / "heldout_first_run"
    runs = [("FIRST run (frozen d85c00a94269477e)", first)] + [(f"{n} (EXPOSED TO HELD-OUT)", p) for n, p in later]
    md = ["# Held-out table: first run next to later runs\n",
          "Held-out records only (TestImage1-3 and TestCase2), translation alignment. Counts, no percentages. The first run is frozen; "
          "every later run is exposed to held-out.\n"]
    for path in ("noref", "reference"):
        tab = []
        for name, d in runs:
            tab.append({"run": name, **_counts(_rows(d), path)})
        md += [f"## {PATH_NAME[path]}\n", md_table(tab, list(tab[0].keys())), ""]
    # which decisions moved
    base = {(r["case"], r["image"], r["path"], r["id"]): r for r in _rows(first)}
    for name, d in later:
        moved = []
        for r in _rows(d):
            k = (r["case"], r["image"], r["path"], r["id"])
            b = base.get(k)
            if b and (b["status"], b["reasons"]) != (r["status"], r["reasons"]):
                moved.append({"case": r["case"], "image": r["image"], "part": f"{r['id']} {r['name'][:22]}", "path": r["path"],
                              "expected": r["expected"], "first": f"{b['status']} [{b['reasons']}]", "later": f"{r['status']} [{r['reasons']}]"})
        md += [f"## Records whose status or reasons differ: first vs {name} (EXPOSED)\n",
               md_table(moved, list(moved[0].keys())) if moved else "none", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "heldout_first_vs_later.md").write_text("\n".join(md))
    return "\n".join(md)


def default_later(root: Path, out: Path | None = None):
    """Later runs to show: the saved re-run 1 (NULL_UNAVAILABLE fix only) if present, and the current outputs/classifier run."""
    later = []
    r1 = root / "outputs" / "heldout_rerun1_null_fix"
    if r1.exists():
        later.append(("re-run 1: NULL_UNAVAILABLE fix only", r1))
    later.append(("current run (outputs/classifier)", (out or root / "outputs") / "classifier"))
    return later


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--later", action="append", default=[], help="NAME=DIR (repeatable)")
    ap.add_argument("--out", default="outputs/classifier/tables")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    later = [(s.split("=", 1)[0], root / s.split("=", 1)[1]) for s in a.later] or default_later(root)
    print(run(root, later, root / a.out))


if __name__ == "__main__":
    main()
