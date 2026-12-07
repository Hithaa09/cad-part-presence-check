"""One command regenerates every table and image (D28):

    python -m cadeval.run_all --data ~/Downloads/AI_sample_CAD

Steps: leak + rule tests -> interim review (alignment models side by side, M3 tables/figures) -> module review
(synthetic tuning set + held-out cues) -> calibration (synthetic + BG_00 only) -> classifier evaluation -> first-vs-later comparison -> hole-cue negative result -> output images. Seeds come from config/default.toml; no network, no GPU.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from . import calibrate, compare_runs, evaluate, holecue_eval, interim_review, module_review, output_images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path.home() / "Downloads" / "AI_sample_CAD"))
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    root = Path(__file__).resolve().parents[2]
    if not a.skip_tests:
        r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(root / "tests")], cwd=root)
        if r.returncode:
            raise SystemExit("leak test failed: refusing to produce results")
    out = Path(a.out)
    interim_review.run(Path(a.data), out / "interim_review", a.config)
    module_review.run(Path(a.data), out / "module_review", a.config)
    calibrate.run(Path(a.data), out / "calibration", a.config)
    evaluate.run(Path(a.data), out / "classifier", a.config)
    compare_runs.run(root, compare_runs.default_later(root, out), out / "compare")
    holecue_eval.run(Path(a.data), out / "holecue", a.config)          # D50: documented negative result (not used by the classifier)
    holecue_eval.testcase2_diagnostic(Path(a.data), out / "holecue", a.config)
    output_images.run(Path(a.data), out / "images", a.config)          # (c) four-colour and side-by-side images


if __name__ == "__main__":
    main()
