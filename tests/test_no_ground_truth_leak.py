"""The classifier package (src/cadcheck) must never see ground truth, filenames, part names or expected outcomes (D29, D36).

Three independent checks:
  1. static  - no import of the evaluation harness; no string constant (docstrings excluded) that names the
               ground-truth file, evaluation folder, dataset files, or any part name from the case JSONs;
  2. import  - importing every cadcheck module does not pull cadeval into the interpreter;
  3. dynamic - running the classifier pipeline end-to-end on a real case records every file the process opens
               (audit hook); none may be the ground-truth file or live in eval/.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "cadcheck"
DATA = Path.home() / "Downloads" / "AI_sample_CAD"
FORBIDDEN_STRINGS = ["ground_truth", "eval/", "cadeval", "BG_00", "TestImage", "TestCase", "FG_00", "Mask_00",
                     "absent_or_uncertain", "orientation_changed"]


def _string_constants(tree: ast.AST):
    """All string constants except docstrings."""
    doc_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) \
                    and isinstance(node.body[0].value.value, str):
                doc_ids.add(id(node.body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            yield node.value, getattr(node, "lineno", 0)


def _part_names():
    names = set()
    for jp in DATA.rglob("*.json"):
        try:
            d = json.loads(jp.read_text())
        except Exception:
            continue
        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k.lower() in ("name", "partname", "part_name") and isinstance(v, str) and len(v) >= 4:
                        names.add(v)
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(d)
    return names


class StaticChecks(unittest.TestCase):
    def test_package_exists(self):
        self.assertTrue(list(PKG.rglob("*.py")))

    def test_no_evaluation_imports_or_strings(self):
        bad = []
        for f in PKG.rglob("*.py"):
            tree = ast.parse(f.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    bad += [(f.name, node.lineno, a.name) for a in node.names if a.name.split(".")[0] == "cadeval"]
                elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "cadeval":
                    bad.append((f.name, node.lineno, node.module))
            for s, ln in _string_constants(tree):
                bad += [(f.name, ln, s) for t in FORBIDDEN_STRINGS if t in s]
        self.assertEqual(bad, [], f"classifier code references evaluation data: {bad}")

    @unittest.skipUnless(DATA.exists(), "dataset not found")
    def test_no_part_names_hardcoded(self):
        names = _part_names()
        self.assertTrue(names, "could not read part names from the case JSONs")
        bad = []
        for f in PKG.rglob("*.py"):
            for s, ln in _string_constants(ast.parse(f.read_text())):
                bad += [(f.name, ln, n) for n in names if n.lower() in s.lower()]
        self.assertEqual(bad, [], f"hard-coded part names: {bad}")

    def test_config_has_no_part_or_file_names(self):
        txt = (ROOT / "config" / "default.toml").read_text()
        for t in ("BG_00", "TestImage", "TestCase", "ground_truth"):
            self.assertNotIn(t, txt)


class ImportIsolation(unittest.TestCase):
    def test_cadeval_not_imported_by_cadcheck(self):
        code = ("import sys, pkgutil, importlib, cadcheck\n"
                "for m in pkgutil.walk_packages(cadcheck.__path__, 'cadcheck.'):\n"
                "    importlib.import_module(m.name)\n"
                "assert not [m for m in sys.modules if m.split('.')[0] == 'cadeval'], 'cadeval got imported'\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


@unittest.skipUnless(DATA.exists(), "dataset not found")
class DynamicFileAccess(unittest.TestCase):
    def test_pipeline_never_opens_ground_truth(self):
        code = r'''
import sys, json
from pathlib import Path
opened = []
def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, Path)):
        opened.append(str(args[0]))
sys.addaudithook(hook)
import numpy as np
from cadcheck.config import load_config
from cadcheck.dataset import discover_case, read_rgb
from cadcheck.parts import extract_parts, label_image
from cadcheck.context import build_context
from cadcheck.align import estimate_global_transform
from cadcheck.evidence.structure import run_structure
from cadcheck.evidence.surface import appearance_cues
from cadcheck.evidence.change import change_cues
cfg = load_config()
for folder in (Path(sys.argv[1]), Path(sys.argv[1]) / "TestCase2"):
    case = discover_case(folder)
    parts = extract_parts(case.mask_ids, case.parts, cfg)
    lab = label_image(parts, case.mask_ids.shape)
    img = read_rgb(case.real_paths[0])
    tf = estimate_global_transform(img, lab, cfg, False)
    ctxs = [build_context(p, parts, lab, cfg) for p in parts if p.visible]
    ctx = next(c for c in ctxs if c.surface is not None)
    off = tf.offset_at(*ctx.part.centroid)
    w = ctx.crop(img)
    run_structure(ctx, w, off, cfg, 1); appearance_cues(ctx, w, off, cfg); change_cues(ctx, w, w, off, cfg)
print(json.dumps(opened))
'''
        r = subprocess.run([sys.executable, "-I", "-c", code, str(DATA)], capture_output=True, text=True,
                           env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", "HOME": str(Path.home()),
                                "VIRTUAL_ENV": sys.prefix, "PYTHONHOME": ""} if False else None)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        opened = json.loads(r.stdout.strip().splitlines()[-1])
        leaks = [p for p in opened if "ground_truth" in p or "/eval/" in p or p.endswith("/eval")]
        self.assertEqual(leaks, [], leaks)
        self.assertTrue(any(p.endswith((".png", ".jpg", ".jpeg", ".json")) for p in opened), "hook recorded nothing useful")


if __name__ == "__main__":
    unittest.main()
