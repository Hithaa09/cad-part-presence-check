"""Input preparation of the per-case command (option B, D54): EXIF orientation, resolution, and clear errors for unusable folders.

These tests use tiny synthetic images; they do not touch the assignment data and do not exercise the classifier.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from cadcheck.dataset import DatasetError, discover_case
from cadeval.run_case import prepare


def _size(path):
    with Image.open(path) as im:
        return im.size


def _case(tmp: Path, extra=None, two_json=False):
    H, W = 40, 60
    mask = np.zeros((H, W, 3), np.uint8)
    mask[5:20, 5:25, 0] = 3
    mask[22:35, 30:55, 0] = 7
    Image.fromarray(mask).save(tmp / "case_Mask.png")
    cad = np.full((H, W, 3), 0, np.uint8)
    cad[mask[..., 0] > 0] = (90, 160, 170)
    Image.fromarray(cad).save(tmp / "case_CAD.png")
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(40, 200, (H, W, 3), dtype=np.uint8)).save(tmp / "case_Real.jpeg", quality=90)
    meta = {"mask.png": [{"Name": "a", "StencilValue": 3}, {"Name": "b", "StencilValue": 7}]}
    (tmp / "case_PartNamesToPixelMap.json").write_text(json.dumps(meta))
    if two_json:
        (tmp / "other.json").write_text(json.dumps(meta))
    for name, fn in (extra or {}).items():
        fn(tmp / name)
    return H, W


class PrepareTests(unittest.TestCase):
    def run_prepare(self, **kw):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            src, work = Path(a), Path(b)
            H, W = _case(src, **kw)
            notes, names = prepare(src, work)
            case = None
            try:
                case = discover_case(work)
            except DatasetError as e:
                err = str(e)
            else:
                err = None
            shapes = {names.get(p.name, p.name): _size(p) for p in work.iterdir() if p.suffix.lower() in (".png", ".jpeg", ".jpg")}
            return notes, names, case, err, shapes, (H, W)

    def test_plain_case_is_found_with_assignment_names(self):
        notes, names, case, err, shapes, (H, W) = self.run_prepare()
        self.assertIsNone(err)
        self.assertEqual(notes, [])
        self.assertEqual(len(case.real_paths), 1)

    def test_exif_rotated_jpeg_is_turned_upright(self):
        def sideways(path):
            rng = np.random.default_rng(1)
            im = Image.fromarray(rng.integers(40, 200, (60, 40, 3), dtype=np.uint8))      # stored 40 wide x 60 high: needs a 90 degree turn
            ex = Image.Exif()
            ex[0x0112] = 6
            im.save(path, quality=90, exif=ex)
        notes, names, case, err, shapes, (H, W) = self.run_prepare(extra={"phone_photo.jpg": sideways})
        self.assertIsNone(err)
        self.assertTrue(any("EXIF orientation 6" in n for n in notes), notes)
        self.assertEqual(len(case.real_paths), 2)
        self.assertEqual(shapes["phone_photo.jpg"], (W, H))

    def test_photo_with_same_aspect_but_other_resolution_is_resized(self):
        def bigger(path):
            rng = np.random.default_rng(2)
            Image.fromarray(rng.integers(40, 200, (80, 120, 3), dtype=np.uint8)).save(path, quality=90)
        notes, names, case, err, shapes, (H, W) = self.run_prepare(extra={"big.jpg": bigger})
        self.assertIsNone(err)
        self.assertTrue(any("resized from 120x80" in n for n in notes), notes)
        self.assertEqual(shapes["big.jpg"], (W, H))

    def test_photo_with_other_aspect_is_left_out_and_reported(self):
        def square(path):
            Image.fromarray(np.zeros((50, 50, 3), np.uint8) + 100).save(path)
        notes, names, case, err, shapes, _ = self.run_prepare(extra={"square.png": square})
        self.assertTrue(any("aspect ratio differs: left out" in n for n in notes), notes)
        self.assertNotIn("square.png", shapes)

    def test_two_json_files_give_a_clear_error(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            _case(Path(a), two_json=True)
            with self.assertRaises(DatasetError) as cm:
                prepare(Path(a), Path(b))
            self.assertIn("One case per folder", str(cm.exception))

    def test_folder_without_mask_gives_a_clear_error(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            _case(Path(a))
            (Path(a) / "case_Mask.png").unlink()
            with self.assertRaises(DatasetError) as cm:
                prepare(Path(a), Path(b))
            self.assertIn("no segmentation mask", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
