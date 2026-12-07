# CAD vs real photo: part presence checker (VizExperts assignment)

Classical computer vision only (no training, no paid APIs). For every part listed in the JSON the code decides, from a
real photo, the CAD render and a segmentation mask, whether the part is **PRESENT**, **ABSENT**, **UNCERTAIN** or
**NOT VISIBLE IN THIS VIEW**. Every other piece of information is a *reason code* or a *flag*.

## Data and repository contents
The assignment data (CAD render, mask, JSON, real photographs) belongs to the company that set the assignment and is **not included**; pass your own copy with `--data` / `--case`.
`outputs/` holds only the tables of the two frozen first-run snapshots (`heldout_first_run/`, `heldout_rerun1_null_fix/`): the run uses them to label every later held-out number as exposed.
Their diagnostic images are left out because they contain the provided photographs; a run regenerates everything else.

## One case, one command (added in v3, D54)
```
PYTHONPATH=src python -m cadeval.run_case --case <folder with the four assignment files> --out <output folder>
```
The folder holds one parts JSON, one segmentation mask, one CAD render and one or more real photos (file names do not matter). Per photo it writes
`<photo>_noref_sidebyside.png`, `<photo>_noref_photo.png` and `parts_<photo>.csv` (id, part name, status, reasons, flags), about 20 s per photo.
With 3 or more photos, `--with-reference` also uses the one inferred to be intact as a reference photo. Useful options: `--photo NAME` (only that photo),
`--label`, `--note`, `--alignment translation|scaled`. This command runs the same frozen classifier as `run_all` (config `c832cf583dd31ffb`; 170 of 170 per-part rows
identical to the earlier results). It adds only input preparation (a sideways JPEG with an EXIF orientation tag is turned upright; a photo of another size but the same
aspect ratio is resized to the mask size; any other mismatch is reported and the file is left out) and the drawing: UNCERTAIN parts are drawn as dashed
yellow outlines at the expected location, large housing parts are not outlined, and the legend uses plain wording. It does not improve accuracy.

## Full evaluation (one command)
```
PYTHONPATH=src python -m cadeval.run_all --data <folder with CAD, mask, JSON, real photos>
```
(`PYTHONPATH=src` is not needed after `pip install -e .`.)
Runs the leak/rule tests, then regenerates every table and figure under `outputs/` (fixed seeds in `config/default.toml`).
Environment: `pip install -r requirements.txt` (pinned), Python >= 3.11. No frontend.

## Two paths (reported separately)
* **No-reference path (primary):** Real + CAD + Mask + JSON. Evidence: M3 structure (contour support vs a null) and M2
  appearance (core vs annulus). No intact photo is needed.
* **Reference path (optional boost):** adds an intact reference photograph, inferred from content (never from names).
  Adds M1 change (`hist_change`, rotation-invariant) and a reference-based pose measurement for `ORIENTATION_CHANGED`.
Decision rules and every threshold: `docs/DECISIONS.md` (D43-D47). Thresholds are calibrated from synthetic edits of the
intact photo and the intact photo itself only (`python -m cadeval.calibrate`), never from the held-out images.

## What the statuses mean
* **PRESENT / ABSENT / UNCERTAIN / NOT VISIBLE IN THIS VIEW** are the only statuses; everything else is a reason code or a flag.
* **ABSENT means "not visibly present at the expected location".** The expected location comes from the global alignment of the CAD
  outline to the photo (a 2D translation with a confidence value); the code does not claim the part is absent from the whole object.
* In the output images a **solid outline** is a verified per-part match (alignment confidence high). A **dashed outline marked `*`** is only the
  expected location from the global alignment, not verified: it is used for ABSENT parts and for PRESENT parts whose own match is at the
  search-window edge, always with its own legend entry, and the image caption shows the global alignment confidence.

## What the results do and do not show (held-out cases; full tables in `outputs/classifier/tables/`)
Held-out = TestImage1-3 and TestCase2; the author saw them before the design (R1), so everything below is optimistic.
Counts only, no percentages. The first run (frozen config `d85c00a94269477e`, `outputs/heldout_first_run/`) is kept next to
every later run, and every later number is labelled **EXPOSED TO HELD-OUT** (`outputs/compare/heldout_first_vs_later.md`).
* **No-reference path (the main result).** It decides few parts and leaves many `UNCERTAIN` by design. **It decides none
  of the four TestCase2 bolts (15, 19, 28, 29) and neither of its two holes (30, 31): all UNCERTAIN.**
  Its only held-out ABSENT decisions are the head and washer painted flat grey in TestImage (10, 24).
* **Reference path.** Every unchanged part is unchanged versus the reference by construction (the test photos are the
  reference plus a few edits), so its perfect count on unchanged parts is easy and should not be read as capability.
* **Washer 7 in TestImage3 is an unscored ambiguous case and a known false-PRESENT risk for the no-reference path:** it is visibly
  scribbled in the photo yet both paths say PRESENT (no against-presence cue fired; reference `hist_change` 0.20 < 0.45).
* **Head 25 (TestImage3, scribbled):** `UNCERTAIN` in both paths, inside the accepted set (ABSENT or UNCERTAIN). The reference-path call is
  marginal: `hist_change` 0.519 vs the 0.450 threshold (margin 0.069); the no-reference call rests on `dL` and `dChroma`.
* **`ORIENTATION_CHANGED` (TestImage2)** is reported as a flag only. The reference-based pose angle sits at the +-60 deg search
  limit (a hexagon repeats every 60 deg), so it is not a measurement and is not reported as one.

## Known limitations (read before using the results)
* **Overwritten texture without a reference photo cannot be recognised.** M2/M3 evidence is reversed for a region painted
  over with unrelated, edge-rich texture (synthetic AUC .13-.37). The no-reference path therefore answers `UNCERTAIN`
  (`ANOMALOUS_APPEARANCE`) when the colour/texture is unusual and never `ABSENT + OVERWRITTEN`; `ABSENT + OVERWRITTEN`
  exists only in the reference path (D41). It can still answer PRESENT when the overwritten texture raises no anomaly cue.
* **M3 (structure) cannot tell a scribble or a hole from a bolt** (R6, R7); a passed M3 match gate is never evidence of
  presence on its own and `PRESENT` requires that no appearance cue contradicts it (D39).
* The rules are conservative: many intact parts end `UNCERTAIN` (window-edge hits, single-cue contradictions, weak structure).
* Large body parts without a larger neighbour are `UNCERTAIN: NO_SURFACE_REFERENCE`.
* **The annulus-homogeneity gate did not fire on its motivating case** (TestCase2 part 15: `inhom` 0.34 against `T_inhom` 0.836) and by
  construction fires only on near-even splits (the metric is the share of annulus pixels unlike the annulus *median*). A synthetic
  straddle test (D49) could not set a cleaner limit without gating intact parts, so the limit was left unchanged and documented.
* A part whose M3 null cannot be built (`NULL_UNAVAILABLE`, e.g. a large cover) is `UNCERTAIN`, never `ABSENT` (D49; added after the
  first held-out run, which had wrongly called TestCase2 part 2 ABSENT).
* **No cue separates holes from plate bolts without a reference.** A time-boxed attempt (corner support of the CAD outline, D50) failed its
  pre-registered synthetic criterion (AUC 0.61 vs 0.85 required) and was **not adopted**; TestCase2 holes 30 and 31 stay `UNCERTAIN`.
* Held-out images were seen by the author before the design was frozen (risk R1); counts are reported, never percentages.

## Outputs
* `outputs/classifier/tables/` decisions per part, counts per part type, held-out table; `outputs/compare/heldout_first_vs_later.md` first run next to later runs.
* `outputs/images/` (c): for every image and path, `fourcolour_*` (photo highlighted green PRESENT / red ABSENT / yellow UNCERTAIN / grey NOT VISIBLE) and
  `sidebyside_*` (photo | CAD render coloured the same way). File names and titles carry the path (`noref` or `reference`). In these `run_all` images solid outlines are drawn
  **only where the per-part match is verified** (D51), dashed outlines mark unverified expected locations (D52); UNCERTAIN parts without a verified
  match are listed under each image, and every part is coloured on the CAD panel. The plain-language images in the package's `screenshots/` come from `cadeval.run_case` instead (UNCERTAIN also drawn dashed, D54).
* `docs/PROBLEM2_ARCHITECTURE.md` (+ `.pdf`, `problem2_pipeline.png`): Problem 2 design (position / orientation / dimensional deviation). Design only,
  not implemented. The PDF is built from the markdown with pandoc and headless Chrome (not part of the one-command run).

## Layout
`src/cadcheck/` the classifier (never reads ground truth, filenames or part names: `tests/test_no_ground_truth_leak.py`);
`src/cadeval/` evaluation harness (`run_all`, `evaluate`, `output_images` read `eval/ground_truth.json` and need the dataset layout) and the per-case command (`run_case.py`, `plain_images.py`); `config/` thresholds; `docs/DECISIONS.md` decision log.
