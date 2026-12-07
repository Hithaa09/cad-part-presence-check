# Decision & Assumption Log

Purpose: when a result is wrong, find the decision that caused it, check whether its
assumption still holds, and change it deliberately. Every decision has an ID; code comments
and results should cite the ID (e.g. `# D5`).

**Status values:** ACTIVE · SUSPECT (a failure points here) · REVISED (changed, see entry) · DROPPED

**When something fails:** (1) find the failing part/case, (2) list the decisions that touch it
(see "Affects"), (3) test each decision's "Would be wrong if", (4) revise the log entry *first*,
then the code, and record what changed and why.

---

## Phase 1 – findings that drive decisions (facts, not choices)

| # | Fact | Evidence |
|---|------|----------|
| F1 | Part ID is stored in the **red channel only** of the RGB BMP (G=B=0). Values 0–32, 0 = background. | Unique-value scan of both masks |
| F2 | Mask contains **1-px sliver artefacts** at part boundaries (e.g. `side_cover`: 925 comps / 4,333 px, largest is 1 px wide, 181 px long). A min-area cut at 100 px still lets this one through. | Connected-component analysis; cleaned-mask panel in `main_01` |
| F3 | JSON top-level key = mask filename and **differs per case** (`Mask_00_00.bmp` vs `0000_00.bmp`). Part names use different conventions. | Both JSON files |
| F4 | CAD and real photo are in (nearly) the same pose. Global offset ≤ ~16 px; ECC converged poorly (cc 0.31–0.65), so ECC numbers are **not trusted**. | Contour overlays; gradient-shift search |
| F5 | CAD appearance ≠ real appearance (teal/rusty CAD vs grey/silver real). | Side-by-side crops |
| F6 | Main case has a pristine reference (`BG_00.png`). TestCase2 has **no** pristine reference. | Folder contents |
| F7 | Visible parts: main 14/32, TestCase2 8/32. The rest are slivers or absent from mask. | Component table |
| F8 | `TestImage2` differs from the reference at the top-right bolt: bolt present but rotated/shifted with a patch halo. It is **not** a clean control. (My interpretation – unconfirmed by user.) | Diff + crops (`main_03`, `main_04`) |
| F9 | `TestImage3`: head scribbled over but washer ring partly visible. | `main_04` |

## Decisions

### D1 – Classical CV only, no training
- **Why:** brief requires it; 4 real photos is far too little to train; CAD + mask already give expected part locations.
- **Would be wrong if:** classical features cannot separate present/absent on real data, and there is enough labelled data to justify a model.
- **Affects:** all detection. **Status:** ACTIVE

### D2 – Tune only on the clean reference + CAD; test images are evaluation-only; nothing about test images is hardcoded
- **Why:** with 3 edited images + TestCase2, tuning on them = fitting to the answers; any accuracy figure would be meaningless.
- **Would be wrong if:** we later find thresholds were chosen after looking at test outcomes. (If that happens, say so in the report.)
- **Affects:** thresholds, evaluation claims. **Status:** ACTIVE
- **Note:** in Phase 1 I diffed test images against the reference to learn what was edited (F8). That is allowed for *validation ground truth*, not for algorithm design.

### D3 – Read part ID from the red channel via the JSON `StencilValue`; JSON mask key read dynamically (first key)
- **Why:** F1, F3.
- **Would be wrong if:** a mask has non-zero G/B or the JSON has several keys. **Affects:** mask loading. **Status:** ACTIVE

### D4 – Clean mask: keep only solid components (min area **and** thickness test, e.g. erosion/opening); a part with no solid component = `NOT VISIBLE IN THIS VIEW`
- **Why:** F2, F7. Slivers would otherwise produce bogus parts and false ABSENTs.
- **Would be wrong if:** a genuinely visible thin part (bolt shaft, thin edge) gets classified NOT VISIBLE. Check small/thin parts first when a part is unexpectedly missing from the output.
- **Affects:** visibility, every status. **Status:** ACTIVE (thresholds TBD in Phase 2/4)

### D5 – No global registration; per-part **local search window** (~±20 px) around each mask region
- **Why:** F4 (offset ≤ ~16 px, ECC unreliable); offset is 5–9% of a bolt head.
- **Would be wrong if:** a part is wrongly ABSENT/UNCERTAIN near the image border or in TestCase2 where perspective differs slightly (right edge). Then consider homography/local warp.
- **Affects:** all matching scores. **Status:** ACTIVE

### D6 – Never compare raw colour/intensity between CAD and real; use structure (edges, shape, texture)
- **Why:** F5.
- **Would be wrong if:** structure comparison is too noisy because of specular highlights/markings on bolt heads. **Affects:** CAD-vs-real path. **Status:** ACTIVE

### D7 – Two evidence paths: (a) main case = test vs pristine reference `BG_00.png`; (b) no reference (TestCase2) = CAD structure vs photo
- **Why:** F6. Path (a) is same-domain and much stronger; path (b) is weaker.
- **Would be wrong if:** path (b) performs noticeably worse – then TestCase2 results must be flagged as lower confidence rather than hidden.
- **Affects:** method selection per case. **Status:** ACTIVE

### D8 – Four statuses; ABSENT needs **positive** evidence, a failed match alone ⇒ UNCERTAIN
- **Why:** brief; F8/F9 show "different-looking but present" parts exist.
- **Would be wrong if:** too many UNCERTAIN (not decisive) or any false ABSENT on an intact part. Investigate the evidence rule first, then thresholds.
- **Affects:** classification. **Status:** ACTIVE

### D9 – Head and washer are classified **separately**
- **Why:** F9 – the washer can survive while the head is covered.
- **Affects:** per-bolt reporting. **Status:** ACTIVE

### D10 – Do not claim accuracy %; report counts of TP/FP/FN/UNCERTAIN with the stated limitation (tiny sample)
- **Affects:** report. **Status:** ACTIVE

### D11 – Presence evidence must be **rotation-invariant**; "changed vs reference" is NOT the same as "absent"
- **Why:** F8 (user-confirmed): `TestImage2` is changed but the bolt is present. A pure diff/SSIM test would call it absent.
- **Would be wrong if:** a rotated-but-present bolt is classified ABSENT, or a painted-over bolt is classified PRESENT because rotation-invariant features are too permissive. Check the structure/appearance evidence first.
- **Affects:** classification of every changed region. **Status:** ACTIVE

### D12 – A pose/appearance change on a present part is reported as a **flag** (`CHANGED_VS_REFERENCE`), not as a fifth status
- **Why:** brief fixes four statuses; Problem 2 (position/orientation) needs this signal later anyway.
- **Affects:** results table, Problem 2 document. **Status:** ACTIVE

### D13 – Decision stage is a small **interpretable rule table** over evidence scores, not a learned or weighted fusion
- **Why:** too little labelled data to fit weights (D1); rules can be inspected when they fail.
- **Would be wrong if:** rules cannot separate cases without many special-case thresholds. Then simplify the evidence, don't add rules.
- **Affects:** `classify` module. **Status:** ACTIVE

### D14 – Evidence modules are added only if they **measurably help** (evaluated one by one in Phase 3/4)
- **Why:** brief: "do not assume combining every technique improves accuracy". Start minimal: change, surface-likeness, structure.
- **Affects:** which of SSIM / Canny / template / contour / texture end up in the final pipeline. **Status:** ACTIVE

### D15 – Tune on the reference + **procedurally generated synthetic edits of `BG_00`** (own code, not the provided test images); provided test images stay held-out
- **Why:** D2. Synthetic set: paint-over with sampled surface texture, scribbles, bolt-crop rotation, blur/brightness/noise, ±15 px shifts (negatives that must stay PRESENT).
- **Known limitation (R1):** I have *seen* the provided test images, so the design is not blind. Final numbers on them are optimistic and must be reported as such, not as accuracy.
- **Would be wrong if:** synthetic edits are unrealistically easy/hard, so thresholds don't transfer. **Status:** ACTIVE

### D16 – Per-part ROI = eroded part mask (drops blended boundary pixels, F2) + surrounding **annulus** on the neighbouring surface part (for the surface-likeness test)
- **Affects:** all evidence. **Would be wrong if:** thin or tiny parts vanish after erosion (→ then NOT VISIBLE / UNCERTAIN with reason `ROI_TOO_SMALL`). **Status:** ACTIVE

### D17 – Quality gate before classifying: tiny ROI, weak alignment peak, or saturated highlights ⇒ `UNCERTAIN` with a reason code
- **Why:** brief: don't call ABSENT just because matching failed. **Status:** ACTIVE

### D18 – Reference-vs-test needs no registration **for this dataset** (verified: test images ≈99.2–99.7 % pixel-identical to `BG_00`), but the code checks this at runtime and falls back to feature-based global registration if not aligned
- **Would be wrong if:** a new test photo comes from a slightly different pose. **Status:** ACTIVE

### D19 – Reference is an **optional input**: with it ⇒ reference path; without it ⇒ CAD-structure path (D7). Path chosen by what's supplied, never by filename
- **Status:** ACTIVE

### Phase 2 review refinements (user, 2026-12-07) – supersede earlier entries where they conflict

### D20 – **No-reference path is the PRIMARY deliverable** (inputs: Real, CAD, Mask, JSON only); the reference path is an optional confidence boost. Results are reported per path, separately.
- **Supersedes:** D7/D19 emphasis. **Affects:** every module: M2 (surface) and M3 (structure) must work without a reference; M1 (change) is optional. **Status:** ACTIVE

### D21 – No assumption of hexagonal heads. Structure evidence uses each part's **own mask contour**. *(REVISED 2026-12-07, see below)*
- **Original plan:** derive the rotation range from the contour's measured symmetry (circle ⇒ none, n-fold ⇒ ±period/2).
- **What the data showed:** perspective makes round washers look 2-fold (harmonic amplitude 0.04–0.07), and the BR hex head (id 22) has k=2 = 0.063 > k=6 = 0.027; partly occluded parts do not wrap their centroid at all. A symmetry rule would misclassify these.
- **REVISED:** every part gets the same constrained rotation search (±30°, 5° steps, penalised). Rotating a circle changes nothing (ties go to θ=0); null placements get the *same* freedom, so the comparison stays fair. The symmetry spectrum is kept as a diagnostic only.
- **Would be wrong if:** rotation freedom lets absent parts match by chance (check null z-scores of absent cases) or parts rotated beyond ±30° are missed. **Status:** REVISED

### D22 – Local alignment is **constrained**: window centred on the global offset, radius = clip(0.10·diameter, 4, 14) px, rotation capped (±30°), offset/rotation penalised in selection, edge support is **orientation-gated** and calibrated against a **null distribution** (same contour laid on unrelated surface, same search). Offsets + confidence are always recorded; unreliable alignment ⇒ UNCERTAIN.
- **Why:** an absent part must not "find" an unrelated nearby edge. **Would be wrong if:** null placements are too few (small/edge parts) ⇒ report `null_n` and treat z as low-confidence. **Status:** ACTIVE

### D23 – Evidence modules M1 change, M2 surface-likeness, M3 structure are evaluated **independently first**; the combined classifier is built only after the user reviews those results.
- **Status:** ACTIVE (gate)

### D24 – ABSENT := "not visibly present at the expected location", not proof of removal. Region replaced by unrelated texture with no expected structure ⇒ ABSENT + reason `OVERWRITTEN`. Insufficient evidence ⇒ UNCERTAIN.
- **Resolves Q2.** **Status:** ACTIVE

### D25 – Exactly four statuses; extra information only via reason codes and flags (e.g. `OVERWRITTEN`, `ORIENTATION_CHANGED`, `WEAK_ALIGNMENT`).
- **Status:** ACTIVE

### D26 – Tuning results (synthetic) and held-out results (provided real test cases) are **always reported separately**. Held-out = `TestImage`, `TestImage2`, `TestImage3`, `TestCase2`. `BG_00` (main) is the *source* of the synthetic set, so it is a tuning source, not held-out.
- **Status:** ACTIVE

### D27 – File roles are detected from **content**, not names: JSON by structure; mask by "values ⊆ JSON ids, one carrier channel"; CAD vs real by IoU(non-black pixels, mask foreground) and exact-black fraction; reference inferred (optionally) as the real image closest to all others.
- **Resolves Q3** (to be confirmed by the role-detection table). **Status:** ACTIVE

### D28 – Reproducibility: fixed seeds (`numpy.random.default_rng` with explicit integer keys), pinned `requirements.txt`, one command regenerates every table and diagnostic image.
- **Status:** ACTIVE

### D29 – Ground truth for evaluation lives in `eval/ground_truth.json`, **separate from the algorithm**; the classifier never imports it. It encodes the user's statements + Phase 1 pixel diffs (R1 applies: I saw these edits).
- **Status:** ACTIVE

### Phase 3a decisions (interim review, 2026-12-07)

### D30 – Global alignment default is **translation-only** (`[align] model = "translation"`); the **scale + translation** outline fit stays a configurable option and BOTH are reported side by side in the final tables *(REVISED 2026-12-07, user decision; supersedes "scaled adopted with caveat")*
- **Selection criterion, fixed in advance (stability):** the fitted scale moves by about ±0.3 % between near-identical images, and the outline fit does not capture the layout magnification that per-part offsets show (part-fit slopes ≈ +1.8 % / +1.2 % vs outline ≈ +0.5 % / +0.2 % in the main case; TestCase2 outline scale even < 1). A transform that is unstable between near-identical inputs is not trusted as the default.
- **Not allowed:** choosing between the models by looking at TestCase2 or the TestImages. The criterion above came from the intact/near-identical main images (tuning source) and is declared, not tuned.
- **Unchanged:** per-part window radius stays a priori (D32); window-edge hits are flagged (D31); offset and confidence are recorded for every part.
- **Would be wrong if:** stability of the scaled fit is later shown to be an artefact of the NCC search (then revisit). **Status:** ACTIVE (translation default; `scaled` optional)

### D31 – **Match gate** (not a part status): a part's best match is reported `UNCERTAIN: <reasons>` when (a) the best offset sits at the window edge (|shift| ≥ 0.9·r) [`WINDOW_EDGE`], (b) the empirical null p-value of the best support is > 0.05 [`NOT_ABOVE_NULL`; 0.05 is a statistical convention, not tuned], or (c) no null is available [`NULL_UNAVAILABLE`]. Otherwise `ACCEPTED`.
- **Why:** user rule: never accept a match that sits at the window edge or is not clearly better than the null.
- **Note (REVISED 2026-12-07, see D39):** an `ACCEPTED` gate is NOT evidence that the part is present. "UNCERTAIN" here means *the match is not accepted*. An absent part also produces `NOT_ABOVE_NULL`; the final PRESENT/ABSENT/UNCERTAIN status comes later from combined evidence. **Status:** ACTIVE

### D32 – Per-part window radius stays clip(0.10·diameter, 4, 14) px (a priori from Phase 1: offsets ≤ ~16 px); it is **not** shrunk to make results look better
- **Why:** shrinking converts correct matches into `WINDOW_EDGE`. Window-edge hits are flagged instead (D31).
- **Would be wrong if:** many intact parts hit the edge (then the alignment model, not the window, is the problem). **Status:** ACTIVE

### D33 – Diagnostic figures may use a *display-only* selection (e.g. S ≥ 0.30 "confident" in the shift-vs-position plot) and a **wide ±32 px diagnostic window**; neither feeds any fit or decision
- **Status:** ACTIVE

### Phase 3a, appearance & change modules and synthetic set (2026-12-07, user decisions)

### D34 – M2 appearance evidence uses **declared directions** per cue, evaluated one at a time before any combination
- Cues: edge/texture (`log_grad_ratio`, `ks_grad`, `lbp_chi2`), colour distance (`hist_dist`, `dE_med`), brightness (`dL`, `specular_frac`, `dark_frac`), chroma (`dChroma`, `hue_shift_deg`). Core (mask eroded by the alignment window + margin) vs annulus on the neighbouring surface part; placed at the global offset only (D37).
- **Declared direction = ASSUMPTION about metal fasteners on painted bodies:** present = brighter, more textured, more specular, less saturated, less dark than the painted surround. Fixed before looking at held-out data. It will be wrong for dark or painted fasteners, and for a bright-interior hole (R8).
- **Would be wrong if:** a cue's synthetic AUC is < 0.5 in its declared direction for the edit it should detect – then the direction assumption (not the data) is what fails; document it, do not flip it silently. **Status:** ACTIVE

### D35 – Synthetic edits are generated **only from the intact main photo**; TestCase2 and the provided edited images are never a synthetic source
- Edits: flat paint, Telea inpaint, texture swap, dense scribble (random palette incl. brown, coverage 0.85–0.97), partial scribble (0.30–0.55, ambiguous by design), hole (dark or bright interior), rotate 15–45°, shift 3–8 px, brightness/contrast, blur, noise, JPEG. Seeded `default_rng([seed, part, edit, rep])`, seed 20261207, 3 reps. Placement = global offset + the unedited M3 best shift. A "dense" scribble that fails to reach 0.80 coverage is relabelled ambiguous.
- **Why:** user: do not set tolerances from TestImage3 or TestCase2; test every candidate rule on synthetic scribbles and holes first. **Status:** ACTIVE

### D36 – Leak test + harness split
- Classifier = `src/cadcheck/` (never imports or opens ground truth, filenames, part names or expected outcomes); evaluation harness = `src/cadeval/` (may read `eval/ground_truth.json`). `tests/test_no_ground_truth_leak.py` checks (1) no `cadeval` import and no forbidden string constant or JSON part name in `cadcheck` (docstrings excluded), (2) importing every `cadcheck` module does not pull `cadeval`, (3) an audit hook records every file opened while the pipeline runs on both cases; none may be the ground-truth file or sit in `eval/`. Verified that a planted `"eval/ground_truth.json"` literal makes it fail. **Status:** ACTIVE

### D37 – M2 core/annulus are placed at the **global offset only** (no per-part search)
- **Why:** per-part search would let a scribble or hole "choose" where it sits and would reintroduce edge-based matching into a colour/texture cue. The core is eroded by the local window radius + margin so residual misalignment cannot pull surround pixels into it.
- **Would be wrong if:** cue values vary strongly with offset error (check: held-out intact parts under both alignment models). **Status:** ACTIVE

### D38 – Where evidence cannot separate cases the classifier outputs `UNCERTAIN` with a reason code; labels are never forced
- Head 25 in TestImage3 (scribble, part of the outline still visible): ground truth = **"ABSENT or UNCERTAIN accepted; PRESENT counts as a miss"**. Nothing is tuned to force ABSENT; the status the classifier gives and why is reported in the final classifier phase.
- M3 stays the *structure* module: it separates painted-over parts and keeps rotated bolts present but **cannot separate a scribble or a hole from a bolt (R6, R7)**; that limitation is documented, and appearance evidence (M2) must carry that separation or the output is UNCERTAIN. **Status:** ACTIVE

### D35 (revision, 2026-12-07, after looking at the run-1 gallery) – synthetic set changes
- **Bug fixed:** `texture_swap` took the patch size with width and height swapped, so tall regions were left unfilled (black wedge/block in the gallery). Now the patch covers the whole region and the generator asserts it.
- **Hole radius range widened** from [0.45, 0.75] to [0.45, 1.0] of the part's half-extent: in run 1 synthetic holes were far smaller than the footprint, which made M3 look better on holes (AUC .89) than on the one real hole case. Chosen from geometry (a hole can be as large as the part), not from TestCase2 values.
- **New edit `scribble_mid` (coverage 0.55–0.85, ambiguous by design)** so the scribble range 0.30–0.97 is covered without picking a coverage that matches TestImage3.
- Run 1 outputs are kept in `outputs/module_review_run1_superseded/` and are superseded.

### D39 – The M3 match gate is not evidence of presence; `S_ori` can only support PRESENT when no appearance cue contradicts it (user, 2026-12-07)
- **Observed:** the gate returned `ACCEPTED` on the scribbled head 25 in TestImage3 (S_ori 0.45, z 6.3), a part that is not present as a bolt. M3 measures contour support, and a scribble supplies edges (R6).
- **Rule for the combined classifier:** M3 alone never yields PRESENT. PRESENT requires M3 support **and** no contradicting appearance cue; a contradiction (or disagreement between cues) gives `UNCERTAIN` with a reason code. Absence of contradiction is never converted into support by itself.
- **Would be wrong if:** appearance cues contradict M3 on intact parts often (then M2 is too noisy to veto and the veto needs an explicit quality gate, e.g. annulus homogeneity). **Status:** ACTIVE

### D40 – Relative appearance cues: neither is adopted *(REVISED 2026-12-07, user decision after review (a))*
- **(a) same-type sibling median:** **diagnostic figure only** (`fig_K`). It depends on the other parts' states: a part's reference is set by whatever its siblings currently are (TestCase2: each part's median came from the opposite class; synthetic drift: the edited target's relative `dL` goes from -10.7 to -0.8 as 75 % of siblings are absent). Never an input to a decision.
- **(b) CAD-expected appearance:** **removed from consideration** (fails on TestCase2: present parts 28 and 29 land with the absent ones). Its table (`G4_auc_relative_cues`) is kept.
- Type = JSON name without its trailing instance index. **Status:** diagnostic only / rejected

### D41 – No-reference path: overwritten texture and anything with an anomalous appearance ⇒ `UNCERTAIN`, never ABSENT (user, 2026-12-07)
- `ABSENT` + `OVERWRITTEN` exists **only in the reference path** (M1 reports the region changed). Without a reference nothing in M2/M3 detects overwritten texture reliably (run 2: texture swap reverses `dL` .13, `specular_frac` .37, `log_grad_ratio` .35, M3 `S_ori` .24). The no-reference path therefore routes strongly unusual colour/texture (hist_dist / dChroma tail) to `UNCERTAIN: ANOMALOUS_APPEARANCE`.
- **Limitation (also in README):** a region overwritten with unrelated texture is, without a reference photo, indistinguishable from an unusual-looking part; the no-reference path can only say UNCERTAIN, and it can still say PRESENT when the overwritten texture happens to produce no anomaly cue (false-PRESENT on synthetic texture swaps is reported, not hidden).

### D42 – Annulus-homogeneity quality gate (R11)
- Metric `inhom` = share of annulus pixels (Lab, blurred sigma 2 px) farther than `dE_inhom` = 12 (a-priori "clearly a different colour") from the annulus median. If `inhom` > `T_inhom` the annulus spans another object/surface: the part is `UNCERTAIN: ANNULUS_INHOMOGENEOUS` and the M2 cues from that annulus are **not used** (in both paths). `T_inhom` = 1.5 x the largest `inhom` among the BG_00 intact annuli, floor 0.10 (only 13 intact annuli: stated limitation).

## Phase 3b: combined classifier (b) - RULE TABLE AND OPERATING POINTS, written BEFORE any held-out run (2026-12-07)

**Held-out protocol (user):** thresholds come from the synthetic set + BG_00 only, at the operating points below, fixed before calibration runs. Held-out cases (TestImage1-3, TestCase2) are run once; later numbers after any change are labelled "exposed to held-out" and the first run is kept in `outputs/heldout_first_run/`.

### D43 – Statuses, gates, evidence states (both paths)
Four statuses only: `PRESENT`, `ABSENT`, `UNCERTAIN`, `NOT VISIBLE IN THIS VIEW` (no solid mask region). Everything else is a reason code or flag.
**Gates (any one => UNCERTAIN, all firing codes listed; evaluated first):**
| code | fires when | source of the number |
|---|---|---|
| `NO_SURFACE_REFERENCE` | no larger neighbouring part to define an annulus / null | structural |
| `TINY_ROI` | core < `min_core_px` or annulus < `min_annulus_px` | a priori (config, D17) |
| `WEAK_ALIGNMENT` | global alignment at search boundary, or prominence < 0.5 x BG_00 prominence | BG_00 (only intact image) |
| `ANNULUS_INHOMOGENEOUS` | `inhom` > `T_inhom` (D42) | BG_00 intact annuli |
| `NULL_UNAVAILABLE` | a surface reference exists but M3 produced no valid null (p = nan): no M3 evidence at all. **Omitted from this table in error at first (it was in D31); added by D49.** | structural |
| `SATURATED` | share of core pixels with all channels >= 250 exceeds `T_sat` = 0.5 | a priori ("half the core clipped"); BG_00 maximum reported for sanity |
`WINDOW_EDGE` is a gate **on the PRESENT decision only**: a part whose best M3 match sits at |shift| >= 0.9 r (D31) cannot be PRESENT from that match (UNCERTAIN: `WINDOW_EDGE`). It does not block ABSENT, because "no acceptable match anywhere in the window" is exactly the absence evidence (interpretation of the user's gate list; flagged for review).

**Evidence states**
- M3: `SUPPORT` if the empirical null p-value of `S_ori` <= 0.05 (D31 convention, not tuned), else `NONE`.
- M2 contradiction set `K` (cues that argue **against presence**): `dL` <= T_dL, `log_grad_ratio` <= T_g, `dark_frac` >= T_dk, `hist_dist` >= T_h, `dChroma` >= T_c; thresholds = tail quantile `q_pres` of the synthetic present pool (OP1).
- Anomaly set `A` = the `hist_dist` and `dChroma` members of `K` (unrelated colour/texture).
- Replacement set `R` (positive evidence that the region is flat/dark/surface-like): `dL` <= T_dL_abs, `log_grad_ratio` <= T_g_abs, `dark_frac` >= T_dk_abs at tail quantile `q_abs` = 1 % (OP2) of the synthetic present pool. Hence R is a stricter subset of K minus A.
- M1 (reference path only): `changed` iff `hist_change` >= T_hc (OP3). `hist_change` is used because it is rotation-invariant (review (a): rotated vs absent AUC .99).

### D44 - Rule table (first matching row wins)
**No-reference path (M2 + M3; no M1):**
| # | condition | status | reason |
|---|---|---|---|
| 0 | no solid mask region | NOT VISIBLE IN THIS VIEW | |
| 1 | any gate fires | UNCERTAIN | gate codes |
| 2 | M3 SUPPORT, K empty, no window-edge hit | PRESENT | `STRUCTURE_SUPPORTED_NO_CONTRADICTION` |
| 3 | M3 SUPPORT, window-edge hit, K empty | UNCERTAIN | `WINDOW_EDGE` |
| 4 | M3 SUPPORT, K non-empty | UNCERTAIN | `M3_SUPPORT_CONTRADICTED_BY:<cues>` (D39) |
| 5 | M3 NONE, A non-empty | UNCERTAIN | `ANOMALOUS_APPEARANCE` (D41) |
| 6 | M3 NONE, R non-empty | ABSENT | `NO_STRUCTURE_SURFACE_LIKE:<cues>` |
| 7 | M3 NONE, R empty | UNCERTAIN | `NO_STRUCTURE_APPEARANCE_INCONCLUSIVE` |
**Reference path (M1 + M2 + M3):**
| # | condition | status | reason / flag |
|---|---|---|---|
| 0-1 | as above | | |
| 2 | not changed, and not (M3 NONE and R non-empty) | PRESENT | `UNCHANGED_VS_REFERENCE`; flag `ORIENTATION_CHANGED` if the reference-based pose measurement says so (OP4) |
| 3 | not changed, M3 NONE and R non-empty | UNCERTAIN | `M1_UNCHANGED_BUT_M2_M3_SURFACE_LIKE` |
| 4 | changed, M3 SUPPORT | UNCERTAIN | `M1_CHANGED_M3_SUPPORT` (+ cues in K) |
| 5 | changed, M3 NONE, A non-empty | ABSENT | `OVERWRITTEN` (D24; reference path only) |
| 6 | changed, M3 NONE, R non-empty | ABSENT | `REPLACED_BY_SURFACE:<cues>` |
| 7 | changed, M3 NONE, A and R empty | UNCERTAIN | `CHANGED_NO_STRUCTURE_INCONCLUSIVE` |
Rule 4 is deliberately UNCERTAIN: M3 support on a changed region is the scribble case (R6).

### D45 - Operating points (declared in advance; thresholds come out of these, not out of held-out data)
- **OP1 (PRESENT side, user's example):** all contradiction cues share one tail fraction `q_pres`, the smallest of {1, 2, 5, 10, 15, 20} % for which the **false-PRESENT rate on the reachable synthetic absent edits (flat paint, inpaint, dense scribble, hole; rules 2-4 of the no-reference table) is <= 5 %**. Each T = that tail quantile of the cue over the synthetic present pool (none, rotate, shift, brightness/contrast, blur, noise, jpeg; includes BG_00 intact). If 5 % is not reachable at 20 %, use 20 % and report the achieved rate. The cost (share of synthetic present samples that end non-PRESENT) is reported for every q. Texture swap, mid and partial scribbles are reported separately and are NOT part of the target (texture swap is a known unreachable case, D41).
- **OP2 (ABSENT side):** `q_abs` = 1 %: at most 1 % of each replacement cue's synthetic present pool can fire R.
- **OP3 (reference path "changed"):** `T_hc` = 95th percentile of `hist_change` over the synthetic present pool (none, rotate, shift, photometric): <= 5 % of unchanged/moved/rotated present samples are called changed.
- **OP4 (pose flag):** rotation about the part centroid is estimated by rotating the reference window (-60..+60 deg, 2 deg steps, small translation search) and maximising normalised cross-correlation with the test window inside the part box; gain = NCC(best) - NCC(0 deg). `ORIENTATION_CHANGED` iff |theta| >= 8 deg (a priori, below the synthetic range 15-45 deg) and gain >= the 98th percentile of the gain over non-rotated synthetic present samples (none, shift, photometric). Detection on synthetic rotate is reported. Not taken from M3's selected angle.

### D47 - FROZEN THRESHOLDS (calibrated on the synthetic set + BG_00 only; written before the held-out run) 
Generated by `python -m cadeval.calibrate` -> `config/thresholds.toml`; the table below is a copy.

| threshold | value | how it was chosen |
|---|---|---|
| `q_pres` (tail of each contradiction cue) | 0.10 | OP1: smallest q in [0.01, 0.02, 0.05, 0.1, 0.15, 0.2] with false-PRESENT <= 5% on reachable synthetic absent edits (reached) |
| `dL` <= | 0.000 | 10% tail of the synthetic present pool (n=247) |
| `log_grad_ratio` <= | -0.003 | 10% tail of the synthetic present pool (n=247) |
| `dark_frac` >= | 0.098 | 10% tail of the synthetic present pool (n=247) |
| `hist_dist` >= | 0.780 | 10% tail of the synthetic present pool (n=247) |
| `dChroma` >= | 1.962 | 10% tail of the synthetic present pool (n=247) |
| replacement `dL` <= | -6.527 | OP2: 1% tail of the synthetic present pool |
| replacement `log_grad_ratio` <= | -0.279 | OP2: 1% tail of the synthetic present pool |
| replacement `dark_frac` >= | 0.133 | OP2: 1% tail of the synthetic present pool |
| `hist_change` changed >= | 0.450 | OP3: 95% quantile over the synthetic present pool |
| pose gain >= | 0.000 | OP4: 98% quantile over 208 non-rotated synthetic samples; |theta| >= 8.0 deg a priori |
| `inhom` > | 0.836 | D42: 1.5 x max over 13 BG_00 intact annuli (0.557), floor 0.1 |
| alignment prominence < | 0.250 | 0.5 x BG_00 prominence (0.500); or boundary hit |
| saturated core share > | 0.5 | a priori; BG_00 max = 0.004 |
| M3 SUPPORT iff p <= | 0.05 | D31 convention |


Pose: on synthetic rotate (15-45 deg) the flag fires on 100% of 39; on 208 non-rotated samples it fires on 0.0%.

**Declared-procedure outcomes that deserve a warning (all on tuning data):**
- OP1 reached the 5 % false-PRESENT target only at q_pres = 0.10, where **57 % of synthetic present samples are NOT called PRESENT** (cost). On the 13 intact BG_00 parts the no-reference path gives 4 PRESENT and 9 UNCERTAIN: 3 `WINDOW_EDGE` (D31/D32), 4 single-cue contradictions (`dark_frac` x2, `dL`, `hist_dist`+`dChroma`), 2 `NO_STRUCTURE_APPEARANCE_INCONCLUSIVE` (weak structure, p = 0.46 and 0.12). The rules are conservative by construction; I did not loosen them after seeing this.
- The pose-gain threshold came out **degenerate (0.000)**: non-rotated synthetic samples always peak at 0 deg, so the 98th percentile is 0 and the flag reduces to |theta_hat| >= 8 deg. Kept as declared; limitation stated.
- Intact-annulus `inhom` for BG_00 part 16 is 0.557 (small M8 nut at a recess edge), so `T_inhom` = 0.836 is loose: only an annulus that is *mostly* another colour is gated. 13 annuli only.
- M3 p-value is bounded below by 1/41 = 0.024 (40 null placements).

### D48 - FIRST HELD-OUT RUN of (b) (frozen configuration d85c00a94269477e, 2026-12-07) and what review of it found
Numbers: `outputs/heldout_first_run/` (read-only snapshot) = `outputs/classifier/` at that moment. **Nothing in the classifier was changed after the run.** Any later change makes every later number "EXPOSED TO HELD-OUT".
- Held-out counts (translation alignment): reference path 37 correct of 37 decided, 0 wrong, 4 UNCERTAIN (3 body parts `NO_SURFACE_REFERENCE`, head 25). No-reference path 16 correct of 17 decided, 1 false-ABSENT, 0 false-PRESENT, 32 UNCERTAIN, 78 NOT VISIBLE.
- Head 25 (TestImage3): UNCERTAIN in both paths. M3 SUPPORT (p 0.024, S 0.45) contradicted by `dL` -4.14 (<= 0.00) and `dChroma` +4.40 (>= 1.96) (no-reference rule 4); with the reference, `hist_change` 0.51 (>= 0.45) = changed and M3 supports (ref rule 4). Not forced.
**Defects/limits found when reviewing the first run (listed, NOT fixed):**
1. **`NULL_UNAVAILABLE` gate missing from D43** (it was in D31). TestCase2 part 2 (large cover, p = nan: no valid null placements) was treated as "M3 NONE" and, with `log_grad_ratio` -0.30 <= -0.279, became ABSENT = the only wrong decision (false-ABSENT). Proposed fix: M3 unavailable => UNCERTAIN `NULL_UNAVAILABLE` (affects exactly that one held-out record).
2. **`T_inhom` (0.836) is too loose to fire on the case that motivated R11**: TestCase2 part 15 has `inhom` 0.34 (annulus spans a red object behind the plate edge, `dChroma` +19.3); it ended UNCERTAIN via `ANOMALOUS_APPEARANCE`, i.e. for the contaminated-annulus reason the gate was meant to catch. BG_00 part 16 (0.557) set the loose maximum.
3. **Pose angle reaches the search limit**: `ORIENTATION_CHANGED` fires for TestImage2 parts 24 and 10 (theta -60 and -54 deg, gain 0.39 and 0.43) but -60 is the +-60 deg search limit and a hexagon repeats every 60 deg: the flag is supported, the magnitude is not.
4. **Reference-path 37/37 is easy by construction**: the test images are pixel-identical to the reference outside the edits (D18), so unchanged parts are unchanged.
5. **Washer 7 in TestImage3 looks scribbled in the diagnostic but is called PRESENT (no-reference path)**; ground truth marks it ambiguous (not scored). No against-presence cue fired (`dChroma` 1.69 vs 1.96, `hist_dist` 0.48 vs 0.78).
6. **Alignment models differ on 13 of 106 visible decisions**: the scaled model turns 11 window-edge UNCERTAIN parts into PRESENT (all expected present), 1 ABSENT (part 2) into UNCERTAIN and 1 ambiguous PRESENT into UNCERTAIN. Not used to choose the model (D30 stability criterion stands).
7. Several decisions sit near thresholds: head 25 `hist_change` 0.51 vs 0.45; TestCase2 part 19 `hist_dist` 0.81 vs 0.78; part 28 `dChroma` 2.12 vs 1.96.

### D49 - NULL_UNAVAILABLE fix (spec defect) and PRE-REGISTRATION of the annulus-straddle test for `T_inhom` (2026-12-07)
**Written before the straddle code exists and before any run of it.**
**(1) NULL_UNAVAILABLE fix.** Gate added to `classify.gates`: surface reference present and M3 `p` not finite => `UNCERTAIN: NULL_UNAVAILABLE`, both paths. This restores D31; it is a spec defect, not a tuning change. Unit test `test_null_unavailable_is_uncertain_not_absent`. Re-run #1 (hash c832cf58...) contains only this change; every number from it is **EXPOSED TO HELD-OUT**; first-run numbers (d85c00a94269477e) stay in `outputs/heldout_first_run/`.
**(2) Why `T_inhom` = 0.836 when BG_00 part 16 is 0.557.** `T_inhom` = 1.5 x (largest intact-annulus `inhom`, part 16 = 0.557); part 16 is a small nut whose annulus already crosses a recess edge. That sets a *loose* limit. Additionally, by construction `inhom` (share of annulus pixels with Lab dE > 12 from the annulus MEDIAN) cannot exceed about 0.5 when the annulus is two regions (the median lies in the larger one, so only the smaller region counts). A limit of 0.836 can therefore only fire on annuli made of three or more clearly different colours. This is a metric property I did not state in D42; it is a design flaw found while preparing this test, not a result of any held-out case.
**(3) Straddle experiment (synthetic + intact tuning photo only; no held-out image is opened).**
- Geometry, fixed now: for each of the 13 intact tuning-photo parts that have an annulus, take the annulus at the global offset (the same mask M2 uses). Pick a direction phi (seeded: `synth.seed`, part id, colour, rep). Paint the annulus pixels whose projection onto phi lies beyond the quantile that leaves exactly a fraction f of the annulus painted. Core and gap are not touched. Edge feathered with a 1.5 px Gaussian.
- f in {0.25, 0.50, 0.75}; colours: green (50,160,70), purple (130,50,150), and `shade` = annulus median x 0.6 (same hue, much darker: another surface in shadow); 2 angle reps. 13 x 3 x 3 x 2 = 234 samples. No colour or fraction was taken from any held-out part. (Author knows TestCase2 part 15 had `inhom` 0.34 and that the real contaminating object was red; I chose f_min = 0.25 as "a quarter of the annulus", a round number, before computing anything.)
- Metric unchanged (dE 12, sigma 2). Only `T_inhom` may move.
- Declared operating rule: candidate T on grid {0.10, 0.15, ..., 0.85}; choose the **largest** T such that >= 90 % of the 234 straddle samples have `inhom` > T. The result is **clean** only if that T also gates **at most 1 of the 13** intact annuli (`inhom` > T). If clean: `T_inhom` := that T. If not clean: `T_inhom` stays 0.836 and the README states that the gate did not fire on its motivating case and cannot fire on two-region annuli.
- **Prediction recorded before running (so it can be wrong):** because of the 0.5 ceiling and the f = 0.75 samples (minority share 0.25), the largest T meeting 90 % is about 0.2-0.25; intact parts 16 (0.557) and 32 (0.293) would then both be gated => 2 > 1 => NOT clean.
- **Results (run 2026-12-07; `outputs/calibration/straddle.md`, `tables/straddle_*.csv`, `fig_N_straddle_inhom.png`):**
  - **NOT CLEAN.** Largest T meeting the 90 % coverage rule = 0.15, and at 0.15 two intact annuli are gated (parts 16 and 32) > the allowed 1. `T_inhom` therefore **stays 0.836** (the calibrate step reports this automatically and keeps the old rule). My written prediction of "not clean" was right; my predicted T (0.20-0.25) was off (0.15).
  - **Correction of the claim in (2):** I wrote that `inhom` cannot exceed about 0.5 for a two-region annulus. That is wrong at a 50/50 split: the median colour is then a blend of the two regions, both halves count as "different", and `inhom` ~ 0.99 (green/purple, f = 0.50). For unequal splits `inhom` equals the minority share (f = 0.25 and 0.75 painted: median 0.27-0.31, ~0.3). So the metric is **non-monotonic in the contamination** and 0.836 fires only on near-even splits; a quarter-contaminated annulus reads ~0.3. The darker same-hue `shade` samples are weaker still (f = 0.50: median 0.13).
  - Consequence: with the metric as defined, no single T separates "annulus mostly one surface" from "a quarter of it is another object" without also gating intact parts 16 (0.557, recess edge) and 32 (0.293). I did not redesign the metric (out of scope for this step; the user's rule was: if not clean, document and leave). A redesign candidate for the report: use the minority-cluster share from a 2-means split in Lab instead of the distance to the median; **not adopted, not evaluated**.
  - README states: the gate did not fire on its motivating case (TestCase2 part 15, `inhom` 0.34) and, by construction, fires only on near-even splits.

### D50 - PRE-REGISTRATION: time-boxed attempt at a no-reference "hole vs plate bolt" cue (opened 2026-12-07 12:16 local, box ~2 h)
**Written before any cue code exists.** Motivation (user, review of (b) item 5): in TestCase2 the no-reference path decides none of the bolts; absolute brightness cannot separate holes from plate bolts (D38 addendum). The author has already seen that holes 30/31 and bolts 28/29 ended UNCERTAIN in the first run (R1); no held-out value is used below.
- **Idea:** a round hole sits inside a hexagonal CAD outline, so image edges can follow the outline only where the circle is tangent to the hexagon's flat sides (mid-edge) and not at its corners; a present hex head also has edges at the corners. Per-contour-point support (`hit_mask`, `sel_pts` from M3 at its selected candidate) is already computed. Corner points = contour points whose local turning angle (over +-3 of N points) is >= 20 deg on the CAD outline; mid-edge points = the middle half of each straight run between corners.
- **Candidates (two, each evaluated on its own; no others will be tried):** `corner_support` = hit rate at corner points (present-like = high); `edge_minus_corner` = hit rate at mid-edge points minus hit rate at corner points (hole-like = high). Undefined (NaN) for outlines with fewer than 3 corners (washers, circles, edge-on views).
- **Data:** synthetic set (same seeds, `cadeval.synth`) and the 13 intact tuning-photo parts. Hex parts with >= 3 corners only (n is small: a handful of parts x 3 reps; stated limitation). Held-out images are not opened.
- **Module first:** `cadeval/holecue.py` writes per-sample cue values and per-cue AUC (hole vs synthetic-present pool; hole vs the other reachable absent edits) with a bootstrap 95 % interval.
- **Adoption criteria (all must hold, otherwise NOT adopted):**
  A1. AUC (hole vs present pool, hex parts) >= 0.85 and its bootstrap 95 % lower bound >= 0.70.
  A2. As a mock rule "cue beyond T_hole AND (some contradiction cue K fired OR M3 not SUPPORT) => ABSENT: HOLE_LIKE_OUTLINE" with `T_hole` at the 1 % tail of the synthetic present pool (same convention as OP2), on the synthetic set: hole samples (hex parts) called ABSENT rise by >= 30 percentage points over the frozen rules, **and** false-ABSENT on the synthetic present pool stays 0, **and** false-ABSENT on the 13 intact tuning-photo parts stays 0, **and** false-PRESENT on the reachable absent edits does not increase.
- **If adopted:** added to `classify.py` (no-reference path only, reason code `HOLE_LIKE_OUTLINE`, treated as ABSENT-evidence only when no PRESENT-supporting evidence contradicts it), thresholds in `thresholds.toml` from the synthetic set, unit test, a second held-out re-run labelled EXPOSED. **If not adopted:** nothing in the classifier changes; results documented here and in the README; the module stays as a documented negative result.
- **Reporting commitment:** whatever the outcome, I will then print the two cue values for TestCase2 parts 28-31 as a diagnostic labelled EXPOSED (not used for any decision).
- **Results (module run 2026-12-07; `outputs/holecue/holecue.md`, `tables/holecue_samples.csv`):** **NOT ADOPTED. A1 fails.** `corner_support`: AUC hole vs present pool 0.61, bootstrap 95 % [0.53, 0.69] (needed >= 0.85 and lower bound >= 0.70). `edge_minus_corner`: AUC 0.40 [0.30, 0.50], i.e. below chance in the declared direction. A2 was therefore not run. The box ended early because the pre-registered gate failed; I did not try a third variant (D50 allowed two). Classifier unchanged.
  - Why it likely failed (stated as a hypothesis, not tested): the synthetic hole is a painted flat disc, not a real chamfered bore, and the corner finder reports 5-11 "corners" on washers and partially visible outlines, so it is not specific to hexagonal heads; only 13 intact hex-like parts, so n is small.
  - **Reporting commitment honoured (EXPOSED TO HELD-OUT, used for no decision; `outputs/holecue/holecue_testcase2_EXPOSED.md`):** `corner_support` for TestCase2 parts: bolts 28 = 0.58, 29 = 0.48; holes 30 = 0.13, 31 = 0.00 (part 19 side view 0.28, part 15 0.42). On these four real parts the cue points the right way, but n = 2 versus 2, the author has seen the labels, and the synthetic criterion failed, so this is not evidence for adoption. A future attempt would need a more realistic synthetic hole generated before looking at them.

### D51 - Output images (c): colours, labelling and the "alignment confidence is high" rule (written before the images were generated, 2026-12-07)
- **Colours (status only, never a reason):** PRESENT green, ABSENT red, UNCERTAIN yellow, NOT VISIBLE IN THIS VIEW grey. Colour is never the only cue: each label is `id` + one letter (P / A / U / N), and `ORIENTATION_CHANGED` adds a rotation mark (flag only; no angle is drawn).
- **Two images per (case, image, path):** `fourcolour_*` = the real photo with translucent status fills and outlines; `sidebyside_*` = real photo (same overlays) | CAD/mask render coloured with the same statuses. Every title names the path ("no-reference (M2+M3)" or "reference (M1+M2+M3)") and the image; every file name carries `noref` or `reference`.
- **CAD panel:** exact geometry, so every visible part is coloured. Parts with no solid mask region have no pixels to colour: they are listed in the caption as NOT VISIBLE IN THIS VIEW (grey).
- **Real-photo overlay rule (user: only where alignment confidence is high):** a part is drawn on the photo iff (i) the image-level global alignment is confident (not at the search boundary and prominence >= `align_prom_min`) AND (ii) the part's own placement is verified: its M3 match gate is `ACCEPTED` (p <= 0.05 and |shift| < 0.9 r). It is drawn at global offset + its M3 shift. **Reference path:** (ii) is evaluated on the reference photo (the intact photo is an input of that path), so a removed or scribbled part is still drawn where the reference shows it. **No-reference path:** (ii) is evaluated on the photo itself, so an ABSENT part (nothing to match) is *not* drawn on the photo; it appears on the CAD panel only. Parts not drawn are listed under the image.
- The overlay confidence is independent of the decision (an UNCERTAIN part with a verified placement is drawn yellow).
- **Results (18 images in `outputs/images/`, config c832cf583dd31ffb, EXPOSED TO HELD-OUT):** the rule is strict. In the no-reference path only parts whose own M3 match is accepted are drawn on the photo (e.g. TestImage: 6, 7, 9, 23, 26, 32); in the reference path only parts whose match on the reference photo is accepted (6, 9, 23, 26). **Consequence worth reviewing:** the removed bolt of TestImage (parts 10 and 24, ABSENT in the reference path) and the rotated bolt of TestImage2 (ORIENTATION_CHANGED) are red / flagged on the CAD panel but are **not drawn on the photo**, because their reference-photo match sits at the search-window edge (placement not verified). TestCase2 hole 31 and bolt 29 are likewise not drawn. Option for the user (not applied): also draw such parts as a dashed "approximate location" outline from the global offset, clearly labelled unverified.
- Fill opacity on the photo was lowered from 0.40 to 0.20 after the first render hid the evidence under the overlay (scribble on head 25, hole in TestCase2 part 30).

### D52 - Dashed expected-location outlines (user-approved 2026-12-07, after seeing D51's result)
- **Solid outline** = verified per-part match (D51 rule, unchanged). **Dashed outline (label marked `*`)** = expected location from the **global alignment only**, drawn for ABSENT parts and for PRESENT parts whose per-part match is not verified (e.g. at the window edge). It has its own legend entry ("dashed* = expected location (global alignment), not verified"), is never filled, and is drawn only if the image-level global alignment is confident. UNCERTAIN parts without a verified match are still not drawn on the photo.
- Every image caption shows the global alignment confidence (prominence vs the calibrated limit, boundary hit).
- **Meaning of ABSENT (stated in the README):** "not visibly present at the expected location", where the expected location comes from the global alignment of the CAD outline to the photo.

### D46 - Reporting rules for (b)
Per path and per part type: counts of correct, wrong (false-PRESENT and false-ABSENT separately), UNCERTAIN, the number decided next to the number correct, NOT VISIBLE separately. No accuracy percentage. Expected labels: `absent_or_uncertain` (head 25): ABSENT or UNCERTAIN accepted, PRESENT = miss; `ambiguous`: listed, not scored. For head 25 the status and the exact cues behind it are reported. `eval/ground_truth.json` is read only by `cadeval` (leak test, D36).

### D53 - Final verification pass before the submission package (2026-12-07)
- Clean-state `run_all` (generated outputs deleted first): exit 0, 23 tests OK, 832 s, in the existing `.venv`. A fresh virtual environment from `requirements.txt` failed to download packages (network errors), so it is **not verified**. Configuration hashes (first run `d85c00a94269477e`, current `c832cf583dd31ffb`), `outputs/heldout_first_run/` and the thresholds file were unchanged by the run; the decisions CSV was identical to re-run 1.
- All 16 final images and the 9 interim figures were opened. Findings: no clipped labels, wrong colours or misplaced outlines in the final images (centre outlines for parts 9 and 23 checked against the photo crop: the bolt is there). Cosmetic issues only: reference-path images have crowded labels at 16/32 and a small dashed mark for 27; the footer note text is small.
- Fixes made in this pass: BG_00 images now carry a title tag "TUNING SOURCE (not a test)" and the test images "HELD-OUT test image (exposed)"; the Problem 2 PDF no longer strands the heading of section 6 at the foot of a page (print CSS `break-after: avoid`).
- The Problem 2 document has sections 1-7 (3 PDF pages); no claim was kept that the Phase 3 results do not support.

### D54 - Option B: per-case command and plain-language images; the decisions are unchanged (2026-12-07)
- **Why:** the form takes output screenshots, so the images are what a reader will most likely judge; the evaluation harness could not be run on a single case folder (review finding B1: `DatasetError: not a folder: .../TestCase2`); several intact parts were left unmarked on the photo because D51 did not draw UNCERTAIN parts; titles and footers used module names and hashes.
- **What was added (evaluation/presentation layer only):** `cadeval/run_case.py` (one case folder in, images and a per-part CSV out, about 20 s per photo), `cadeval/plain_images.py` (the drawing), `tests/test_run_case.py` (6 tests). Input preparation in `run_case`, before the classifier: a JPEG stored sideways with an EXIF orientation tag is turned upright (the reader does not apply the tag); a photo or CAD render of another pixel size but the same aspect ratio (within 2 per cent) is resized to the mask size; any other mismatch is reported and the file is left out; folders with two JSON files or no mask fail with a plain message.
- **Reverses part of D51/D52:** UNCERTAIN parts are now drawn on the photo as dashed yellow outlines at the expected location from the global alignment (never solid, because the part's own match is not verified). Large housing parts (more than a quarter of the visible area) are not tinted or outlined. The legend says UNCERTAIN is "not a claim that the part is missing". The user chose option B on 2026-12-07 after being told this reverses D51; they did not comment on this item separately.
- **Not changed:** `src/cadcheck/` and `config/` (frozen hash `c832cf583dd31ffb` before and after), every rule and threshold, `output_images.py` (so `run_all` still regenerates the D51/D52 images in `outputs/images/`).
- **Verification:** all 170 per-part rows (status, reasons, flags) produced by the new command for TestImage1-3 (both paths) and TestCase2 are identical to the v1 decisions CSV. Scratch robustness runs on TestImage: a single-case folder with the assignment's names, a JPEG (quality 90) photo and a PNG mask works (4 PRESENT, 2 ABSENT, 8 UNCERTAIN against 5, 2, 7 for the PNG original: part 7 is PRESENT in the original and UNCERTAIN with the JPEG, see README); an EXIF-rotated JPEG works; a half-resolution photo works (resized back up; 4, 2, 8 in this one test); a folder with two cases gives a clear error. A first EXIF test of mine failed because I had tagged the file with the wrong orientation (8 instead of 6); the code applied the tag as written, so this was a test error, not a code error.
- **Limits:** none of this improves accuracy. JPEG compression can still flip a near-threshold part. Resizing changes pixels, so decisions at another resolution can differ from native resolution. `run_all`, `evaluate` and `output_images` still run only on this dataset's layout. A clean install from `requirements.txt` is still not verified.
- **Would be wrong if:** a reader takes the dashed yellow outlines as claims about those parts (check the legend wording first), or if a decision in the new images differs from the CSV of the same photo (it does not: 170 of 170 identical).
- **Later the same day:** the Problem 2 document was redrawn as a three-sheet architecture drawing (block diagram with implementation status per block, block specification table, constraints and validation sheet) at the author's request that it look like a real architecture document. The design content is unchanged; the orientation check is now its own block, C2. `docs/make_problem2_drawing.py` generates it. The single file for the Google form (`upload_to_form/output_screenshots.pdf`) holds a cover page with the author's name and registration number, 8 screenshots (every photo in the provided data) and these 3 sheets, 960 KB; the page-1 banner is a clickable link to the repository.
- **Code repository (2026-12-07):** the code was published as a public GitHub repository (code, tests, config, docs; no assignment data and no images made from it, commit author set to the GitHub no-reply address) and its link was put on page 1 of the form PDF. A fresh clone passes the 29 tests.
- **Review fixes to the form PDF (2026-12-07):** page 1 now states that the no-reference method made 17 PRESENT or ABSENT decisions of which 16 were scored correct and the 17th (washer 7, TestImage3) is an unscored ambiguous case and a known false-PRESENT risk, and that on the intact photo only 4 of the 14 visible parts are confirmed PRESENT. Sheet 3 of the Problem 2 drawing gained a box of upgrade paths (full 6-DoF pose from a 3D CAD and calibration; feature-based registration), marked as design options, not built.
- **Status:** ACTIVE

## Open items / unconfirmed assumptions
- ~~**Q1**~~ **RESOLVED (user, 2026-12-07):** `TestImage2` = present but rotated ⇒ expected all PRESENT (+ pose flag).
- ~~**Q2**~~ **RESOLVED (user, 2026-12-07) → D24:** ABSENT + `OVERWRITTEN` if clearly replaced by unrelated texture with no expected structure; else UNCERTAIN.
- ~~**Q3**~~ **RESOLVED (user, 2026-12-07):** `BG_00` = intact real photo, `FG_00` = CAD; confirmed from content (D27, `tables/0_roles_from_content.csv`).

## Risks register
| ID | Risk | Mitigation |
|----|------|-----------|
| R1 | Design not blind to test edits (I saw them in Phase 1) | D15; report limitation; no accuracy %. |
| R2 | TestCase2 path (no reference) is weaker; only 2 absent + 2 present examples | Flag lower confidence; don't hide. |
| R3 | Scribble/overwritten regions are edge-rich but not part-like | Structure + appearance evidence, not edge density alone. |
| R4 | Specular highlights/markings on real bolt heads | Photometric normalisation; saturation gate (D17). |
| R5 | Parts' layout is magnified vs the outline (parallax / CAD deviation): offsets up to ~±15 px that a global transform can't absorb | D31 gate; consider per-part search with null calibration (current), not a wider window. |
| R6 | M3 null is built on edge-poor surface, so any edge clutter (scribble) looks "significant" | Evaluate arc/orientation/closure variants and appearance evidence (M2/M1) before combining. |
| R7 | M3 cannot tell a hole from a bolt when hole edges lie near the CAD contour (no appearance model in the no-reference path) | Document as a limitation; combine with surface-likeness/sibling comparison. |
| R8 | The declared M2 directions (D34) assume bright, textured, unsaturated metal on painted bodies; dark, painted or bright-interior-hole cases invert them | Evaluate on synthetic bright/dark holes and brown/black/coloured scribbles; output UNCERTAIN where cues disagree (D38). |
| R9 | Held-out images were seen by the author (R1) and TestCase2 has only 2 absent + 2 present examples; synthetic edits are my own model of "what edits look like" | Tuning vs held-out labelled everywhere; no thresholds or accuracy %; synthetic only from the main photo (D35). |
| R10 | Same-type sibling median is contaminated when many siblings are absent, and meaningless for types with < 2 siblings | Measured in G5; the rule table must output UNCERTAIN (`NO_SIBLING_REFERENCE` / `SIBLINGS_CONTAMINATED`) rather than use it blindly. |
| R11 | The M2 annulus can span a different surface/background (TestCase2 part 15 sits at a plate edge: `dChroma` +19 from the background behind it) | Quality gate on annulus homogeneity before M2 is used (decided in (b)); until then M2 values for edge parts are not trusted. |
| R12 | The frozen rules are conservative: most held-out no-reference decisions are UNCERTAIN (window-edge hits, single-cue contradictions, weak structure) | Reported as counts with reason codes; any loosening is an "exposed to held-out" change. |
| R13 | A rule-table gap (missing `NULL_UNAVAILABLE`) produced the only wrong held-out decision | D48 item 1; fix proposed, not applied. |

## Change history
| Date | Change | Reason |
|------|--------|--------|
| 2026-12-07 | Log created from Phase 1 | Phase 1 inspection |
| 2026-12-07 | Added D11–D19, R1–R4; Q1 resolved | Phase 2 design; user confirmed TestImage2 |
| 2026-12-07 | Added D20–D29 | User's Phase 2 review refinements |
| 2026-12-07 | Added D30–D33; Q2, Q3 resolved | Phase 3a interim review |
| 2026-12-07 | D21 revised (fixed ±30° rotation cap instead of symmetry-derived) | Symmetry spectrum unreliable under perspective (Phase 3 data check) |
| 2026-12-07 | D30 revised: translation-only default, scaled optional, stability criterion declared in advance | User decision (scale ±0.3 % unstable; outline fit misses layout magnification) |
| 2026-12-07 | Added D34–D38, R8–R9; ground truth for head 25 = absent_or_uncertain | User decisions for the appearance/change modules and synthetic set |
| 2026-12-07 | Added D39, D40, R10, R11; D35 revised (texture_swap bug, hole range, scribble_mid); D31 note | User addendum (gate is not presence evidence; relative cue candidates) and run-1 gallery review |
| 2026-12-07 | D40 revised (sibling = diagnostic only, CAD-expected rejected); added D41-D46 incl. rule table and operating points BEFORE any held-out run of (b) | User decisions after review (a) |
| 2026-12-07 | Added D47 (frozen thresholds from synthetic + BG_00) | Calibration run before any held-out run of (b) |
| 2026-12-07 | Added D48, R12-R13: first held-out run of (b) and defects found | Review of the first run; classifier unchanged since the run |
| 2026-12-07 | Added D49-D53 (NULL_UNAVAILABLE fix, straddle test, hole cue not adopted, overlay and dashed-outline rules, final verification pass) | Review of (b), user decisions on (c), verification before submission |
| 2026-12-07 | Added D54 (option B: per-case command and plain-language images; decisions unchanged) | User chose option B after the independent reviews of the v1 package |
