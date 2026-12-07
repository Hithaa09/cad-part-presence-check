import textwrap, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages

SUP = "/System/Library/Fonts/Supplemental/"
for f in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"):
    fm.fontManager.addfont(SUP + f)
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 3, "text.color": "black"})

W, H = 116.9, 82.7           # A4 landscape, 1 unit = 0.1 in
AUTHOR = "VizExperts assignment submission"  # set your own name here
LINE = 1.22                  # line height factor

def page(title, sub, sheet):
    fig = plt.figure(figsize=(W / 10, H / 10))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.add_patch(Rectangle((3, 3), W - 6, H - 6, fill=False, lw=1.4, ec="black"))
    ax.text(6, 77.2, title, fontsize=14, fontweight="bold", va="center")
    ax.text(6, 73.6, sub, fontsize=7.6, va="center", color="#222222")
    # title block
    y0, h = 3, 7.5
    cells = [(3, 58, "TITLE", "Problem 2: position, orientation and dimensional check. High-level system architecture"),
             (61, 28, "PREPARED BY", AUTHOR),
             (89, 15, "STATUS", "Design only, not implemented"),
             (104, 9.9, "SHEET", sheet)]
    for x, w, lab, val in cells:
        ax.add_patch(Rectangle((x, y0), w, h, fill=False, lw=1.0, ec="black"))
        ax.text(x + 0.8, y0 + h - 1.1, lab, fontsize=5.2, va="center", color="#444444")
        for i, ln in enumerate(textwrap.wrap(val, int(w * 1.55))):
            ax.text(x + 0.8, y0 + h - 3.3 - i * 1.7, ln, fontsize=7.3, va="center", fontweight="bold" if lab != "TITLE" else "normal")
    return fig, ax

def need(lines, w, fs):
    return len(lines)

def wrap(text, w, fs):
    chars = max(8, int((w - 1.6) * 72 / 10 / (fs * 0.56)))
    return textwrap.wrap(text, chars)

STY = {  # fill, edge width, linestyle, double
    "exists": ("white", 1.9, "-", False),
    "partly": ("white", 1.5, "-", True),
    "build": ("white", 1.5, (0, (4, 2.2)), False),
    "given": ("white", 1.0, "-", False),
    "notsample": ("white", 1.0, (0, (1.2, 1.6)), False),
}
TAG = {"exists": "EXISTS", "partly": "PARTLY EXISTS", "build": "TO BUILD", "given": "", "notsample": ""}

def block(ax, x, y, w, h, head, paras, style, fs=6.8, hs=8.0):
    fc, lw, ls, dbl = STY[style]
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="black", lw=lw, ls=ls))
    if dbl:
        ax.add_patch(Rectangle((x + 0.55, y + 0.55), w - 1.1, h - 1.1, fill=False, ec="black", lw=0.7))
    pad = 1.3 if dbl else 0.9
    hl = wrap(head, w - 0.4, hs * 0.92)
    cy = y + h - 1.15
    for ln in hl:
        ax.text(x + pad, cy, ln, fontsize=hs, fontweight="bold", va="center"); cy -= hs * LINE / 72 * 10
    cy -= 0.35
    for p in paras:
        for ln in wrap(p, w - (pad - 0.9) * 2, fs):
            ax.text(x + pad, cy, ln, fontsize=fs, va="center"); cy -= fs * LINE / 72 * 10
        cy -= 0.25
    tag = TAG[style]
    low = cy - 0.5
    if tag:
        ax.text(x + w - pad, y + 1.1, tag, fontsize=5.2, fontweight="bold", va="center", ha="right", color="#222222")
        low = cy - 0.5 - 1.2
    if low < y - 0.01:
        print(f"OVERFLOW in block '{head}': text bottom {low:.1f} < block bottom {y:.1f}", file=sys.stderr)

def flow(ax, pts, dashed=False):
    xs, ys = zip(*pts)
    ls = (0, (3, 2)) if dashed else "-"
    ax.plot(xs, ys, color="black", lw=1.05, ls=ls, solid_capstyle="butt", zorder=1)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color="black", lw=1.05, shrinkA=0, shrinkB=0, mutation_scale=8), zorder=2)

# ======================= sheet 1: diagram
def sheet1():
    fig, ax = page("System architecture", "Checks every part that Problem 1 found PRESENT against the CAD for position, orientation and dimensions. "
                   "Each block is marked by how much of it exists in the code today (see key).", "1 of 3")
    bands = [("INPUTS", 5.5, 31), ("PREPARATION", 33, 60.5), ("CHECKS, one per PRESENT part", 62.5, 88), ("DECISION AND OUTPUT", 90, 111.5)]
    for lab, x0, x1 in bands:
        ax.text((x0 + x1) / 2, 69.4, lab, fontsize=7.4, fontweight="bold", ha="center", va="center")
        ax.plot([x0, x1], [67.6, 67.6], color="black", lw=0.9)
    for x in (32, 61.5, 89):
        ax.plot([x, x], [16.5, 67.6], color="#999999", lw=0.6, ls=(0, (1, 2.5)))
    # inputs
    IX, IW = 7, 22
    block(ax, IX, 58, IW, 8, "A1  Real photograph", ["Image of the physical assembly."], "given")
    block(ax, IX, 46, IW, 10, "A2  CAD render, mask, parts JSON", ["2D render of the CAD; mask pixel value = part id; JSON lists id and name of every part."], "given")
    ax.text(IX + IW / 2, 43.2, "added for metric output; not in the sample data", fontsize=5.8, style="italic", ha="center", va="center", color="#222222")
    block(ax, IX, 34.5, IW, 6.5, "A3  3D CAD with units, tolerances", ["Size and position limits per part."], "notsample", hs=7.4)
    block(ax, IX, 26, IW, 6.5, "A4  Scale reference, calibration", ["Marker or known edge in the part's plane."], "notsample", hs=7.4)
    block(ax, IX, 18, IW, 6.5, "A5  Extra views or depth (optional)", ["Stereo pair or structured light."], "notsample", hs=7.4)
    # preparation
    PX, PW = 36, 22
    block(ax, PX, 54, PW, 12, "S0  Intake and validation", ["Roles found from file content, mask cleaning.", "Checks units, tolerance and scale reference."], "partly")
    block(ax, PX, 36, PW, 12, "S1  Presence gate (Problem 1)", ["PRESENT / ABSENT / UNCERTAIN / NOT VISIBLE.", "Only PRESENT parts with a verified placement continue."], "exists")
    block(ax, PX, 18, PW, 12, "S2  Global alignment and confidence", ["2D translation of the CAD outline onto the photo; confidence from peak prominence and a search-boundary check."], "exists")
    # checks
    CX, CW = 66, 20
    block(ax, CX, 54, CW, 12, "C1  Position check", ["Offset of the part from its expected place, converted to CAD units. Uncertainty includes the alignment error (about 4.4 px RMS here)."], "partly", fs=6.5)
    block(ax, CX, 36, CW, 12, "C2  Orientation check", ["Angle against the CAD, reduced by part symmetry (hexagon repeats every 60 deg, washer has none). Today: a flag only."], "partly", fs=6.5)
    block(ax, CX, 18, CW, 12, "C3  Dimension check", ["Fit ring, hexagon (across flats) or contour; scale from a known dimension in the same plane. Size with fit and scale error."], "build", fs=6.5)
    # decision
    DX, DW = 93, 18.5
    block(ax, DX, 46, DW, 20, "S3  Tolerance decision", ["Compares each measurement and its uncertainty with the tolerance.", "WITHIN, OUT OF TOLERANCE or UNDETERMINED, with a reason code.", "If the uncertainty is larger than the margin the answer is UNDETERMINED, never forced."], "build")
    block(ax, DX, 28, DW, 12, "S4  Report", ["Overlay: verified outline solid, expected place dashed.", "Value with uncertainty, flags, one row per part."], "partly")
    # flows
    flow(ax, [(IX + IW, 62), (PX, 62)])
    flow(ax, [(IX + IW, 51), (32.2, 51), (32.2, 58), (PX, 58)])
    for yy in (37.7, 29.2, 21.2):
        ax.plot([IX + IW, 34.2], [yy, yy], color="black", lw=1.05, ls=(0, (3, 2)))
    ax.plot([34.2, 34.2], [21.2, 37.7], color="black", lw=1.05, ls=(0, (3, 2)))
    flow(ax, [(34.2, 37.7), (34.2, 55.5), (PX, 55.5)], dashed=True)
    flow(ax, [(47, 54), (47, 48)])
    flow(ax, [(47, 36), (47, 30)])
    ax.plot([PX + PW, 62.5], [24, 24], color="black", lw=1.05)
    ax.plot([62.5, 62.5], [24, 60], color="black", lw=1.05)
    for yy in (60, 42):
        flow(ax, [(62.5, yy), (CX, yy)])
    flow(ax, [(62.5, 24), (CX, 24)])
    ax.text(60.6, 42, "PRESENT parts, verified placement", fontsize=5.8, rotation=90, ha="center", va="center", style="italic")
    for yy in (60, 42, 24):
        ax.plot([CX + CW, 89.8], [yy, yy], color="black", lw=1.05)
    ax.plot([89.8, 89.8], [24, 60], color="black", lw=1.05)
    flow(ax, [(89.8, 58), (DX, 58)])
    flow(ax, [(DX + DW / 2, 46), (DX + DW / 2, 40)])
    # key
    ky = 13.6
    ax.text(6, ky + 1.7, "KEY", fontsize=6.4, fontweight="bold", va="center")
    items = [("exists", "exists in the code"), ("partly", "partly exists"), ("build", "to build"), ("given", "given in sample data"), ("notsample", "not in sample data")]
    x = 11
    for st, lab in items:
        fc, lw, ls, dbl = STY[st]
        ax.add_patch(Rectangle((x, ky), 4.2, 3.4, fc=fc, ec="black", lw=lw * 0.8, ls=ls))
        if dbl: ax.add_patch(Rectangle((x + 0.4, ky + 0.4), 3.4, 2.6, fill=False, ec="black", lw=0.6))
        ax.text(x + 5.2, ky + 1.7, lab, fontsize=6.4, va="center"); x += 5.2 + len(lab) * 0.5 + 1.8
    ax.plot([x, x + 5], [ky + 1.7, ky + 1.7], color="black", lw=1.05); ax.text(x + 6.2, ky + 1.7, "data flow", fontsize=6.4, va="center"); x += 6.2 + 9 * 0.5 + 1.8
    ax.plot([x, x + 5], [ky + 1.7, ky + 1.7], color="black", lw=1.05, ls=(0, (3, 2))); ax.text(x + 6.2, ky + 1.7, "added input", fontsize=6.4, va="center")
    ax.text(6, 11.8, "Metric context (units, tolerance, scale, calibration) is validated in S0 and travels with the data to C1, C3 and S3. Without it, results stay in pixels.", fontsize=6.4, va="center", style="italic")
    return fig

# ======================= sheet 2: block specification table
def sheet2():
    fig, ax = page("Block specification", "Purpose, interfaces and current status of every block in the architecture drawing (sheet 1).", "2 of 3")
    cols = [("BLOCK", 6, 24), ("PURPOSE", 30, 36), ("INPUT", 66, 21), ("OUTPUT", 87, 21), ("IN THE CODE TODAY", 108, 0)]
    xs = [6, 27, 51, 69, 88, 111]   # column edges
    heads = ["BLOCK", "PURPOSE", "INPUT", "OUTPUT", "IN THE CODE TODAY"]
    rows = [
        ("S0  Intake and validation", "Find file roles from content, clean the mask, check that units, tolerance and a scale reference are present.", "Photo, render, mask, parts JSON; optional A3 to A5", "Validated case; metric context or a flag that it is missing", "Partly: roles by content and mask cleaning exist; unit, tolerance and scale checks do not."),
        ("S1  Presence gate (Problem 1)", "Decide which parts are present. Only PRESENT parts with a verified placement go on to the checks.", "Validated case", "PRESENT / ABSENT / UNCERTAIN / NOT VISIBLE per part, reason codes", "Exists; evaluated separately (README, decision log)."),
        ("S2  Global alignment and confidence", "Place the whole CAD outline on the photo and say how far that placement can be trusted.", "Photo, render, mask", "2D translation, confidence (peak prominence, boundary check)", "Exists. Residual after alignment: about 4.4 px RMS on the 4032 px wide main photo, 3.7 px on TestCase2."),
        ("C1  Position check", "Measure how far a present part sits from where the CAD says it should be.", "Aligned part outline, S2 confidence, scale", "Offset in CAD units with uncertainty (includes alignment error)", "Partly: offset exists in pixels (local search; WINDOW_EDGE flag at the search limit). CAD units do not."),
        ("C2  Orientation check", "Measure how far a part is turned against the CAD.", "Part crop, reference photo (reference path)", "Angle, reduced by symmetry, with uncertainty", "Flag only (ORIENTATION_CHANGED, reference path). The angle hit the +-60 deg search limit on the rotated hexagon, so none is reported."),
        ("C3  Dimension check", "Measure the visible size of a part and compare it with the CAD size.", "Part crop, scale from a known dimension in the same plane", "Size in CAD units with uncertainty (fit error plus scale error)", "To build. Washers and heads are seen as ellipses, so one scale for every part would be wrong."),
        ("S3  Tolerance decision", "Compare each measurement and its uncertainty with the tolerance of that part.", "Measurements from C1 to C3, tolerances (A3)", "WITHIN / OUT OF TOLERANCE / UNDETERMINED, reason code", "To build. UNDETERMINED whenever the uncertainty exceeds the margin; never a forced pass or fail."),
        ("S4  Report", "Show the result so that a person can check it quickly.", "Decisions from S3, flags, alignment confidence", "Overlay and a per-part table: value with uncertainty, flags", "Partly: overlay exists (verified outline solid, expected dashed); values with uncertainty do not."),
    ]
    top = 70.6
    ax.add_patch(Rectangle((xs[0], top - 3.2), xs[-1] - xs[0], 3.2, fc="white", ec="black", lw=1.0))
    for i, hd in enumerate(heads):
        ax.text(xs[i] + 0.8, top - 1.6, hd, fontsize=6.4, fontweight="bold", va="center")
    y = top - 3.2
    fs = 7.3
    for r in rows:
        lines = [wrap(c, xs[i + 1] - xs[i] + (0 if i else 0), fs) for i, c in enumerate(r)]
        lines[0] = wrap(r[0], xs[1] - xs[0], 7.8)
        n = max(len(l) for l in lines)
        h = n * fs * LINE / 72 * 10 + 1.9
        ax.add_patch(Rectangle((xs[0], y - h), xs[-1] - xs[0], h, fill=False, ec="black", lw=0.8))
        for i in range(1, 5):
            ax.plot([xs[i], xs[i]], [y, y - h], color="black", lw=0.6)
        for i, l in enumerate(lines):
            cy = y - 1.35
            for ln in l:
                ax.text(xs[i] + 0.8, cy, ln, fontsize=7.8 if i == 0 else fs, fontweight="bold" if i == 0 else "normal", va="center")
                cy -= (7.8 if i == 0 else fs) * LINE / 72 * 10
        y -= h
    ax.text(6, y - 2.6, "Interface rule: every check hands on {value, unit, uncertainty, reason code}. A block that cannot produce a value says so (UNDETERMINED) instead of passing on a guess.", fontsize=6.9, va="center", style="italic")
    print("table bottom y =", round(y - 2.6, 1), "(title block top = 10.5)", file=sys.stderr)
    return fig

# ======================= sheet 3: constraints, inputs, validation
def sheet3():
    fig, ax = page("Constraints, additional inputs and validation", "What one photograph cannot give, what has to be added for metric results, and how the design would be checked.", "3 of 3")
    def panel(x, w, head, items, numbered=True, top=68.5, fs=8.8, bottom=30):
        ax.add_patch(Rectangle((x, bottom), w, top - bottom, fill=False, ec="black", lw=1.0))
        ax.add_patch(Rectangle((x, top - 3.4), w, 3.4, fc="white", ec="black", lw=1.0))
        ax.text(x + 0.9, top - 1.7, head, fontsize=7.6, fontweight="bold", va="center")
        y = top - 6.0
        for k, (b, t) in enumerate(items, 1):
            lab = f"{k}.  " if numbered else ""
            first = True
            ls_ = wrap(f"{b}. {t}" if b else t, w - 3.2, fs)
            for j, ln in enumerate(ls_):
                if j == 0 and numbered:
                    ax.text(x + 0.9, y, f"{k}.", fontsize=fs, fontweight="bold", va="center")
                ax.text(x + 3.2, y, ln, fontsize=fs, va="center")
                y -= fs * LINE / 72 * 10
            y -= 1.6
        print('panel', head, 'content bottom', round(y, 1), file=sys.stderr)
        return y
    panel(6, 35, "A  Limits of a single image", [
        ("Depth and perspective", "One photograph has no depth. Stand-off, protrusion (how far a head sits proud) and out-of-plane tilt cannot be measured, and perspective changes apparent sizes and offsets across the image."),
        ("Absolute dimensions", "The scale differs with depth and viewing angle, so absolute dimensions from one uncalibrated image are not reliable; only ratios inside one plane are."),
        ("Symmetric parts", "A hexagonal head repeats every 60 deg and a round washer has no orientation, so only a changed or not-changed flag (a symmetry-reduced angle at best) is meaningful."),
        ("Small offsets", "Offsets smaller than the alignment error (about 4 to 5 px here) are undetermined."),
    ])
    panel(43, 35, "B  Inputs needed for metric results", [
        ("Camera calibration", "Intrinsics and distortion, or at least a stated focal length and sensor size."),
        ("Scale reference", "A feature of known size in the photo, in the same plane as the checked parts (marker or known edge)."),
        ("Multiple views or a depth sensor", "Stereo pair or structured light, for depth, protrusion and tilt."),
        ("CAD in 3D with units, and tolerances", "The sample JSON holds only an id, a name and a stencil value per part, and the render and mask are 2D, so none of this can be derived from the sample data."),
    ])
    panel(80, 31, "C  How it would be validated", [
        ("", "Render the CAD with known shifts, rotations and size changes over real photographs. The generator already used for Problem 1 does this for presence."),
        ("", "Measure the error against the size of the perturbation."),
        ("", "Keep tuning data and held-out data separate."),
        ("", "Check repeatability on several photographs of the same unmoved assembly."),
        ("", "Report error against perturbation size, not a single accuracy figure."),
    ])
    panel(6, 105, "D  Upgrade paths (design options, not built)", [
        ("Full pose from the 3D CAD", "With the 3D CAD and camera calibration, estimate the 6-DoF pose of the assembly (PnP from 2D-3D correspondences, or render-and-compare against the photo) in place of the 2D translation in S2. Position and orientation then become metric and per part."),
        ("Feature-based registration", "Register photos to each other (keypoints or edges) so that a reference photo need not be pixel-aligned with the test photo. The decision log describes this fallback; it is not implemented."),
    ], top=27.2, bottom=12.4, fs=8.2)
    return fig

if __name__ == "__main__":
    import io
    from PIL import Image
    out, raster = sys.argv[1], sys.argv[2]
    pages = []
    with PdfPages(out) as pdf:
        for f in (sheet1, sheet2, sheet3):
            fig = f(); pdf.savefig(fig)
            buf = io.BytesIO(); fig.savefig(buf, dpi=300, facecolor="white", format="png"); plt.close(fig)
            im = Image.open(io.BytesIO(buf.getvalue())).convert("L").point(lambda v: 255 if v > 140 else 0).convert("1")
            pages.append(im)
    pages[0].save(raster, save_all=True, append_images=pages[1:], resolution=300)
    print("wrote", out, raster)
