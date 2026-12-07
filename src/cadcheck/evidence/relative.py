"""M2 candidates: RELATIVE appearance cues (D40). Candidates only - evaluated one by one, not adopted.

  <cue>__sib : cue value minus the median of the same cue over SAME-TYPE parts in the same image
               (type = part name without its trailing instance index; siblings exclude the part itself)
  <cue>__cad : cue value minus the same cue computed on the CAD rendering at the mask position
               (expected contrast between part and surround; raw CAD colours are never compared, D6)

The sibling median is only meaningful while most siblings are present; its breakdown is measured, not assumed.
"""
from __future__ import annotations

import re

import numpy as np

from .surface import CUE_DIRECTION, appearance_cues

_TRAILING_INDEX = re.compile(r"[\s_\-]*\d+\s*$")


def type_key(name: str) -> str:
    """Generic part type: the JSON name with its trailing instance number removed."""
    return _TRAILING_INDEX.sub("", name.strip()).lower()


def sibling_median(cue: str, pid: int, values: dict, types: dict, min_siblings: int):
    """Median of `cue` over same-type parts other than `pid`; (nan, n) if fewer than min_siblings finite values."""
    vs = [v[cue] for q, v in values.items() if q != pid and types[q] == types[pid] and np.isfinite(v[cue])]
    return (float(np.median(vs)) if len(vs) >= min_siblings else float("nan")), len(vs)


def cad_expected(ctx, cad_rgb: np.ndarray, cfg) -> dict:
    """Appearance cues of the part in the CAD rendering (aligned with the mask by construction: offset 0)."""
    return appearance_cues(ctx, ctx.crop(cad_rgb), (0.0, 0.0), cfg)


def relative_cues(cues: dict, sib_median: dict, cad: dict) -> dict:
    """Relative versions of every M2 cue. Direction of each relative cue equals that of its base cue."""
    out = {}
    for c in CUE_DIRECTION:
        out[f"{c}__sib"] = cues[c] - sib_median.get(c, float("nan"))
        out[f"{c}__cad"] = cues[c] - cad.get(c, float("nan"))
    return out
