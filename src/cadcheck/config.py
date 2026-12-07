"""Configuration loading (TOML, standard library only)."""
from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "default.toml"


def _ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()})
    return obj


def load_config(path: str | Path | None = None) -> SimpleNamespace:
    """Load thresholds from TOML into an attribute-style namespace."""
    p = Path(path) if path else DEFAULT_PATH
    with open(p, "rb") as f:
        data = tomllib.load(f)
    thr = p.with_name("thresholds.toml")       # written by cadeval.calibrate from synthetic + BG_00 only (D45)
    if thr.exists():
        with open(thr, "rb") as f:
            for k, v in tomllib.load(f).items():
                data.setdefault(k, {}).update(v) if isinstance(v, dict) else data.__setitem__(k, v)
    return _ns(data)
