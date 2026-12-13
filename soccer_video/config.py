"""Load settings: built-in defaults overlaid with the user's config.yaml."""

from __future__ import annotations

import copy
from importlib import resources
from pathlib import Path

import yaml


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def defaults() -> dict:
    text = resources.files("soccer_video").joinpath("default_config.yaml").read_text()
    return yaml.safe_load(text)


def load(path: str | Path | None = "config.yaml") -> dict:
    cfg = defaults()
    if path and Path(path).exists():
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    return cfg
