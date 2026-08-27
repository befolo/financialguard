"""Chargement de la configuration du projet (configs/base.yaml)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def load_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or (ROOT / "configs" / "base.yaml")
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_path(relative: str) -> Path:
    return ROOT / relative
