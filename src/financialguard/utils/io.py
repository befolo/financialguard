"""Petits utilitaires partages par les etapes du pipeline (horodatage, JSON, dossiers)."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


def new_run_id() -> str:
    return str(uuid.uuid4())


def utcnow_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def reset_dir(path: Path) -> None:
    """Supprime puis recree un dossier : garantit l'idempotence d'une re-execution
    du pipeline (pas d'accumulation de fichiers de partitions d'une execution
    precedente)."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, default_flow_style=False),
        encoding="utf-8",
    )
