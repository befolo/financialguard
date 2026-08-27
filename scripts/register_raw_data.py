"""Enregistre la provenance du fichier PaySim deja present localement.

Ne telecharge rien : calcule une empreinte SHA-256, compte les lignes et les
colonnes du CSV contenu dans l'archive zip, et ecrit data/raw/manifest.json.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud",
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_zip(path: Path) -> tuple[str, int, list[str]]:
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        if len(names) != 1:
            raise ValueError(f"Archive inattendue, {len(names)} membres trouves: {names}")
        member = names[0]
        with zf.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8") as text:
            reader = csv.reader(text)
            header = next(reader)
            row_count = sum(1 for _ in reader)
    return member, row_count, header


def main() -> None:
    config = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    raw_dir = ROOT / config["data"]["raw_path"]
    raw_file = raw_dir / config["data"]["raw_file"]

    if not raw_file.exists():
        raise SystemExit(f"Fichier introuvable : {raw_file}")

    print(f"Calcul du SHA-256 de {raw_file.name}...")
    digest = sha256_of(raw_file)

    print("Inspection du CSV compresse (comptage des lignes)...")
    member, row_count, header = inspect_zip(raw_file)

    if header != EXPECTED_COLUMNS:
        raise SystemExit(
            f"Schema inattendu.\nAttendu : {EXPECTED_COLUMNS}\nObtenu  : {header}"
        )

    manifest = {
        "dataset": "PaySim",
        "source_type": "public_synthetic_dataset",
        "source_url": "https://www.kaggle.com/datasets/ealaxi/paysim1",
        "archive_member": member,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": digest,
        "row_count": row_count,
        "columns": header,
        "license_review_status": "to_be_confirmed_before_redistribution",
        "note": (
            "Jeu synthetique genere par le simulateur PaySim, calibre a partir "
            "de journaux reels de mobile money. Ce n'est pas un export de "
            "transactions bancaires reelles."
        ),
    }

    out_path = raw_dir / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifeste ecrit : {out_path}")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
