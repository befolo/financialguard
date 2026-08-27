"""Ingestion Bronze : extraction du CSV source + ecriture Parquet partitionnee.

Etape 1 du pipeline ETL FinancialGuard. Le fichier brut (`data/raw/paysim_raw.csv.zip`,
plusieurs centaines de Mo une fois decompresse) n'est JAMAIS lu par l'application
Streamlit -- seule cette etape (executee hors-ligne, via `financialguard.pipeline`)
y touche, et seuls les artefacts legers qu'elle produit (Bronze/Silver/Gold) sont
consommes en aval.

Le CSV est extrait une seule fois de l'archive zip vers `data/raw/`, puis relu en
mode paresseux (`pl.scan_csv`) pour ecrire la couche Bronze en Parquet (compression
zstd), partitionnee par `event_day = (step-1)//24 + 1` (1 step = 1 heure simulee,
donc 24 steps = 1 jour).

Colonnes de provenance ajoutees :
- `row_seq`      : index de ligne global dans l'ordre du fichier source. Sert de
                   depart-age deterministe plus loin (DUP_001 keep_first, fenetres
                   glissantes des features).
- `event_day` / `event_hour` : decoupage temporel derive de `step`.
- `ingestion_run_id`, `source_file`, `ingested_at_utc` : tracabilite de l'execution.

Limite assumee : `ignore_errors=True` est utilise a la lecture CSV pour que toute
valeur non convertible dans une colonne typee devienne `null` plutot que de faire
echouer tout le pipeline -- ces nulls sont ensuite detectes et quarantaines par la
regle SCHEMA_002 (contracts/rules.py), donc aucune donnee invalide n'est perdue
silencieusement.
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from financialguard.utils.config import resolve_path
from financialguard.utils.io import new_run_id, utcnow_iso

EXPECTED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

# Typage cible (SCHEMA_002). isFraud/isFlaggedFraud sont des indicateurs 0/1 -> Int8.
CSV_SCHEMA: dict[str, pl.PolarsDataType] = {
    "step": pl.Int64,
    "type": pl.Utf8,
    "amount": pl.Float64,
    "nameOrig": pl.Utf8,
    "oldbalanceOrg": pl.Float64,
    "newbalanceOrig": pl.Float64,
    "nameDest": pl.Utf8,
    "oldbalanceDest": pl.Float64,
    "newbalanceDest": pl.Float64,
    "isFraud": pl.Int8,
    "isFlaggedFraud": pl.Int8,
}


@dataclass(frozen=True)
class IngestResult:
    bronze_path: Path
    csv_path: Path
    ingestion_run_id: str
    ingested_at_utc: str
    source_file: str
    input_rows: int


def _extract_csv(raw_dir: Path, raw_zip: Path) -> Path:
    """Extrait le membre CSV de l'archive zip vers data/raw/, une seule fois
    (re-execution ulterieure : reutilise le fichier deja extrait s'il correspond
    en taille a celui de l'archive)."""
    with zipfile.ZipFile(raw_zip) as zf:
        names = zf.namelist()
        if len(names) != 1:
            raise ValueError(f"Archive inattendue, {len(names)} membre(s) trouve(s) : {names}")
        member = names[0]
        info = zf.getinfo(member)
        target = raw_dir / member
        if target.exists() and target.stat().st_size == info.file_size:
            return target
        with zf.open(member) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        return target


def run_ingest(config: dict, run_id: str | None = None) -> IngestResult:
    data_cfg = config["data"]
    raw_dir = resolve_path(data_cfg["raw_path"])
    raw_zip = raw_dir / data_cfg["raw_file"]
    bronze_dir = resolve_path(data_cfg["bronze_path"])

    if not raw_zip.exists():
        raise FileNotFoundError(f"Fichier source introuvable : {raw_zip}")

    csv_path = _extract_csv(raw_dir, raw_zip)

    lf = pl.scan_csv(csv_path, schema_overrides=CSV_SCHEMA, ignore_errors=True)
    actual_columns = lf.collect_schema().names()
    if actual_columns != EXPECTED_COLUMNS:
        raise ValueError(
            "SCHEMA_001 : colonnes inattendues dans le CSV source.\n"
            f"Attendu : {EXPECTED_COLUMNS}\nObtenu  : {actual_columns}"
        )

    ingestion_run_id = run_id or new_run_id()
    ingested_at_utc = utcnow_iso()
    source_file = csv_path.name

    lf = lf.with_row_index("row_seq").with_columns(
        (((pl.col("step") - 1) // 24) + 1).alias("event_day"),
        ((pl.col("step") - 1) % 24).alias("event_hour"),
        pl.lit(ingestion_run_id).alias("ingestion_run_id"),
        pl.lit(source_file).alias("source_file"),
        pl.lit(ingested_at_utc).alias("ingested_at_utc"),
    )

    if bronze_dir.exists():
        shutil.rmtree(bronze_dir)
    bronze_dir.mkdir(parents=True, exist_ok=True)

    lf.sink_parquet(
        pl.PartitionBy(bronze_dir, key="event_day", include_key=True),
        compression="zstd",
        mkdir=True,
    )

    input_rows = int(
        pl.scan_parquet(bronze_dir, hive_partitioning=True).select(pl.len()).collect().item()
    )

    return IngestResult(
        bronze_path=bronze_dir,
        csv_path=csv_path,
        ingestion_run_id=ingestion_run_id,
        ingested_at_utc=ingested_at_utc,
        source_file=source_file,
        input_rows=input_rows,
    )
