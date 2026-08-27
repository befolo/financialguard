"""Test d'integration "fumee" : ingestion -> regles -> routage Silver/Quarantine
sur une petite fixture CSV (tests/data/smoke_transactions.csv, 20 lignes
couvrant tous les types connus + un type inconnu + un montant negatif + un
doublon exact), sans toucher aux vraies donnees du projet ni aux repertoires
data/bronze, data/silver du depot.

Verifie :
- qu'aucune exception n'est levee sur l'ensemble ingestion+regles+routage ;
- que le bilan de lignes est exact : input_rows == silver_rows +
  quarantine_rows + duplicate_rows_dropped (deja garanti par
  financialguard.data.route.run_etl_route, reverifie ici) ;
- que les lignes attendues en erreur (type inconnu, montant negatif) finissent
  bien en quarantaine, et que le doublon exact est compte a part.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import polars as pl
import pytest

from financialguard.data.route import run_etl_route

FIXTURE_CSV = Path(__file__).resolve().parents[1] / "data" / "smoke_transactions.csv"

BASE_QUALITY_CONFIG = {
    "absolute_balance_tolerance": 0.01,
    "relative_balance_tolerance": 1.0e-9,
    "reject_on_unknown_type": True,
    "duplicate_strategy": "keep_first",
    "known_types": ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
}


@pytest.fixture
def smoke_config(tmp_path: Path) -> dict:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_zip = raw_dir / "smoke_raw.csv.zip"
    with zipfile.ZipFile(raw_zip, "w") as zf:
        zf.write(FIXTURE_CSV, arcname="smoke_transactions.csv")

    return {
        "data": {
            "raw_path": str(raw_dir),
            "raw_file": "smoke_raw.csv.zip",
            "bronze_path": str(tmp_path / "bronze"),
            "silver_path": str(tmp_path / "silver"),
            "gold_path": str(tmp_path / "gold"),
            "demo_path": str(tmp_path / "demo"),
            "partition_column": "event_day",
        },
        "quality": BASE_QUALITY_CONFIG,
    }


def test_ingestion_rules_routage_no_exception_and_row_balance(smoke_config, tmp_path):
    result = run_etl_route(smoke_config, run_id="smoke-test-run")

    # Aucune exception n'a ete levee (run_etl_route leve AssertionError si le
    # bilan de lignes est incorrect) -- on revalide le bilan explicitement ici.
    assert result.balance_check_passed is True
    assert result.input_rows == result.silver_rows + result.quarantine_rows + result.duplicate_rows_dropped

    # 20 lignes dans la fixture.
    assert result.input_rows == 20

    # La fixture contient un type inconnu et un montant negatif -> au moins 2
    # lignes en quarantaine (DOMAIN_002 et DOMAIN_001).
    assert result.quarantine_rows >= 2

    # La fixture contient exactement une ligne dupliquee (meme empreinte qu'une
    # ligne admissible precedente).
    assert result.duplicate_rows_dropped == 1

    # Les fichiers de sortie existent bien.
    assert result.silver_path.exists()
    assert result.quarantine_path.exists()

    silver_df = pl.read_parquet(result.silver_path)
    quarantine_df = pl.read_parquet(result.quarantine_path)

    assert silver_df.height == result.silver_rows
    assert quarantine_df.height == result.quarantine_rows

    # Les motifs de rejet attendus apparaissent bien dans la quarantaine.
    all_rule_ids = "; ".join(quarantine_df["rule_id"].to_list())
    assert "DOMAIN_002" in all_rule_ids
    assert "DOMAIN_001" in all_rule_ids

    shutil.rmtree(tmp_path, ignore_errors=True)


def test_all_known_types_pass_domain_002(smoke_config):
    result = run_etl_route(smoke_config, run_id="smoke-test-run-types")
    silver_df = pl.read_parquet(result.silver_path)

    observed_types = set(silver_df["type"].to_list())
    expected_known_types = set(BASE_QUALITY_CONFIG["known_types"])
    # Tous les types presents en Silver doivent faire partie du referentiel connu.
    assert observed_types.issubset(expected_known_types)
    # La fixture couvre bien plusieurs types connus en Silver (pas seulement un).
    assert len(observed_types) >= 4
