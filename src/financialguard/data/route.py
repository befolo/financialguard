"""Orchestration ingestion -> regles -> routage Silver/Quarantine (etapes 1-3).

Ecrit :
  - data/silver/transactions.parquet       (lignes admissibles, colonnes dq_* WARNING)
  - data/silver/quarantine/quarantine.parquet (lignes rejetees par une regle ERROR)

Bilan de lignes garanti et verifie explicitement :
  input_rows == silver_rows + quarantine_rows + duplicate_rows_dropped

Le dernier terme existe parce que DUP_001 (WARNING) s'accompagne d'une politique de
deduplication (`quality.duplicate_strategy`, ici `keep_first`) : les copies
excedentaires d'une empreinte dupliquee ne sont ni en erreur (elles ne violent
aucune regle ERROR) ni conservees en Silver -- elles sont retirees du lot, et
comptees a part pour que le bilan reste exact.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from financialguard.contracts.rules import ERROR_RULES, RULE_REGISTRY, evaluate_rules
from financialguard.data.ingest import IngestResult, run_ingest
from financialguard.utils.config import resolve_path
from financialguard.utils.io import reset_dir, utcnow_iso

SILVER_COLUMNS = [
    "row_seq",
    "transaction_fingerprint",
    "step",
    "event_day",
    "event_hour",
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
    "origin_balance_gap",
    "dest_balance_gap",
    "dq_dest_tracked",
    "dq_identity_002_ok",
    "dq_balance_001_ok",
    "dq_balance_002_ok",
    "dq_duplicate_found",
    "ingestion_run_id",
    "source_file",
    "ingested_at_utc",
]

QUARANTINE_COLUMNS = ["transaction_fingerprint", "run_id", "rule_id", "severity", "reason", "detected_at_utc"]


@dataclass(frozen=True)
class RouteResult:
    ingest_result: IngestResult
    silver_path: Path
    quarantine_path: Path
    input_rows: int
    silver_rows: int
    quarantine_rows: int
    duplicate_rows_dropped: int
    balance_check_passed: bool
    rule_failure_counts: dict[str, dict[str, Any]]
    profile: dict[str, Any]
    fingerprint_seconds: float
    run_id: str


def _build_profile(df: pl.DataFrame, input_rows: int) -> dict[str, Any]:
    raw_columns = [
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
    null_counts = {c: int(df[c].null_count()) for c in raw_columns}

    amount = df["amount"].drop_nulls()
    amount_quantiles = {
        "min": float(amount.min()) if amount.len() else None,
        "p25": float(amount.quantile(0.25, interpolation="linear")) if amount.len() else None,
        "median": float(amount.median()) if amount.len() else None,
        "mean": float(amount.mean()) if amount.len() else None,
        "p75": float(amount.quantile(0.75, interpolation="linear")) if amount.len() else None,
        "p95": float(amount.quantile(0.95, interpolation="linear")) if amount.len() else None,
        "p99": float(amount.quantile(0.99, interpolation="linear")) if amount.len() else None,
        "max": float(amount.max()) if amount.len() else None,
    }

    # Important : appeler .value_counts() UNE SEULE fois par colonne et reutiliser
    # le meme DataFrame pour les deux colonnes extraites -- deux appels separes ne
    # sont pas garantis de retourner les lignes dans le meme ordre, ce qui
    # desalignerait cle/valeur si on zippait les resultats de deux appels distincts.
    def _distribution(col: str) -> dict[str, int]:
        vc = df[col].value_counts()
        return {str(k): int(v) for k, v in zip(vc[col].to_list(), vc["count"].to_list())}

    type_distribution = _distribution("type")
    fraud_distribution = _distribution("isFraud")
    flagged_distribution = _distribution("isFlaggedFraud")

    duplicate_fingerprint_rows_in_full_batch = int(
        df.filter(pl.col("transaction_fingerprint").count().over("transaction_fingerprint") > 1).height
    )

    return {
        "generated_at_utc": utcnow_iso(),
        "input_rows": input_rows,
        "null_counts": null_counts,
        "amount_quantiles": amount_quantiles,
        "distinct_name_orig": int(df["nameOrig"].n_unique()),
        "distinct_name_dest": int(df["nameDest"].n_unique()),
        "type_distribution": type_distribution,
        "target_distribution_isFraud": fraud_distribution,
        "target_distribution_isFlaggedFraud": flagged_distribution,
        "duplicate_fingerprint_rows_in_full_batch": duplicate_fingerprint_rows_in_full_batch,
        "note": (
            "Profil calcule sur le lot Bronze complet (avant filtrage qualite). "
            "duplicate_fingerprint_rows_in_full_batch inclut aussi les eventuelles "
            "lignes en erreur ERROR, contrairement au comptage DUP_001 du routage "
            "qui ne porte que sur les lignes admissibles."
        ),
    }


def route_rows(df: pl.DataFrame, config: dict, run_id: str) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    error_ok_cols = [col for _, col in ERROR_RULES]
    is_error = pl.any_horizontal([~pl.col(c) for c in error_ok_cols])
    df = df.with_columns(is_error.alias("_is_error"))

    detected_at_utc = utcnow_iso()
    rule_desc = {r["rule_id"]: r["description"] for r in RULE_REGISTRY}

    rule_hit_exprs = [
        pl.when(~pl.col(col)).then(pl.lit(rule_id)) for rule_id, col in ERROR_RULES
    ]
    reason_exprs = [
        pl.when(~pl.col(col)).then(pl.lit(f"{rule_id}: {rule_desc[rule_id]}")) for rule_id, col in ERROR_RULES
    ]
    df = df.with_columns(
        pl.concat_list(rule_hit_exprs).list.drop_nulls().list.join("; ").alias("_rule_ids"),
        pl.concat_list(reason_exprs).list.drop_nulls().list.join("; ").alias("_reasons"),
    )

    error_df = df.filter(pl.col("_is_error"))
    ok_df = df.filter(~pl.col("_is_error"))

    quarantine_df = error_df.select(
        pl.col("transaction_fingerprint"),
        pl.lit(run_id).alias("run_id"),
        pl.col("_rule_ids").alias("rule_id"),
        pl.lit("ERROR").alias("severity"),
        pl.col("_reasons").alias("reason"),
        pl.lit(detected_at_utc).alias("detected_at_utc"),
    )

    duplicate_strategy = config["quality"]["duplicate_strategy"]
    if duplicate_strategy != "keep_first":
        raise NotImplementedError(f"Strategie de doublon non geree : {duplicate_strategy}")

    dup_count = pl.col("transaction_fingerprint").count().over("transaction_fingerprint")
    is_first_in_group = pl.col("row_seq") == pl.col("row_seq").min().over("transaction_fingerprint")
    ok_df = ok_df.with_columns((dup_count > 1).alias("dq_duplicate_found"))

    silver_df = ok_df.filter(is_first_in_group).select(SILVER_COLUMNS)
    duplicates_dropped_df = ok_df.filter(~is_first_in_group)

    # --- Comptage des taux d'echec par regle (sur le lot complet annote) ---
    rule_failure_counts: dict[str, dict[str, Any]] = {}
    for rule_id, col in ERROR_RULES:
        failed = int((~df[col]).sum())
        evaluated = df.height
        rule_failure_counts[rule_id] = {
            "severity": "ERROR",
            "description": rule_desc[rule_id],
            "failed": failed,
            "evaluated": evaluated,
            "failure_rate": failed / evaluated if evaluated else 0.0,
        }
    rule_failure_counts["SCHEMA_001"] = {
        "severity": "ERROR",
        "description": rule_desc["SCHEMA_001"],
        "failed": 0,
        "evaluated": df.height,
        "failure_rate": 0.0,
        "note": "Verifie une fois au niveau du fichier (ingest.py), structurel.",
    }
    failed = int((~df["dq_identity_002_ok"]).sum())
    rule_failure_counts["IDENTITY_002"] = {
        "severity": "WARNING",
        "description": rule_desc["IDENTITY_002"],
        "failed": failed,
        "evaluated": df.height,
        "failure_rate": failed / df.height if df.height else 0.0,
    }
    failed = int((~df["dq_balance_001_ok"]).sum())
    rule_failure_counts["BALANCE_001"] = {
        "severity": "WARNING",
        "description": rule_desc["BALANCE_001"],
        "failed": failed,
        "evaluated": df.height,
        "failure_rate": failed / df.height if df.height else 0.0,
    }
    tracked_df = df.filter(pl.col("dq_dest_tracked"))
    failed = int((~tracked_df["dq_balance_002_ok"]).sum())
    rule_failure_counts["BALANCE_002"] = {
        "severity": "WARNING",
        "description": rule_desc["BALANCE_002"],
        "failed": failed,
        "evaluated": tracked_df.height,
        "failure_rate": failed / tracked_df.height if tracked_df.height else 0.0,
        "note": "Denominateur restreint aux comptes destination suivis (dq_dest_tracked).",
    }
    failed = int(ok_df["dq_duplicate_found"].sum())
    rule_failure_counts["DUP_001"] = {
        "severity": "WARNING",
        "description": rule_desc["DUP_001"],
        "failed": failed,
        "evaluated": ok_df.height,
        "failure_rate": failed / ok_df.height if ok_df.height else 0.0,
        "note": "Denominateur restreint aux lignes admissibles (post-filtrage ERROR).",
    }

    stats = {
        "quarantine_df": quarantine_df,
        "silver_df": silver_df,
        "duplicate_rows_dropped": duplicates_dropped_df.height,
        "rule_failure_counts": rule_failure_counts,
    }
    return silver_df, quarantine_df, stats


def run_etl_route(config: dict, run_id: str | None = None) -> RouteResult:
    ingest_result = run_ingest(config, run_id=run_id)
    run_id = ingest_result.ingestion_run_id

    bronze_dir = ingest_result.bronze_path
    bronze_df = pl.scan_parquet(bronze_dir, hive_partitioning=True).collect()

    t0 = time.perf_counter()
    annotated = evaluate_rules(bronze_df, config)
    fingerprint_seconds = time.perf_counter() - t0

    profile = _build_profile(annotated, ingest_result.input_rows)

    silver_df, quarantine_df, stats = route_rows(annotated, config, run_id)

    silver_dir = resolve_path(config["data"]["silver_path"])
    quarantine_dir = silver_dir / "quarantine"
    reset_dir(silver_dir)
    reset_dir(quarantine_dir)

    silver_path = silver_dir / "transactions.parquet"
    quarantine_path = quarantine_dir / "quarantine.parquet"

    silver_df.write_parquet(silver_path, compression="zstd")
    quarantine_df.select(QUARANTINE_COLUMNS).write_parquet(quarantine_path, compression="zstd")

    input_rows = ingest_result.input_rows
    silver_rows = silver_df.height
    quarantine_rows = quarantine_df.height
    duplicate_rows_dropped = stats["duplicate_rows_dropped"]

    balance_check_passed = input_rows == (silver_rows + quarantine_rows + duplicate_rows_dropped)
    print(
        "Bilan de lignes : "
        f"input={input_rows} == silver={silver_rows} + quarantine={quarantine_rows} "
        f"+ duplicates_dropped={duplicate_rows_dropped} "
        f"(somme={silver_rows + quarantine_rows + duplicate_rows_dropped}) "
        f"-> {'OK' if balance_check_passed else 'ECHEC'}"
    )
    if not balance_check_passed:
        raise AssertionError(
            "Bilan de lignes incorrect : "
            f"{input_rows} != {silver_rows} + {quarantine_rows} + {duplicate_rows_dropped}"
        )

    return RouteResult(
        ingest_result=ingest_result,
        silver_path=silver_path,
        quarantine_path=quarantine_path,
        input_rows=input_rows,
        silver_rows=silver_rows,
        quarantine_rows=quarantine_rows,
        duplicate_rows_dropped=duplicate_rows_dropped,
        balance_check_passed=balance_check_passed,
        rule_failure_counts=stats["rule_failure_counts"],
        profile=profile,
        fingerprint_seconds=fingerprint_seconds,
        run_id=run_id,
    )
