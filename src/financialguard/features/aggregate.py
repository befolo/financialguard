"""Agregats Gold (etape 5 du pipeline).

Ecrit :
  - data/gold/hourly_channel_metrics.parquet : volume, montants, taux de fraude et
    conformite des soldes par (event_day, event_hour, type).
  - data/gold/data_quality_summary.parquet   : taux d'echec par regle de qualite
    (contracts.rules.RULE_REGISTRY), reutilise directement les comptes calcules
    pendant le routage (data.route.RouteResult.rule_failure_counts) -- pas de
    recalcul, source unique de verite pour ces chiffres.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from financialguard.utils.config import resolve_path
from financialguard.utils.io import reset_dir


def _hourly_channel_metrics(silver_df: pl.DataFrame) -> pl.DataFrame:
    tracked = pl.col("dq_dest_tracked")
    return (
        silver_df.group_by(["event_day", "event_hour", "type"])
        .agg(
            pl.len().alias("transaction_count"),
            pl.col("amount").sum().alias("amount_total"),
            pl.col("amount").mean().alias("amount_mean"),
            pl.col("amount").median().alias("amount_median"),
            pl.col("amount").quantile(0.95, interpolation="linear").alias("amount_p95"),
            pl.col("amount").quantile(0.99, interpolation="linear").alias("amount_p99"),
            pl.col("isFraud").sum().alias("fraud_count"),
            pl.col("isFraud").mean().alias("fraud_rate"),
            pl.col("dq_balance_001_ok").mean().alias("origin_balance_compliance_rate"),
            pl.col("dq_balance_002_ok").filter(tracked).mean().alias("dest_balance_compliance_rate"),
            tracked.sum().alias("dest_tracked_count"),
        )
        .sort(["event_day", "event_hour", "type"])
    )


def _data_quality_summary(rule_failure_counts: dict[str, dict[str, Any]]) -> pl.DataFrame:
    rows = []
    for rule_id, stats in rule_failure_counts.items():
        rows.append(
            {
                "rule_id": rule_id,
                "severity": stats["severity"],
                "description": stats["description"],
                "rows_evaluated": stats["evaluated"],
                "rows_failed": stats["failed"],
                "failure_rate": stats["failure_rate"],
            }
        )
    return pl.DataFrame(rows).sort(["severity", "rule_id"])


def build_gold(config: dict, rule_failure_counts: dict[str, dict[str, Any]]) -> dict[str, Path]:
    silver_path = resolve_path(config["data"]["silver_path"]) / "transactions.parquet"
    gold_dir = resolve_path(config["data"]["gold_path"])
    reset_dir(gold_dir)

    silver_df = pl.read_parquet(silver_path)

    hourly_path = gold_dir / "hourly_channel_metrics.parquet"
    _hourly_channel_metrics(silver_df).write_parquet(hourly_path, compression="zstd")

    dq_summary_path = gold_dir / "data_quality_summary.parquet"
    _data_quality_summary(rule_failure_counts).write_parquet(dq_summary_path, compression="zstd")

    return {"hourly_channel_metrics": hourly_path, "data_quality_summary": dq_summary_path}
