"""Construit le bundle de demonstration `data/demo/` (etape A de l'application).

L'application Streamlit ne doit JAMAIS lire le fichier brut PaySim, ni
`data/silver/transactions.parquet` (527 Mo, 6,36M lignes) en entier -- ce
script s'execute UNE FOIS, hors de l'application (pipeline / build), et
produit des artefacts legers relus ensuite par `app/` :

  - hourly_metrics.parquet         : copie de data/gold/hourly_channel_metrics.parquet
  - data_quality_summary.parquet   : copie de data/gold/data_quality_summary.parquet
  - quarantine_sample.parquet      : copie de data/silver/quarantine/quarantine.parquet
                                      (16 lignes -- c'est deja l'integralite de la quarantaine,
                                      pas un echantillon partiel)
  - top_risk_transactions.parquet  : top 200 scores XGBoost les plus eleves du segment TEST
                                      (verrouille), avec facteurs d'explication reels
                                      (contributions XGBoost, pas une regle codee en dur)
  - alert_threshold_curve.parquet  : alertes / recall / precision / cout pour une grille de
                                      seuils 0.01 a 0.99, calcules sur les scores reels du TEST
  - transaction_sample.parquet     : <=50 000 lignes = TOUTES les fraudes disponibles (tous
                                      segments confondus) + echantillon stratifie non-fraude
                                      (par type x event_hour, reproductible seed=42) ; comptes
                                      nameOrig/nameDest anonymises (SHA-256 tronque) ; score et
                                      facteurs XGBoost precalcules pour un recalcul de seuil
                                      instantane cote application (pas de reinference lourde)

Anonymisation (assumption documentee) : SHA-256 tronque a 16 caracteres hexadecimaux, SANS
sel. `docs/security.md` prescrit un hachage sale par variable d'environnement pour un contexte
applicatif reel ; ce bundle est un artefact de demonstration public, regenerable a l'identique
a chaque execution de ce script (reproductibilite recherchee plutot que non-correlation inter-
executions) -- aucune donnee personnelle reelle n'est en jeu (identifiants PaySim synthetiques).

Execution :
    uv run python scripts/build_demo_bundle.py
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from financialguard.modeling.features import build_feature_frame
from financialguard.modeling.split import compute_split_boundaries
from financialguard.utils.config import load_config, resolve_path
from financialguard.utils.io import reset_dir, utcnow_iso, write_json

RANDOM_SEED = 42
TOP_RISK_N = 200
ANON_HASH_LEN = 16
N_FACTORS = 3
# Grille de seuils demandee : 0.01 a 0.99 inclus, pas de 0.01.
THRESHOLD_GRID = [round(0.01 * i, 2) for i in range(1, 100)]


def _hash_account(value: str) -> str:
    """SHA-256 tronque -- voir docstring du module pour l'assumption sur le sel."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:ANON_HASH_LEN]


def _top_factors_text(contribs_row: np.ndarray, feature_columns: list[str]) -> str:
    """`contribs_row` : sortie XGBoost `pred_contribs` pour une ligne (len = n_features + 1,
    derniere valeur = biais, exclue ici). Retourne les `N_FACTORS` features dont la
    contribution pousse LE PLUS vers la fraude (contribution positive la plus grande),
    formatees "feature (+valeur)" -- ce sont les contributions reelles du modele entraine,
    pas une regle d'explication codee en dur."""
    feat_contribs = contribs_row[:-1]
    order = np.argsort(-feat_contribs)[:N_FACTORS]
    return "; ".join(f"{feature_columns[i]} ({feat_contribs[i]:+.3f})" for i in order)


def _copy_light_artifacts(config: dict, demo_dir: Path) -> dict[str, int]:
    compression = config["demo_bundle"]["parquet_compression"]
    gold_dir = resolve_path(config["data"]["gold_path"])
    quarantine_path = resolve_path(config["data"]["silver_path"]) / "quarantine" / "quarantine.parquet"

    sizes = {}
    for name, src in [
        ("hourly_metrics.parquet", gold_dir / "hourly_channel_metrics.parquet"),
        ("data_quality_summary.parquet", gold_dir / "data_quality_summary.parquet"),
        ("quarantine_sample.parquet", quarantine_path),
    ]:
        dst = demo_dir / name
        pl.read_parquet(src).write_parquet(dst, compression=compression)
        sizes[name] = dst.stat().st_size
    return sizes


def _score_full_dataset(config: dict, models_dir: Path) -> tuple[pl.DataFrame, np.ndarray, list[str]]:
    """Charge Silver complet (une seule fois, cote build -- jamais cote app), construit la
    matrice de features EXACTEMENT comme a l'entrainement (meme seuil is_high_amount, meme
    ordre de colonnes -- `models/feature_schema.json`), et score avec le modele XGBoost retenu
    (`models/threshold_config.yaml` -> model: xgboost)."""
    import json

    feature_schema = json.loads((models_dir / "feature_schema.json").read_text(encoding="utf-8"))
    feature_columns = feature_schema["feature_columns"]
    high_amount_threshold = feature_schema["is_high_amount"]["threshold_value"]

    silver_path = resolve_path(config["data"]["silver_path"]) / "transactions.parquet"
    df = pl.read_parquet(silver_path)

    feat_df, cols = build_feature_frame(df, config, high_amount_threshold)
    assert cols == feature_columns, "Ordre des features incoherent avec models/feature_schema.json"
    X = feat_df.to_numpy().astype(np.float32)

    booster = xgb.Booster()
    booster.load_model(str(models_dir / "fraud_model.ubj"))
    scores = booster.predict(xgb.DMatrix(X, feature_names=feature_columns))

    split_manifest = compute_split_boundaries(config)
    bounds = split_manifest["boundaries"]
    split_expr = (
        pl.when(pl.col("step").is_between(bounds["train"]["step_start"], bounds["train"]["step_end"]))
        .then(pl.lit("train"))
        .when(pl.col("step").is_between(bounds["validation"]["step_start"], bounds["validation"]["step_end"]))
        .then(pl.lit("validation"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )

    df = df.with_columns(
        split_expr,
        pl.Series("fraud_score", scores),
        pl.Series("is_high_amount", feat_df["is_high_amount"].to_numpy()),
    ).with_row_index("_pos")  # ajoute APRES build_feature_frame -- ne doit jamais polluer X

    return df, X, feature_columns


def _build_alert_threshold_curve(test_df: pl.DataFrame, costs: dict) -> pl.DataFrame:
    y = test_df["isFraud"].to_numpy().astype(np.int64)
    scores = test_df["fraud_score"].to_numpy()
    n_test = len(y)
    total_fraud = int(y.sum())

    rows = []
    for t in THRESHOLD_GRID:
        flagged = scores >= t
        tp = int((flagged & (y == 1)).sum())
        fp = int((flagged & (y == 0)).sum())
        fn = total_fraud - tp
        tn = n_test - tp - fp - fn
        alerts = tp + fp
        recall = tp / total_fraud if total_fraud else 0.0
        precision = tp / alerts if alerts else 0.0
        cost_total = costs["missed_fraud"] * fn + costs["investigation"] * fp
        rows.append(
            {
                "threshold": t,
                "alerts": alerts,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "recall": recall,
                "precision": precision,
                "cost_total": cost_total,
                "alert_rate": alerts / n_test if n_test else 0.0,
            }
        )
    return pl.DataFrame(rows)


def _build_top_risk(
    df: pl.DataFrame, X: np.ndarray, feature_columns: list[str], booster: xgb.Booster
) -> pl.DataFrame:
    test_df = df.filter(pl.col("split") == "test").sort("fraud_score", descending=True).head(TOP_RISK_N)
    positions = test_df["_pos"].to_numpy()
    contribs = booster.predict(xgb.DMatrix(X[positions], feature_names=feature_columns), pred_contribs=True)
    factors = [_top_factors_text(contribs[i], feature_columns) for i in range(len(positions))]

    return test_df.with_columns(
        pl.Series("top_factors", factors),
        pl.col("nameOrig").map_elements(_hash_account, return_dtype=pl.Utf8).alias("nameOrig_hash"),
        pl.col("nameDest").map_elements(_hash_account, return_dtype=pl.Utf8).alias("nameDest_hash"),
        pl.int_range(1, len(positions) + 1).alias("rank"),
    ).select(
        [
            "rank",
            "step",
            "event_day",
            "event_hour",
            "type",
            "amount",
            "fraud_score",
            "isFraud",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "origin_drained",
            "is_high_amount",
            "nameOrig_hash",
            "nameDest_hash",
            "top_factors",
        ]
    )


def _stratified_nonfraud_sample(nonfraud_df: pl.DataFrame, budget: int) -> pl.DataFrame:
    if budget <= 0 or nonfraud_df.height == 0:
        return nonfraud_df.head(0)

    total_nonfraud = nonfraud_df.height
    strata = nonfraud_df.group_by(["type", "event_hour"]).agg(pl.len().alias("n"))
    strata = strata.with_columns(
        (pl.col("n") / total_nonfraud * budget).round(0).cast(pl.Int64).alias("take")
    )

    parts = []
    for row in strata.iter_rows(named=True):
        take = min(int(row["n"]), max(0, int(row["take"])))
        if take <= 0:
            continue
        sub = nonfraud_df.filter((pl.col("type") == row["type"]) & (pl.col("event_hour") == row["event_hour"]))
        parts.append(sub.sample(n=take, seed=RANDOM_SEED, shuffle=True))
    if not parts:
        return nonfraud_df.head(0)
    return pl.concat(parts, how="vertical")


def _build_transaction_sample(
    df: pl.DataFrame, X: np.ndarray, feature_columns: list[str], booster: xgb.Booster, max_rows: int
) -> pl.DataFrame:
    fraud_df = df.filter(pl.col("isFraud") == 1)
    nonfraud_df = df.filter(pl.col("isFraud") == 0)
    budget_nonfraud = max_rows - fraud_df.height
    nonfraud_sample = _stratified_nonfraud_sample(nonfraud_df, budget_nonfraud)

    sample_df = pl.concat([fraud_df, nonfraud_sample], how="vertical")

    positions = sample_df["_pos"].to_numpy()
    contribs = booster.predict(xgb.DMatrix(X[positions], feature_names=feature_columns), pred_contribs=True)
    factors = [_top_factors_text(contribs[i], feature_columns) for i in range(len(positions))]

    return sample_df.with_columns(
        pl.Series("top_factors", factors),
        pl.col("nameOrig").map_elements(_hash_account, return_dtype=pl.Utf8).alias("nameOrig_hash"),
        pl.col("nameDest").map_elements(_hash_account, return_dtype=pl.Utf8).alias("nameDest_hash"),
    ).select(
        [
            "row_seq",
            "step",
            "event_day",
            "event_hour",
            "type",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "isFraud",
            "split",
            "fraud_score",
            "origin_drained",
            "is_high_amount",
            "new_destination",
            "orig_tx_count_window",
            "nameOrig_hash",
            "nameDest_hash",
            "top_factors",
        ]
    )


def main() -> None:
    t_start = time.perf_counter()
    config = load_config()
    demo_dir = resolve_path(config["data"]["demo_path"])
    models_dir = resolve_path("models")
    reset_dir(demo_dir)

    print("== 1. Copies legeres (Gold + quarantaine complete) ==")
    light_sizes = _copy_light_artifacts(config, demo_dir)
    for name, size in light_sizes.items():
        print(f"  {name} ({size / 1024:.1f} Ko)")

    print("\n== 2. Chargement Silver complet + scoring XGBoost (execution unique, hors app) ==")
    df, X, feature_columns = _score_full_dataset(config, models_dir)
    print(f"  {df.height} lignes scorees en {time.perf_counter() - t_start:.1f}s")

    booster = xgb.Booster()
    booster.load_model(str(models_dir / "fraud_model.ubj"))

    print("\n== 3. top_risk_transactions.parquet (top 200 scores du TEST, avec facteurs) ==")
    top_risk_df = _build_top_risk(df, X, feature_columns, booster)
    compression = config["demo_bundle"]["parquet_compression"]
    top_risk_path = demo_dir / "top_risk_transactions.parquet"
    top_risk_df.write_parquet(top_risk_path, compression=compression)
    print(f"  {top_risk_df.height} lignes -> {top_risk_path.name} ({top_risk_path.stat().st_size / 1024:.1f} Ko)")

    print("\n== 4. alert_threshold_curve.parquet (grille 0.01-0.99, sur TEST) ==")
    test_df = df.filter(pl.col("split") == "test")
    curve_df = _build_alert_threshold_curve(test_df, config["model"]["costs"])
    curve_path = demo_dir / "alert_threshold_curve.parquet"
    curve_df.write_parquet(curve_path, compression=compression)
    print(f"  {curve_df.height} seuils -> {curve_path.name} ({curve_path.stat().st_size / 1024:.1f} Ko)")

    print("\n== 5. transaction_sample.parquet (toutes les fraudes + echantillon stratifie) ==")
    max_rows = config["demo_bundle"]["maximum_sample_rows"]
    sample_df = _build_transaction_sample(df, X, feature_columns, booster, max_rows)
    sample_path = demo_dir / "transaction_sample.parquet"
    sample_df.write_parquet(sample_path, compression=compression)
    n_fraud_sample = int(sample_df["isFraud"].sum())
    print(
        f"  {sample_df.height} lignes ({n_fraud_sample} fraudes, {sample_df.height - n_fraud_sample} non-fraudes) "
        f"-> {sample_path.name} ({sample_path.stat().st_size / 1024:.1f} Ko)"
    )

    total_size_bytes = sum(f.stat().st_size for f in demo_dir.glob("*.parquet"))
    max_mb = config["demo_bundle"]["maximum_total_size_mb"]
    total_mb = total_size_bytes / (1024 * 1024)
    print(f"\n== Bilan : data/demo/ = {total_mb:.2f} Mo (limite {max_mb} Mo) ==")
    if total_mb > max_mb:
        raise AssertionError(f"data/demo/ depasse la limite configuree : {total_mb:.2f} Mo > {max_mb} Mo")

    manifest = {
        "generated_at_utc": utcnow_iso(),
        "random_seed": RANDOM_SEED,
        "model_used": "xgboost",
        "model_artifact": "models/fraud_model.ubj",
        "total_rows_scored": df.height,
        "top_risk_rows": top_risk_df.height,
        "threshold_curve_points": curve_df.height,
        "transaction_sample_rows": sample_df.height,
        "transaction_sample_fraud_rows": n_fraud_sample,
        "anonymization": {
            "method": "sha256_truncated",
            "hash_length_hex_chars": ANON_HASH_LEN,
            "salted": False,
            "note": (
                "Bundle de demonstration public, regenere a l'identique a chaque execution -- "
                "voir docstring du script pour la justification (pas de sel, contrairement au "
                "hachage applicatif reel decrit dans docs/security.md)."
            ),
        },
        "total_size_mb": total_mb,
        "duration_seconds": time.perf_counter() - t_start,
    }
    write_json(resolve_path("reports") / "demo_bundle_manifest.json", manifest)

    print(f"\n[build_demo_bundle] termine en {time.perf_counter() - t_start:.1f}s -> data/demo/, reports/demo_bundle_manifest.json")


if __name__ == "__main__":
    main()
