"""Chargement des donnees pour l'application Streamlit.

Regle absolue : l'application ne lit JAMAIS le fichier brut PaySim ni
`data/silver/transactions.parquet` (527 Mo, 6,36M lignes). Seules trois
sources sont autorisees :
  - `data/demo/*.parquet`  : bundle leger produit par `scripts/build_demo_bundle.py`.
  - `models/*`             : artefacts modele (poids, seuil, schema de features).
  - `reports/*.json`       : rapports de pipeline (metriques, manifestes).

Connexion DuckDB en `st.cache_resource` (une seule par session), requetes en
`st.cache_data` (invalidees si le SQL change) -- comme demande.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st
import xgboost as xgb

from financialguard.utils.config import load_config, resolve_path

DEMO_DIR = resolve_path("data/demo")
MODELS_DIR = resolve_path("models")
REPORTS_DIR = resolve_path("reports")
DOCS_DIR = resolve_path("docs")


@st.cache_resource(show_spinner=False)
def get_connection() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(database=":memory:")


@st.cache_resource(show_spinner="Chargement du modele XGBoost...")
def load_xgboost_model() -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(str(MODELS_DIR / "fraud_model.ubj"))
    return booster


@st.cache_data(show_spinner=False)
def load_feature_schema() -> dict:
    return json.loads((MODELS_DIR / "feature_schema.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_json_report(name: str) -> dict:
    """`name` ex: 'latest_metrics.json' -> lit reports/latest_metrics.json."""
    path = REPORTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_json_model(name: str) -> dict:
    """`name` ex: 'training_manifest.json' -> lit models/training_manifest.json."""
    path = MODELS_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_yaml_model_text(name: str) -> str:
    path = MODELS_DIR / name
    return path.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_doc_text(name: str) -> str:
    path = DOCS_DIR / name
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _escaped_path(path: Path) -> str:
    return str(path).replace("\\", "/")


@st.cache_data(show_spinner=False)
def query_demo(sql: str) -> pd.DataFrame:
    """Execute une requete SQL DuckDB. `sql` doit referencer les parquets du
    bundle via des marqueurs '{nom}.parquet' remplaces automatiquement par le
    chemin absolu du fichier dans data/demo/ -- evite de coder des chemins en
    dur dans chaque page."""
    con = get_connection()
    resolved_sql = sql
    for name in [
        "hourly_metrics",
        "data_quality_summary",
        "quarantine_sample",
        "top_risk_transactions",
        "alert_threshold_curve",
        "transaction_sample",
    ]:
        placeholder = f"{{{name}}}"
        if placeholder in resolved_sql:
            resolved_sql = resolved_sql.replace(
                placeholder, f"read_parquet('{_escaped_path(DEMO_DIR / (name + '.parquet'))}')"
            )
    return con.execute(resolved_sql).fetchdf()


@st.cache_data(show_spinner=False)
def get_generation_stats() -> dict:
    """Parametres (frequence par type, moyenne/ecart-type de log1p(amount)), appris sur
    `data/demo/transaction_sample.parquet`, separement pour fraude/non-fraude -- utilises par
    `app/components/simulate.py` pour generer des transactions synthetiques realistes (page
    Simulation de lot), jamais de constantes ecrites en dur."""
    stats_df = query_demo(
        "SELECT type, isFraud, count(*) AS n, avg(ln(amount + 1)) AS mu, stddev(ln(amount + 1)) AS sigma "
        "FROM {transaction_sample} GROUP BY type, isFraud"
    )
    return {
        (row["type"], int(row["isFraud"])): {
            "n": int(row["n"]),
            "mu": float(row["mu"]) if pd.notna(row["mu"]) else 0.0,
            "sigma": float(row["sigma"]) if pd.notna(row["sigma"]) else None,
        }
        for _, row in stats_df.iterrows()
    }


@st.cache_data(show_spinner=False)
def demo_bundle_available() -> bool:
    required = [
        "hourly_metrics.parquet",
        "data_quality_summary.parquet",
        "quarantine_sample.parquet",
        "top_risk_transactions.parquet",
        "alert_threshold_curve.parquet",
        "transaction_sample.parquet",
    ]
    return all((DEMO_DIR / name).exists() for name in required)


def get_config() -> dict:
    return load_config()
