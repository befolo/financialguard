"""Vue executive -- page d'accueil de FinancialGuard."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
import yaml

_APP_DIR = Path(__file__).resolve().parent
_SRC = _APP_DIR.parent / "src"
for p in (_APP_DIR, _SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from components.data import (
    demo_bundle_available,
    get_config,
    load_json_model,
    load_json_report,
    query_demo,
)
from components.icons import icon_subheader, icon_title
from components.theme import (
    footer,
    independence_banner,
    inject_base_css,
    kpi_row,
    page_demo_note,
    style_fig,
)

from financialguard.utils.config import resolve_path

st.set_page_config(page_title="FinancialGuard — Vue exécutive", page_icon="🛡️", layout="wide")
inject_base_css()

config = get_config()
currency_label = config["currency"]["label"]

icon_title("shield-check", "FinancialGuard")
st.caption(config["project"]["tagline"])

independence_banner()

if not demo_bundle_available():
    st.error(
        "Le bundle de demonstration `data/demo/` est incomplet ou absent. "
        "Executez `uv run python scripts/build_demo_bundle.py` avant de lancer l'application."
    )
    st.stop()

page_demo_note(
    "cette page rassemble les indicateurs clés du pipeline complet — volume traité, fraude "
    "détectée, alertes déclenchées au seuil courant — en lisant directement les rapports "
    "produits par le pipeline (`reports/*.json`, `data/demo/*.parquet`). Aucun chiffre n'est "
    "écrit en dur dans le code : tout ce qui s'affiche ici vient d'un calcul réellement exécuté."
)

# ---------------------------------------------------------------------------
# KPI -- tout est lu depuis reports/*.json et data/demo/*.parquet
# ---------------------------------------------------------------------------
run_manifest = load_json_report("run_manifest.json")
latest_metrics = load_json_report("latest_metrics.json")
training_manifest = load_json_model("training_manifest.json")
threshold_config = yaml.safe_load((resolve_path("models") / "threshold_config.yaml").read_text(encoding="utf-8"))
selected_threshold = threshold_config["selected_threshold"]

totals = query_demo(
    "SELECT SUM(transaction_count) AS n_tx, SUM(amount_total) AS amount_tx, SUM(fraud_count) AS n_fraud "
    "FROM {hourly_metrics}"
).iloc[0]
n_tx = int(totals["n_tx"])
amount_tx = float(totals["amount_tx"])
n_fraud = int(totals["n_fraud"])
fraud_rate = n_fraud / n_tx if n_tx else 0.0

curve = query_demo("SELECT * FROM {alert_threshold_curve} ORDER BY threshold")
nearest_row = curve.iloc[(curve["threshold"] - selected_threshold).abs().argsort().iloc[0]]
alerts_at_threshold = int(nearest_row["alerts"])
alert_rate = float(nearest_row["alert_rate"])

winner = latest_metrics["winner_on_test_primary_metric"]
winner_label = "XGBoost" if winner == "xgboost" else "Regression logistique (baseline)"

kpi_row(
    [
        {"label": "Transactions analysees", "value": f"{n_tx:,}".replace(",", " ")},
        {"label": f"Montant analyse ({currency_label})", "value": f"{amount_tx:,.0f}".replace(",", " ")},
        {"label": "Fraudes detectees (Silver)", "value": f"{n_fraud:,}".replace(",", " ")},
        {"label": "Taux de fraude", "value": f"{fraud_rate * 100:.3f} %"},
        {
            "label": "Alertes au seuil courant",
            "value": f"{alerts_at_threshold:,}".replace(",", " "),
            "delta": f"{alert_rate * 100:.2f} % du test — seuil {selected_threshold:.3f} ({winner_label})",
            "positive": True,
        },
    ]
)

st.caption(
    "Les transactions, le montant et les fraudes sont le cumul de "
    "`data/demo/hourly_metrics.parquet` (agrégat Gold, sur la population Silver complète). "
    "Les alertes au seuil courant viennent de `data/demo/alert_threshold_curve.parquet`, lues "
    "au seuil le plus proche de celui fixé dans `models/threshold_config.yaml`, et calculées "
    f"sur le segment TEST verrouillé ({int(latest_metrics['split']['row_counts']['test']):,} "
    "lignes).".replace(",", " ")
)

st.divider()

col_left, col_right = st.columns([3, 2])

with col_left:
    icon_subheader("chart-line", "Volume et fraude dans le temps")
    daily = query_demo(
        "SELECT event_day, SUM(transaction_count) AS transaction_count, SUM(fraud_count) AS fraud_count "
        "FROM {hourly_metrics} GROUP BY event_day ORDER BY event_day"
    )
    day_min, day_max = int(daily["event_day"].min()), int(daily["event_day"].max())
    st.caption(
        f"Période simulée : jours {day_min} à {day_max} (`event_day` combiné à `event_hour`, "
        f"agrégat horaire), pour un volume total de {n_tx:,} transactions.".replace(",", " ")
    )
    fig = go.Figure()
    fig.add_bar(x=daily["event_day"], y=daily["transaction_count"], name="Transactions", yaxis="y1")
    fig.add_scatter(
        x=daily["event_day"],
        y=daily["fraud_count"],
        name="Fraudes",
        yaxis="y2",
        mode="lines+markers",
        line=dict(width=2),
    )
    fig.update_layout(
        xaxis=dict(title="Jour simule (event_day)"),
        yaxis=dict(title="Transactions / jour"),
        yaxis2=dict(title="Fraudes / jour", overlaying="y", side="right", showgrid=False),
    )
    st.plotly_chart(style_fig(fig, height=340), use_container_width=True)

with col_right:
    icon_subheader("arrows-split", "Du brut à l'admissible : Bronze, Silver, Quarantaine")
    st.caption("Ces proportions viennent du dernier run réel du pipeline (`reports/run_manifest.json`).")
    input_rows = run_manifest["input_rows"]
    silver_rows = run_manifest["silver_rows"]
    quarantine_rows = run_manifest["quarantine_rows"]
    dup_rows = run_manifest["duplicate_rows_dropped"]

    labels = ["Bronze (ingestion)", "Silver (admissible)", "Quarantaine (regle ERROR)"]
    sources = [0, 0]
    targets = [1, 2]
    values = [silver_rows, quarantine_rows]
    if dup_rows > 0:
        labels.append("Doublons retires")
        sources.append(0)
        targets.append(3)
        values.append(dup_rows)

    sankey = go.Figure(
        go.Sankey(
            node=dict(label=labels, pad=20, thickness=18),
            link=dict(source=sources, target=targets, value=values),
        )
    )
    st.plotly_chart(style_fig(sankey, height=340), use_container_width=True)
    st.caption(
        f"Sur {input_rows:,} lignes ingérées, {silver_rows:,} sont admissibles "
        f"({silver_rows / input_rows * 100:.2f} %) et {quarantine_rows:,} partent en "
        f"quarantaine ({quarantine_rows / input_rows * 100:.4f} %).".replace(",", " ")
    )

st.divider()

icon_subheader("bulb", "Pourquoi ce projet ?")
st.markdown(
    "La mobile money en Afrique subsaharienne représente aujourd'hui un volume considérable : "
    "environ **1,1 trillion $ de transactions par an** selon la GSMA (2025), avec plusieurs "
    "milliards de dollars détournés chaque année. C'est un terrain où la détection de fraude à "
    "grande échelle est un enjeu réel, pas un exercice académique.\n\n"
    "Ce démonstrateur montre une chaîne complète et auditable, de l'ingestion des données "
    "jusqu'à la décision : des règles de qualité explicites, des indicateurs temporels "
    "construits avec soin, une comparaison rigoureuse entre deux modèles, et un seuil d'alerte "
    "choisi selon le coût métier plutôt qu'arbitrairement — pas seulement un score de fraude "
    "isolé.\n\n"
    "Il repose entièrement sur **PaySim, un jeu de données public et synthétique** : il ne "
    "représente ni les systèmes, ni les données, ni les décisions d'aucune banque réelle "
    "(voir `docs/business-context.md`)."
)

icon_subheader("compass", "Explorer l'application")
nav1, nav2, nav3 = st.columns(3)
with nav1:
    if st.button("Aller à l'exploration des alertes", use_container_width=True, type="primary"):
        st.switch_page("pages/3_Exploration_Alertes.py")
with nav2:
    st.page_link("pages/5_Performance_Modele.py", label="Performance du modèle")
with nav3:
    st.page_link("pages/6_Architecture_Limites.py", label="Architecture et limites")

footer(
    dataset="PaySim (synthetique)",
    generated_at=latest_metrics.get("generated_at_utc"),
    model_version=f"{winner_label} — pipeline {training_manifest['pipeline_version']}, run {training_manifest['run_id'][:8]}",
)
