"""Exploration des alertes -- curseur de seuil avec recalcul en direct."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
import yaml

_APP_DIR = Path(__file__).resolve().parents[1]
_SRC = _APP_DIR.parent / "src"
for p in (_APP_DIR, _SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from components.data import (
    demo_bundle_available,
    load_xgboost_model,
    load_yaml_model_text,
    query_demo,
)
from components.icons import icon_subheader, icon_title
from components.theme import (
    footer,
    inject_base_css,
    page_demo_note,
    style_fig,
)

st.set_page_config(page_title="FinancialGuard — Exploration des alertes", page_icon="🚨", layout="wide")
inject_base_css()
icon_title("search", "Exploration des alertes")

if not demo_bundle_available():
    st.error("`data/demo/` incomplet — executez `uv run python scripts/build_demo_bundle.py`.")
    st.stop()

page_demo_note(
    "le score de chaque transaction de l'échantillon a été calculé une fois pour toutes par le "
    "modèle XGBoost retenu (chargé en cache ci-dessous, jamais réentraîné). Déplacer le curseur "
    "de seuil recalcule en direct, sur ces scores réels, le nombre d'alertes, le rappel, la "
    "précision estimée et la charge d'investigation : rien n'est figé à l'avance."
)

booster = load_xgboost_model()  # charge le modele en cache (st.cache_resource) -- coherence avec les scores precalcules
threshold_yaml = load_yaml_model_text("threshold_config.yaml")
threshold_config = yaml.safe_load(threshold_yaml)
default_threshold = float(threshold_config["selected_threshold"])

sample = query_demo(
    "SELECT step, event_day, event_hour, type, amount, isFraud, split, fraud_score, "
    "origin_drained, is_high_amount, top_factors, nameOrig_hash, nameDest_hash, "
    "oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest "
    "FROM {transaction_sample}"
)
curve = query_demo("SELECT * FROM {alert_threshold_curve} ORDER BY threshold")

icon_subheader("gauge", "Seuil de décision")
st.markdown(
    "Ce curseur fixe le score à partir duquel une transaction déclenche une alerte : plus il "
    "est bas, plus le modèle signale de transactions (plus de fraudes attrapées, mais aussi "
    "plus de fausses alertes à traiter) ; plus il est haut, moins il y a d'alertes, au risque "
    "de laisser passer des fraudes. Tous les chiffres ci-dessous se recalculent en direct "
    "quand vous le déplacez."
)
threshold = st.slider(
    "Score minimal pour declencher une alerte",
    min_value=0.0,
    max_value=1.0,
    value=round(default_threshold, 2),
    step=0.01,
    help=f"Seuil retenu par le pipeline (coût métier, sur validation) : {default_threshold:.4f} — `models/threshold_config.yaml`.",
)

st.divider()

icon_subheader("filter", "Filtres")
st.caption(
    "Ces réglages restreignent l'échantillon avant le calcul des indicateurs ci-dessous : ils "
    "ne changent rien au modèle, seulement à la population de transactions observée."
)
f1, f2, f3, f4 = st.columns(4)
with f1:
    types_sel = st.multiselect("Type", sorted(sample["type"].unique().tolist()), default=sorted(sample["type"].unique().tolist()))
with f2:
    hour_range = st.slider("Heure (event_hour)", 0, 23, (0, 23))
with f3:
    amt_hard_max = float(sample["amount"].max())
    amt_range = st.slider(
        "Montant (unites monetaires simulees)",
        0.0,
        amt_hard_max,
        (0.0, amt_hard_max),
        help="Par défaut, aucune transaction n'est exclue par montant : les fraudes tendent à avoir des "
        "montants élevés (feature `is_high_amount`), un filtre restrictif par défaut les masquerait.",
    )
with f4:
    split_sel = st.multiselect(
        "Segment", ["train", "validation", "test"], default=["test"],
        help="Le TEST est le segment verrouillé, jamais utilisé pour choisir le seuil : il est sélectionné par défaut pour rester cohérent avec l'évaluation officielle.",
    )

filtered = sample[
    sample["type"].isin(types_sel)
    & sample["event_hour"].between(hour_range[0], hour_range[1])
    & sample["amount"].between(amt_range[0], amt_range[1])
    & sample["split"].isin(split_sel if split_sel else sample["split"].unique().tolist())
]

n_total = len(filtered)
n_fraud_total = int(filtered["isFraud"].sum())
flagged = filtered[filtered["fraud_score"] >= threshold]
n_alerts = len(flagged)
tp = int(flagged["isFraud"].sum())
fp = n_alerts - tp
fn = n_fraud_total - tp
recall = tp / n_fraud_total if n_fraud_total else 0.0
precision = tp / n_alerts if n_alerts else 0.0
workload_pct = n_alerts / n_total * 100 if n_total else 0.0

st.caption(
    f"Échantillon filtré : {n_total:,} transactions ({n_fraud_total:,} fraudes réelles connues). "
    "Le rappel et la précision sont estimés sur cet échantillon labellisé, ce n'est pas une "
    "projection sur la population complète.".replace(",", " ")
)

kc1, kc2, kc3, kc4 = st.columns(4)
kc1.metric("Alertes", f"{n_alerts:,}".replace(",", " "))
kc2.metric("Rappel (recall) estime", f"{recall * 100:.1f} %", help=f"{tp}/{n_fraud_total} fraudes connues detectees")
kc3.metric("Precision estimee", f"{precision * 100:.1f} %", help=f"{tp}/{n_alerts} alertes correctes" if n_alerts else "aucune alerte")
kc4.metric("Charge d'investigation", f"{workload_pct:.2f} % du filtre")

gauge = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=workload_pct,
        title={"text": "Charge d'investigation (% de l'echantillon filtre signale)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#1F4E79"},
            "steps": [
                {"range": [0, 5], "color": "#EAF2F8"},
                {"range": [5, 20], "color": "#D6EAF8"},
                {"range": [20, 100], "color": "#F5B7B1"},
            ],
        },
    )
)
st.plotly_chart(style_fig(gauge, height=260), use_container_width=True)

st.divider()

icon_subheader("chart-line", "Courbe alertes / rappel (TEST, grille officielle)")
st.caption(
    "Cette courbe est calculée une fois pour toutes sur l'ensemble du segment TEST, sans tenir "
    "compte des filtres ci-dessus : elle sert de référence stable pour situer le seuil courant "
    "(ligne rouge)."
)
fig = go.Figure()
fig.add_scatter(x=curve["threshold"], y=curve["recall"], name="Recall", mode="lines")
fig.add_scatter(x=curve["threshold"], y=curve["precision"], name="Precision", mode="lines")
fig.add_vline(x=threshold, line_dash="dash", line_color="#C0392B", annotation_text="seuil courant")
fig.update_layout(xaxis_title="Seuil", yaxis_title="Taux")
st.plotly_chart(style_fig(fig, height=300), use_container_width=True)
st.caption("Référence précalculée sur `data/demo/alert_threshold_curve.parquet` (segment TEST complet, non filtré).")

st.divider()

icon_subheader("table", "Transactions signalées (score, montant, type, facteurs)")
top_table = flagged.sort_values("fraud_score", ascending=False).head(50)[
    ["fraud_score", "amount", "type", "event_day", "event_hour", "top_factors"]
]
st.dataframe(
    top_table.rename(
        columns={
            "fraud_score": "Score",
            "amount": "Montant",
            "type": "Type",
            "event_day": "Jour",
            "event_hour": "Heure",
            "top_factors": "Facteurs (contribution XGBoost)",
        }
    ),
    use_container_width=True,
    hide_index=True,
)
st.caption(f"{min(50, n_alerts)} sur {n_alerts} alertes affichées, triées par score décroissant.")

csv = flagged.to_csv(index=False).encode("utf-8")
st.download_button("Exporter les alertes filtrées (CSV)", csv, file_name="alertes_filtrees.csv", mime="text/csv")

st.divider()
icon_subheader("eye", "Détail d'une transaction")
st.caption("Choisissez une transaction ci-dessous pour en voir le détail complet, ligne par ligne.")
if len(filtered) == 0:
    st.info("Aucune transaction pour ce filtre.")
else:
    filtered_sorted = filtered.sort_values("fraud_score", ascending=False).reset_index(drop=True)
    idx = st.selectbox(
        "Choisir une transaction (par rang de score decroissant, dans le filtre courant)",
        options=list(range(min(200, len(filtered_sorted)))),
        format_func=lambda i: f"#{i + 1} — score {filtered_sorted.loc[i, 'fraud_score']:.4f} — {filtered_sorted.loc[i, 'type']} — {filtered_sorted.loc[i, 'amount']:.2f}",
    )
    row = filtered_sorted.loc[idx]
    with st.expander("Detail complet", expanded=True):
        d1, d2 = st.columns(2)
        with d1:
            st.write(f"**Type** : {row['type']}")
            st.write(f"**Montant** : {row['amount']:.2f}")
            st.write(f"**Jour / heure** : {row['event_day']} / {row['event_hour']}")
            st.write(f"**Score de fraude** : {row['fraud_score']:.4f}")
            st.write(f"**Fraude reelle (label PaySim)** : {'Oui' if row['isFraud'] else 'Non'}")
            st.write(f"**Segment** : {row['split']}")
        with d2:
            st.write(f"**Compte origine (hache)** : `{row['nameOrig_hash']}`")
            st.write(f"**Compte destination (hache)** : `{row['nameDest_hash']}`")
            st.write(f"**Solde origine avant/apres** : {row['oldbalanceOrg']:.2f} -> {row['newbalanceOrig']:.2f}")
            st.write(f"**Solde destination avant/apres** : {row['oldbalanceDest']:.2f} -> {row['newbalanceDest']:.2f}")
            st.write(f"**Compte origine vide apres transaction** : {'Oui' if row['origin_drained'] else 'Non'}")
        st.write(f"**Facteurs principaux (contribution XGBoost)** : {row['top_factors']}")

footer(dataset="PaySim (synthetique)", generated_at=None, model_version="XGBoost — models/fraud_model.ubj")
