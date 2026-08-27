"""Performance du modele -- baseline vs XGBoost, courbes, seuil, calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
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
    load_json_model,
    load_json_report,
    load_yaml_model_text,
)
from components.icons import icon_subheader, icon_title
from components.theme import footer, inject_base_css, page_demo_note, style_fig

st.set_page_config(page_title="FinancialGuard — Performance du modèle", page_icon="📈", layout="wide")
inject_base_css()
icon_title("chart-line", "Performance du modèle")

if not demo_bundle_available():
    st.error("`data/demo/` incomplet — executez `uv run python scripts/build_demo_bundle.py`.")
    st.stop()

page_demo_note(
    "cette page compare la baseline (régression logistique) et XGBoost sur les métriques "
    "réellement calculées par le pipeline (`reports/latest_metrics.json`, "
    "`models/baseline_metrics.json`). Les courbes ci-dessous sont recalculées à partir de ces "
    "mêmes rapports : aucun chiffre n'est inventé."
)

latest_metrics = load_json_report("latest_metrics.json")
baseline_metrics = load_json_model("baseline_metrics.json")
threshold_config = yaml.safe_load(load_yaml_model_text("threshold_config.yaml"))

xgb_test = latest_metrics["models"]["xgboost"]["test"]
base_test = latest_metrics["models"]["baseline_logistic_regression"]["test"]
k = latest_metrics["precision_at_k"]
winner = latest_metrics["winner_on_test_primary_metric"]

icon_subheader("scale", "Comparaison sur le TEST verrouillé (seuil figé par modèle)")
st.markdown(
    "Le tableau ci-dessous met côte à côte la baseline et XGBoost sur le même segment TEST, "
    "jamais utilisé pour choisir le seuil ou ajuster le modèle : c'est la mesure la plus "
    "honnête de ce que chaque modèle vaudrait en usage réel."
)
comparison = pd.DataFrame(
    {
        "Metrique": [
            "PR-AUC (average precision)",
            "ROC-AUC",
            "Recall (au seuil)",
            "Precision (au seuil)",
            f"Precision@{k}",
            "Brier score (plus bas = mieux)",
            "Cout total (test)",
            "Seuil retenu (validation)",
        ],
        "Baseline (LogReg)": [
            f"{base_test['average_precision_pr_auc']:.4f}",
            f"{base_test['roc_auc']:.4f}",
            f"{base_test['recall']:.4f}",
            f"{base_test['precision']:.4f}",
            f"{base_test[f'precision_at_k{k}']:.4f}",
            f"{base_test['brier_score']:.5f}",
            f"{base_test['cost_total']:.2f}",
            f"{base_test['threshold']:.4f}",
        ],
        "XGBoost": [
            f"{xgb_test['average_precision_pr_auc']:.4f}",
            f"{xgb_test['roc_auc']:.4f}",
            f"{xgb_test['recall']:.4f}",
            f"{xgb_test['precision']:.4f}",
            f"{xgb_test[f'precision_at_k{k}']:.4f}",
            f"{xgb_test['brier_score']:.5f}",
            f"{xgb_test['cost_total']:.2f}",
            f"{xgb_test['threshold']:.4f}",
        ],
    }
)
st.dataframe(comparison, use_container_width=True, hide_index=True)
st.success(
    f"Modèle retenu sur la métrique primaire (`{latest_metrics['primary_metric']}`, test) : "
    f"**{'XGBoost' if winner == 'xgboost' else 'Regression logistique (baseline)'}**."
)

csv = comparison.to_csv(index=False).encode("utf-8")
st.download_button("Exporter la comparaison (CSV)", csv, file_name="comparaison_modeles_test.csv", mime="text/csv")

st.divider()


def _curve_from_cost_sample(cost_curve_sample: list[dict], n_total: int, n_pos: int) -> pd.DataFrame:
    """Reconstruit precision/recall/FPR a chaque point de la courbe de cout deja calculee et
    sauvegardee par `modeling.threshold.select_threshold` (tri exact des scores, pas une
    grille) -- aucun rescoring, uniquement de l'arithmetique sur des comptes deja exacts."""
    rows = []
    n_neg = n_total - n_pos
    for point in cost_curve_sample:
        tp = n_pos - point["fn"]
        fp = point["fp"]
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / n_pos if n_pos else 0.0
        fpr = fp / n_neg if n_neg else 0.0
        rows.append(
            {"threshold": point["threshold"], "k_flagged": point["k_flagged"], "precision": precision, "recall": recall, "fpr": fpr, "cost": point["cost"]}
        )
    return pd.DataFrame(rows).sort_values("k_flagged")


xgb_val_info = latest_metrics["models"]["xgboost"]["threshold_selection_validation"]
base_val_info = latest_metrics["models"]["baseline_logistic_regression"]["threshold_selection_validation"]

xgb_curve = _curve_from_cost_sample(xgb_val_info["cost_curve_sample"], xgb_val_info["n_validation_rows"], xgb_val_info["n_validation_fraud"])
base_curve = _curve_from_cost_sample(base_val_info["cost_curve_sample"], base_val_info["n_validation_rows"], base_val_info["n_validation_fraud"])

icon_subheader("chart-dots", "Courbes PR / ROC (sur VALIDATION, courbe complète sauvegardée)")
st.caption(
    "Le TEST verrouillé n'apparaît que par des points fixes (tableau ci-dessus), et son seuil "
    "n'y est jamais réoptimisé. La courbe complète — précision, rappel et taux de faux positifs "
    "à chaque point de fonctionnement — n'est sauvegardée que pour VALIDATION, puisque c'est "
    "elle qui sert à choisir le seuil."
)
col_pr, col_roc = st.columns(2)
with col_pr:
    fig_pr = go.Figure()
    fig_pr.add_scatter(x=base_curve["recall"], y=base_curve["precision"], name="Baseline", mode="lines")
    fig_pr.add_scatter(x=xgb_curve["recall"], y=xgb_curve["precision"], name="XGBoost", mode="lines")
    fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision", title="Courbe Precision-Recall")
    st.plotly_chart(style_fig(fig_pr, height=320), use_container_width=True)
with col_roc:
    fig_roc = go.Figure()
    fig_roc.add_scatter(x=base_curve["fpr"], y=base_curve["recall"], name="Baseline", mode="lines")
    fig_roc.add_scatter(x=xgb_curve["fpr"], y=xgb_curve["recall"], name="XGBoost", mode="lines")
    fig_roc.add_scatter(x=[0, 1], y=[0, 1], name="Hasard", mode="lines", line=dict(dash="dash", color="#8E9AAE"))
    fig_roc.update_layout(xaxis_title="Taux de faux positifs", yaxis_title="Taux de vrais positifs (recall)", title="Courbe ROC")
    st.plotly_chart(style_fig(fig_roc, height=320), use_container_width=True)

st.divider()

icon_subheader("coin", "Coût métier vs seuil (VALIDATION)")
st.caption(
    f"Le coût se calcule ainsi : {threshold_config['costs']['missed_fraud']} × faux négatifs + "
    f"{threshold_config['costs']['investigation']} × faux positifs (voir `configs/base.yaml "
    "model.costs`)."
)
fig_cost = go.Figure()
fig_cost.add_scatter(x=base_curve["threshold"], y=base_curve["cost"], name="Baseline", mode="lines")
fig_cost.add_scatter(x=xgb_curve["threshold"], y=xgb_curve["cost"], name="XGBoost", mode="lines")
fig_cost.add_vline(
    x=threshold_config["selected_threshold"],
    line_dash="dash",
    line_color="#C0392B",
    annotation_text="seuil retenu (XGBoost)",
)
fig_cost.update_layout(xaxis_title="Seuil", yaxis_title="Cout total (validation)")
st.plotly_chart(style_fig(fig_cost, height=320), use_container_width=True)

st.divider()

icon_subheader("key", "Seuil retenu, et pourquoi")
st.markdown(
    f"Le modèle retenu pour la production est `{threshold_config['model']}` "
    f"(`{threshold_config['artifact']}`), avec un seuil d'alerte fixé à "
    f"`{threshold_config['selected_threshold']:.4f}`. Ce seuil n'a pas été choisi au hasard : "
    f"la méthode retenue est {threshold_config['selection_method']}, appliquée sur "
    f"{threshold_config['selected_on']} et jamais sur {threshold_config['never_tuned_on']}, "
    "pour ne pas biaiser l'évaluation finale.\n\n"
    f"À ce seuil, mesuré sur validation, la précision atteint "
    f"{threshold_config['validation_metrics_at_threshold']['precision']:.4f}, le rappel "
    f"{threshold_config['validation_metrics_at_threshold']['recall']:.4f}, pour un coût total "
    f"de {threshold_config['validation_metrics_at_threshold']['cost_total']:.2f}."
)

st.divider()

icon_subheader("target", "Calibration (Brier score, test complet)")
st.markdown(
    "Le Brier score mesure l'erreur quadratique moyenne entre la probabilité prédite par le "
    "modèle et le label réel : plus il est bas, mieux le modèle est calibré. Il est calculé par "
    "le pipeline sur l'intégralité du test, pas sur un échantillon. Un diagramme de fiabilité "
    "n'est pas tracé ici car l'échantillon de démonstration sur-représente délibérément les "
    "fraudes (elles y sont toutes incluses) : un découpage en tranches (binning) naïf serait "
    "biaisé sur cet échantillon."
)
fig_brier = go.Figure(
    go.Bar(
        x=["Baseline", "XGBoost"],
        y=[base_test["brier_score"], xgb_test["brier_score"]],
        marker_color=["#8E9AAE", "#1F4E79"],
        text=[f"{base_test['brier_score']:.5f}", f"{xgb_test['brier_score']:.5f}"],
        textposition="outside",
    )
)
fig_brier.update_layout(yaxis_title="Brier score (test)")
st.plotly_chart(style_fig(fig_brier, height=260), use_container_width=True)

st.divider()

with st.expander("Comment lire ces métriques ?"):
    st.markdown(
        "Le **PR-AUC** (average precision) est l'aire sous la courbe précision/rappel, et c'est "
        "la métrique primaire retenue ici, parce que la fraude est très rare (moins de 0,15 % "
        "des transactions) : l'accuracy serait trompeuse, puisque prédire « jamais de fraude » "
        "donnerait déjà plus de 99,8 % d'accuracy sans rien détecter du tout.\n\n"
        "Le **ROC-AUC** mesure la capacité du modèle à classer une fraude au-dessus d'une "
        "non-fraude ; il est moins sensible au déséquilibre des classes que l'accuracy, mais "
        "reste moins informatif que le PR-AUC dans ce contexte.\n\n"
        "La **précision** est la part réellement frauduleuse parmi les transactions signalées : "
        "c'est elle qui détermine le coût des faux positifs, autrement dit la charge "
        "d'investigation inutile. Le **rappel**, à l'inverse, est la part des fraudes réelles "
        "effectivement signalées : c'est lui qui détermine le coût des faux négatifs, c'est-à-dire "
        "la fraude manquée.\n\n"
        "La **précision@K** est la précision mesurée parmi les K scores les plus élevés, ce qui "
        "est pertinent quand la capacité d'investigation quotidienne est fixe (un nombre "
        "d'analystes-transactions par jour, par exemple).\n\n"
        "Enfin, plutôt que de retenir un seuil arbitraire comme 0,5, le pipeline choisit le "
        "seuil par coût métier : celui qui minimise `cout_fraude_manquee x FN + "
        "cout_investigation x FP` sur validation, jamais sur le test, qui reste ainsi une "
        "mesure honnête de généralisation."
    )
    st.markdown(
        "**Limite documentée (voir `docs/model-card.md`)** : les scores quasi parfaits obtenus "
        "ici (PR-AUC proche de 1,0) sont une caractéristique connue de PaySim, pas une preuve de "
        "facilité générale du problème. Dans ce jeu de données, une fraude vide presque toujours "
        "le compte d'origine, un signal quasi déterministe que capture la caractéristique "
        "`origin_drained`. Cette séparabilité ne reflète pas la difficulté d'une détection de "
        "fraude réelle, où le signal est bien plus bruité."
    )

footer(
    dataset="PaySim (synthetique)",
    generated_at=latest_metrics.get("generated_at_utc"),
    model_version=f"pipeline {latest_metrics.get('pipeline_version')}",
)
