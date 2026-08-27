"""Simulation de lot -- generation de transactions synthetiques et scoring en direct."""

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
    get_config,
    get_generation_stats,
    load_feature_schema,
    load_xgboost_model,
    load_yaml_model_text,
)
from components.icons import icon_subheader, icon_title
from components.simulate import run_simulation
from components.theme import (
    footer,
    inject_base_css,
    kpi_row,
    page_demo_note,
    style_fig,
)

st.set_page_config(page_title="FinancialGuard — Simulation de lot", page_icon="🧮", layout="wide")
inject_base_css()
icon_title("dice-5", "Simulation de lot")

if not demo_bundle_available():
    st.error("`data/demo/` incomplet — executez `uv run python scripts/build_demo_bundle.py`.")
    st.stop()

page_demo_note(
    "un lot de transactions est généré en mémoire à partir d'une graine reproductible, passe "
    "par les mêmes règles de qualité et le même assemblage de caractéristiques que le pipeline "
    "réel (`contracts.rules`, `modeling.features`), puis est noté par le modèle XGBoost déjà "
    "entraîné, chargé une seule fois en cache et jamais réentraîné depuis l'interface."
)

with st.expander("Comment ces transactions sont générées (limites assumées)"):
    st.markdown(
        "Le type et le montant de chaque transaction sont tirés d'une loi log-normale dont les "
        "paramètres — fréquence par type, moyenne et écart-type — sont appris sur "
        "`data/demo/transaction_sample.parquet` (des données PaySim réelles), séparément pour "
        "les transactions normales et pour les anomalies.\n\n"
        "Une anomalie injectée reproduit le signal dominant documenté dans `docs/model-card.md` : "
        "le compte d'origine se retrouve quasi vide après l'opération (`origin_drained`).\n\n"
        "Les compteurs de vélocité (`orig_tx_count_window` et similaires) ne portent que sur ce "
        "lot, faute d'historique réel disponible en mémoire : c'est une limite assumée d'une "
        "simulation autonome.\n\n"
        "Enfin, le label `isFraud` affiché pour ce lot est une anomalie injectée par ce "
        "générateur, pas un vrai label PaySim : il sert uniquement à vérifier que le modèle "
        "réagit au signal attendu, pas à mesurer une performance réelle (voir la page "
        "*Performance du modèle* pour les vraies métriques sur données test)."
    )

config = get_config()
feature_schema = load_feature_schema()
feature_columns = feature_schema["feature_columns"]
high_amount_threshold = feature_schema["is_high_amount"]["threshold_value"]
threshold_config = yaml.safe_load(load_yaml_model_text("threshold_config.yaml"))
official_threshold = float(threshold_config["selected_threshold"])
stats = get_generation_stats()
booster = load_xgboost_model()

st.divider()
icon_subheader("settings", "Paramètres du lot")
st.markdown(
    "Ces trois réglages contrôlent la génération : combien de transactions créer, quelle part "
    "d'entre elles porte une anomalie injectée volontairement, et quelle graine aléatoire rend "
    "le tirage reproductible d'une exécution à l'autre. Le seuil d'alerte, lui, n'est pas "
    "réglable ici : c'est celui retenu par le pipeline, affiché pour référence."
)
p1, p2, p3, p4 = st.columns(4)
with p1:
    n_rows = st.number_input("Nombre de transactions", min_value=100, max_value=20000, value=5000, step=100)
with p2:
    anomaly_pct = st.slider("Taux d'anomalie injectee (%)", 0.0, 20.0, 1.0, step=0.1)
with p3:
    seed = st.number_input("Graine aleatoire (reproductible)", min_value=0, max_value=999999, value=42, step=1)
with p4:
    st.metric("Seuil d'alerte applique", f"{official_threshold:.3f}", help="models/threshold_config.yaml — même seuil que la page Exploration des alertes")

generate = st.button("Générer les transactions", type="primary", use_container_width=False)

if generate:
    if "sim_current" in st.session_state:
        st.session_state["sim_previous"] = st.session_state["sim_current"]
    with st.spinner(f"Generation et scoring de {n_rows} transactions..."):
        result = run_simulation(
            n=int(n_rows),
            anomaly_rate=anomaly_pct / 100.0,
            seed=int(seed),
            stats=stats,
            config=config,
            high_amount_threshold=high_amount_threshold,
            feature_columns=feature_columns,
            base_step=744,  # juste apres le dernier step observe dans PaySim (1..743)
            booster=booster,
        )
    st.session_state["sim_current"] = result

if "sim_current" not in st.session_state:
    st.info("Cliquez sur *Générer les transactions* pour lancer une première simulation.")
    footer(dataset="PaySim (synthetique)", generated_at=None, model_version="XGBoost — models/fraud_model.ubj")
    st.stop()


def _summarize(result: dict) -> dict:
    df = result["df"]
    scores = df["fraud_score"].to_numpy()
    watch_threshold = max(0.01, official_threshold / 5)
    return {
        "n": result["n"],
        "suspectes": int((scores >= watch_threshold).sum()),
        "alertes": int((scores >= official_threshold).sum()),
        "fraude_estimee": float(scores.sum()),
        "temps": result["elapsed_seconds"],
        "watch_threshold": watch_threshold,
    }


current = _summarize(st.session_state["sim_current"])
previous = _summarize(st.session_state["sim_previous"]) if "sim_previous" in st.session_state else None


def _delta(cur, prev, fmt="{:+.0f}"):
    if prev is None:
        return None
    return fmt.format(cur - prev)


st.divider()
icon_subheader("clipboard-check", "Résultats du lot courant")

kpi_row(
    [
        {
            "label": "Suspectes",
            "value": f"{current['suspectes']:,}".replace(",", " "),
            "delta": _delta(current["suspectes"], previous["suspectes"] if previous else None),
            "positive": previous is not None and current["suspectes"] <= (previous["suspectes"] if previous else 0),
        },
        {
            "label": "Fraude estimee (Sigma scores)",
            "value": f"{current['fraude_estimee']:.1f}",
            "delta": _delta(current["fraude_estimee"], previous["fraude_estimee"] if previous else None, "{:+.1f}"),
            "positive": previous is not None and current["fraude_estimee"] <= (previous["fraude_estimee"] if previous else 0),
        },
        {
            "label": "Temps de traitement",
            "value": f"{current['temps'] * 1000:.0f} ms",
            "delta": _delta(current["temps"] * 1000, previous["temps"] * 1000 if previous else None, "{:+.0f} ms"),
            "positive": previous is not None and current["temps"] <= (previous["temps"] if previous else 0),
        },
        {
            "label": "Alertes (seuil officiel)",
            "value": f"{current['alertes']:,}".replace(",", " "),
            "delta": _delta(current["alertes"], previous["alertes"] if previous else None),
            "positive": previous is not None and current["alertes"] <= (previous["alertes"] if previous else 0),
        },
    ]
)
st.caption(
    f"Suspectes = score supérieur ou égal à {current['watch_threshold']:.3f} (zone de vigilance "
    f"élargie). Alertes = score supérieur ou égal à {official_threshold:.3f} (seuil officiel "
    "retenu par coût métier). Fraude estimée = somme des probabilités prédites, c'est-à-dire "
    "l'espérance du nombre de fraudes, pas un simple comptage au-delà d'un seuil."
)
if previous is None:
    st.caption("Premier lot de la session : pas encore de comparaison disponible.")
else:
    st.caption(f"Comparaison avec le lot précédent (n={previous['n']}, deltas ci-dessus).")

st.divider()
col_flow, col_check = st.columns([1, 1])

with col_flow:
    icon_subheader("filter", "Flux du lot")
    funnel = go.Figure(
        go.Funnel(
            y=["Generees", "Suspectes", "Alertes"],
            x=[current["n"], current["suspectes"], current["alertes"]],
        )
    )
    st.plotly_chart(style_fig(funnel, height=300), use_container_width=True)

with col_check:
    icon_subheader("circle-check", "Cohérence avec les anomalies injectées (indicatif)")
    df = st.session_state["sim_current"]["df"].to_pandas()
    n_injected = int(df["isFraud"].sum())
    n_detected = int(((df["fraud_score"] >= official_threshold) & (df["isFraud"] == 1)).sum())
    detect_rate = n_detected / n_injected if n_injected else 0.0
    st.metric(
        "Anomalies injectees retrouvees par le modele",
        f"{n_detected} / {n_injected} ({detect_rate * 100:.1f} %)",
        help="Indicatif seulement : vérifie que le modèle réagit au signal injecté par ce "
        "générateur, ce n'est pas une mesure de performance sur données réelles (voir page "
        "Performance du modèle).",
    )
    fig_hist = go.Figure()
    fig_hist.add_histogram(x=df.loc[df["isFraud"] == 0, "fraud_score"], name="Normales (generees)", opacity=0.7)
    fig_hist.add_histogram(x=df.loc[df["isFraud"] == 1, "fraud_score"], name="Anomalies injectees", opacity=0.7)
    fig_hist.add_vline(x=official_threshold, line_dash="dash", line_color="#C0392B")
    fig_hist.update_layout(barmode="overlay", xaxis_title="Score du modele", yaxis_title="Nombre de transactions")
    st.plotly_chart(style_fig(fig_hist, height=260), use_container_width=True)

st.divider()
icon_subheader("table", "Détail du lot (échantillon)")
top_scored = df.sort_values("fraud_score", ascending=False).head(100)[
    ["step", "event_day", "event_hour", "type", "amount", "origin_drained", "is_high_amount", "isFraud", "fraud_score"]
]
st.dataframe(
    top_scored.rename(
        columns={
            "type": "Type",
            "amount": "Montant",
            "origin_drained": "Compte origine vide apres",
            "is_high_amount": "Montant eleve (top 5% train)",
            "isFraud": "Anomalie injectee",
            "fraud_score": "Score modele",
        }
    ),
    use_container_width=True,
    hide_index=True,
)
st.caption("100 transactions au score le plus eleve, triees par score decroissant (sur les {} generees).".format(current["n"]))

csv = df.to_csv(index=False).encode("utf-8")
st.download_button("Exporter le lot scoree (CSV)", csv, file_name="lot_simule.csv", mime="text/csv")

footer(dataset="PaySim (synthetique)", generated_at=None, model_version="XGBoost — models/fraud_model.ubj")
