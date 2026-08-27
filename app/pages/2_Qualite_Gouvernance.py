"""Qualite & Gouvernance -- entonnoir de routage, regles de qualite, quarantaine."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

_APP_DIR = Path(__file__).resolve().parents[1]
_SRC = _APP_DIR.parent / "src"
for p in (_APP_DIR, _SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from components.data import (
    demo_bundle_available,
    load_json_report,
    query_demo,
)
from components.icons import icon_callout, icon_subheader, icon_title
from components.theme import (
    footer,
    inject_base_css,
    page_demo_note,
    style_fig,
)

st.set_page_config(page_title="FinancialGuard — Qualité et gouvernance", page_icon="🧪", layout="wide")
inject_base_css()
icon_title("shield-lock", "Qualité et gouvernance des données")

if not demo_bundle_available():
    st.error("`data/demo/` incomplet — executez `uv run python scripts/build_demo_bundle.py`.")
    st.stop()

page_demo_note(
    "cette page raconte comment chaque transaction ingérée est triée entre celles jugées "
    "exploitables (Silver) et celles mises en quarantaine, détaille les règles de qualité qui "
    "prennent cette décision (`contracts/rules.py`) et montre de vrais exemples de lignes "
    "rejetées. Tout provient de `reports/run_manifest.json` et de "
    "`data/demo/data_quality_summary.parquet` / `quarantine_sample.parquet`, jamais d'un chiffre "
    "recopié à la main."
)

run_manifest = load_json_report("run_manifest.json")
input_rows = run_manifest["input_rows"]
silver_rows = run_manifest["silver_rows"]
quarantine_rows = run_manifest["quarantine_rows"]
dup_rows = run_manifest["duplicate_rows_dropped"]

dq_score = 1 - (quarantine_rows / input_rows if input_rows else 0.0)

top1, top2, top3 = st.columns(3)
top1.metric("Data Quality Score", f"{dq_score * 100:.3f} %", help="1 - (lignes en quarantaine ERROR / lignes ingerees), reports/run_manifest.json")
top2.metric("Lignes admissibles (Silver)", f"{silver_rows:,}".replace(",", " "))
top3.metric("Lignes en quarantaine (ERROR)", f"{quarantine_rows:,}".replace(",", " "))

st.divider()

col1, col2 = st.columns(2)

with col1:
    icon_subheader("filter", "Entonnoir de routage")
    funnel_values = [input_rows, input_rows - quarantine_rows, silver_rows]
    funnel = go.Figure(
        go.Funnel(
            y=["Ingéré (Bronze)", "Passe les règles ERROR", "Conservé en Silver (dédupliqué)"],
            x=funnel_values,
            textinfo="value+percent initial",
            texttemplate="%{value:,} (%{percentInitial:.4%})",
            marker=dict(color=["#1F4E79", "#2E86AB", "#1E8449"]),
            connector=dict(line=dict(color="#C9CFD6", width=1)),
        )
    )
    st.plotly_chart(style_fig(funnel, height=320), use_container_width=True)

    reject_share = quarantine_rows / input_rows if input_rows else 0.0
    if reject_share < 0.01:
        icon_callout(
            "info-circle",
            f"Les trois barres paraissent presque identiques : c'est le résultat attendu, pas un "
            f"défaut du graphique. Seules {quarantine_rows:,} lignes sur {input_rows:,} "
            f"({reject_share:.4%}) échouent une règle bloquante et partent en quarantaine — la "
            f"quasi-totalité du fichier est structurellement valide. Les vraies anomalies se "
            f"trouvent à droite : ce sont des avertissements de solde conservés dans Silver, pas "
            f"des rejets.".replace(",", " "),
            tone="info",
        )
    st.caption(
        f"Sur {input_rows:,} lignes ingérées, {input_rows - quarantine_rows:,} passent les "
        f"règles ERROR, puis {silver_rows:,} restent en Silver après déduplication "
        f"({dup_rows:,} doublons retirés).".replace(",", " ")
    )

with col2:
    icon_subheader("chart-bar", "Taux d'échec par règle")
    dq_df = query_demo("SELECT * FROM {data_quality_summary} ORDER BY severity, rule_id")
    bar = go.Figure(
        go.Bar(
            x=dq_df["rule_id"],
            y=dq_df["failure_rate"] * 100,
            marker_color=["#C0392B" if s == "ERROR" else "#2E86AB" for s in dq_df["severity"]],
            text=[f"{v * 100:.3f}%" for v in dq_df["failure_rate"]],
            textposition="outside",
        )
    )
    bar.update_layout(xaxis_title="Regle", yaxis_title="Taux d'echec (%)")
    st.plotly_chart(style_fig(bar, height=320), use_container_width=True)
    st.caption("En rouge, les règles ERROR (rejet en quarantaine). En bleu, les règles WARNING, dont le signal reste conservé en Silver (`dq_*_ok`).")

with st.expander("Detail des 10 regles (severite, description, volumes)"):
    st.dataframe(
        dq_df[["rule_id", "severity", "description", "rows_evaluated", "rows_failed", "failure_rate"]],
        use_container_width=True,
        hide_index=True,
    )

st.divider()

icon_subheader("table", "Volume et conformité par type et par période")
st.caption(
    "Les deux réglages ci-dessous filtrent le même tableau agrégé : le premier choisit les "
    "types de transaction à inclure, le second restreint la période simulée."
)
hourly = query_demo(
    "SELECT event_day, event_hour, type, transaction_count, fraud_count, "
    "origin_balance_compliance_rate, dest_balance_compliance_rate FROM {hourly_metrics}"
)
type_options = sorted(hourly["type"].unique().tolist())
c1, c2 = st.columns([1, 2])
with c1:
    selected_types = st.multiselect("Type de transaction", type_options, default=type_options)
with c2:
    day_range = st.slider(
        "Periode (event_day)",
        min_value=int(hourly["event_day"].min()),
        max_value=int(hourly["event_day"].max()),
        value=(int(hourly["event_day"].min()), int(hourly["event_day"].max())),
    )

filtered = hourly[
    hourly["type"].isin(selected_types) & hourly["event_day"].between(day_range[0], day_range[1])
]
if filtered.empty:
    st.warning("Aucune donnee pour ce filtre.")
else:
    by_type = (
        filtered.groupby("type")
        .agg(
            transaction_count=("transaction_count", "sum"),
            fraud_count=("fraud_count", "sum"),
            origin_balance_compliance_rate=("origin_balance_compliance_rate", "mean"),
            dest_balance_compliance_rate=("dest_balance_compliance_rate", "mean"),
        )
        .reset_index()
        .sort_values("transaction_count", ascending=False)
    )
    st.dataframe(
        by_type.rename(
            columns={
                "type": "Type",
                "transaction_count": "Transactions",
                "fraud_count": "Fraudes",
                "origin_balance_compliance_rate": "Conformite solde origine (moy.)",
                "dest_balance_compliance_rate": "Conformite solde destination (moy.)",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        f"Filtre appliqué : {', '.join(selected_types)}, jours {day_range[0]} à {day_range[1]}, "
        f"soit {int(filtered['transaction_count'].sum()):,} transactions.".replace(",", " ")
    )

st.divider()

icon_subheader("ban", "Exemples de lignes rejetées (quarantaine)")
quarantine_df = query_demo("SELECT * FROM {quarantine_sample} ORDER BY detected_at_utc")
st.caption(
    f"Ce run compte {len(quarantine_df)} ligne(s) en quarantaine au total, et elles sont toutes "
    "affichées ici intégralement : le volume est très faible (voir `data_quality_summary` pour "
    "le détail des taux)."
)
display_q = quarantine_df.copy()
display_q["transaction_fingerprint"] = display_q["transaction_fingerprint"].str.slice(0, 16) + "..."
st.dataframe(
    display_q.rename(
        columns={
            "transaction_fingerprint": "Empreinte (tronquee)",
            "run_id": "Run",
            "rule_id": "Regle(s) violee(s)",
            "severity": "Severite",
            "reason": "Raison",
            "detected_at_utc": "Detectee le",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

csv = quarantine_df.to_csv(index=False).encode("utf-8")
st.download_button("Exporter la quarantaine (CSV)", csv, file_name="quarantine_sample.csv", mime="text/csv")

footer(
    dataset="PaySim (synthetique)",
    generated_at=run_manifest.get("finished_at_utc"),
    model_version=None,
)
