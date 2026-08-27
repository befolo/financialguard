"""Composants d'interface partages : theme, cartes KPI, bandeau, footer.

Objectif : que toutes les pages Streamlit se ressemblent (memes styles de
boutons/formulaires/KPI/titres), sans repeter du CSS/HTML dans chaque page.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from financialguard.utils.config import load_config

BRAND = load_config()["brand"]


def inject_base_css() -> None:
    st.markdown(
        f"""
        <style>
        .block-container {{
            max-width: 1180px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }}
        #MainMenu, footer {{visibility: hidden;}}

        .fg-banner {{
            background: {BRAND['surface']};
            border-left: 4px solid {BRAND['accent']};
            padding: 0.5rem 0.9rem;
            border-radius: 6px;
            font-size: 0.82rem;
            color: {BRAND['text']};
            margin-bottom: 1.1rem;
        }}

        .fg-kpi-card {{
            background: {BRAND['surface']};
            border: 1px solid #E3E7EB;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            text-align: left;
        }}
        .fg-kpi-label {{
            font-size: 0.78rem;
            color: #5B6673;
            text-transform: uppercase;
            letter-spacing: 0.02em;
            margin-bottom: 0.15rem;
        }}
        .fg-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {BRAND['primary']};
        }}
        .fg-kpi-delta-up {{ color: {BRAND['success']}; font-size: 0.8rem; }}
        .fg-kpi-delta-down {{ color: {BRAND['alert']}; font-size: 0.8rem; }}

        .fg-demo-note {{
            background: #EEF3F8;
            border-radius: 8px;
            padding: 0.6rem 0.9rem;
            font-size: 0.82rem;
            color: #3A4652;
            margin: 0.6rem 0 1rem 0;
        }}

        .fg-footer {{
            margin-top: 2.5rem;
            padding-top: 0.8rem;
            border-top: 1px solid #E3E7EB;
            font-size: 0.75rem;
            color: #8792A0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def independence_banner() -> None:
    st.markdown(
        '<div class="fg-banner">Démonstrateur technique indépendant, basé sur des '
        "données publiques synthétiques (PaySim). Ne représente aucun système, "
        "donnée ou décision réels d'Afriland First Bank ou de toute autre banque.</div>",
        unsafe_allow_html=True,
    )


def page_demo_note(text: str) -> None:
    st.markdown(f'<div class="fg-demo-note"><b>Ce que cette page démontre —</b> {text}</div>', unsafe_allow_html=True)


def kpi_row(items: list[dict]) -> None:
    """items: [{"label": str, "value": str, "delta": str|None, "positive": bool|None}]"""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        delta_html = ""
        if item.get("delta"):
            cls = "fg-kpi-delta-up" if item.get("positive", True) else "fg-kpi-delta-down"
            delta_html = f'<div class="{cls}">{item["delta"]}</div>'
        col.markdown(
            f"""
            <div class="fg-kpi-card">
                <div class="fg-kpi-label">{item['label']}</div>
                <div class="fg-kpi-value">{item['value']}</div>
                {delta_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def footer(dataset: str, generated_at: str | None, model_version: str | None, github_url: str | None = None) -> None:
    parts = [f"Dataset : {dataset}"]
    if generated_at:
        parts.append(f"Artefacts générés : {generated_at}")
    if model_version:
        parts.append(f"Version modèle : {model_version}")
    if github_url:
        parts.append(f'<a href="{github_url}" target="_blank">Code source</a>')
    st.markdown(f'<div class="fg-footer">{" · ".join(parts)}</div>', unsafe_allow_html=True)


def now_utc_str() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")


PLOTLY_COLORWAY = [BRAND["primary"], BRAND["accent"], BRAND["alert"], BRAND["success"], "#8E9AAE", "#C9A227"]


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        colorway=PLOTLY_COLORWAY,
        font=dict(family="Segoe UI, sans-serif", color=BRAND["text"], size=12),
        margin=dict(l=10, r=10, t=40, b=10),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
