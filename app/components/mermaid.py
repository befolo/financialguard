"""Rendu d'un diagramme Mermaid dans Streamlit.

Streamlit expose nativement `st.mermaid_chart` (verifie sur la version installee,
voir `pyproject.toml` streamlit>=1.38) -- rendu cote client, pas de dependance
CDN externe. Note : un simple bloc de code ```mermaid``` dans `st.markdown` ne
suffit PAS a declencher ce rendu (verifie manuellement) -- `st.mermaid_chart`
est l'API dediee. Le code source du diagramme est repris tel quel de
`docs/architecture.md`."""

from __future__ import annotations

import streamlit as st


def render_mermaid(source: str, height: int | None = None) -> None:
    st.mermaid_chart(source)
