"""Icones Iconify (jeu tabler) pour remplacer les emojis dans toute l'application.

Chaque icone est chargee depuis l'API publique Iconify (https://iconify.design),
coloree selon la palette de marque, et inseree en HTML inline -- aucune police
d'emoji dependante du systeme d'exploitation du lecteur.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from financialguard.utils.config import load_config  # noqa: E402

BRAND = load_config()["brand"]

ICONIFY_BASE = "https://api.iconify.design/tabler"


def icon_html(name: str, size: int = 20, color: str | None = None) -> str:
    """HTML `<img>` pour une icone tabler (voir https://icon-sets.iconify.design/tabler/)."""
    color_value = (color or BRAND["primary"]).replace("#", "%23")
    return (
        f'<img src="{ICONIFY_BASE}/{name}.svg?color={color_value}" '
        f'width="{size}" height="{size}" style="vertical-align:-4px" alt="" />'
    )


def icon_title(name: str, text: str, color: str | None = None) -> None:
    """Titre de page (remplace st.title + emoji)."""
    st.markdown(
        f'<h1 style="display:flex;align-items:center;gap:12px;margin-bottom:0.2rem;">'
        f'{icon_html(name, size=34, color=color)}<span>{text}</span></h1>',
        unsafe_allow_html=True,
    )


def icon_subheader(name: str, text: str, color: str | None = None) -> None:
    """Sous-titre de section (remplace st.subheader + emoji)."""
    st.markdown(
        f'<h3 style="display:flex;align-items:center;gap:9px;margin-top:1.4rem;">'
        f'{icon_html(name, size=22, color=color)}<span>{text}</span></h3>',
        unsafe_allow_html=True,
    )


def icon_label(name: str, text: str, color: str | None = None) -> str:
    """Fragment HTML pour un libelle en ligne (ex: navigation, badge, item de liste)."""
    return f'{icon_html(name, size=16, color=color)}&nbsp;{text}'


def icon_callout(name: str, text: str, tone: str = "info") -> None:
    """Encart avec icone, pour remplacer les emojis d'avertissement (warning, ban, globe...)."""
    tone_colors = {
        "info": BRAND["accent"],
        "warning": "#B8860B",
        "danger": BRAND["alert"],
        "success": BRAND["success"],
    }
    color = tone_colors.get(tone, BRAND["accent"])
    st.markdown(
        f'<div style="display:flex;gap:10px;align-items:flex-start;background:{BRAND["surface"]};'
        f'border-left:4px solid {color};border-radius:6px;padding:0.7rem 0.9rem;margin:0.7rem 0;">'
        f'<span style="flex-shrink:0;margin-top:2px;">{icon_html(name, size=20, color=color)}</span>'
        f'<span style="font-size:0.92rem;color:{BRAND["text"]};">{text}</span></div>',
        unsafe_allow_html=True,
    )
