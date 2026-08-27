"""Architecture & Limites -- schema du pipeline, limites PaySim, reproductibilite."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import streamlit as st

_APP_DIR = Path(__file__).resolve().parents[1]
_SRC = _APP_DIR.parent / "src"
for p in (_APP_DIR, _SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from components.data import (
    demo_bundle_available,
    load_doc_text,
    load_json_model,
    load_json_report,
)
from components.icons import BRAND, icon_callout, icon_html, icon_subheader, icon_title
from components.mermaid import render_mermaid
from components.theme import footer, inject_base_css, page_demo_note

from financialguard.utils.config import resolve_path

st.set_page_config(page_title="FinancialGuard — Comment ça marche", page_icon="🧭", layout="wide")
inject_base_css()
icon_title("route", "Comment ça marche, et ce que ça ne fait pas")

if not demo_bundle_available():
    st.error("Le bundle de démonstration est incomplet. Il faut d'abord exécuter le script qui le prépare (`scripts/build_demo_bundle.py`).")
    st.stop()

page_demo_note(
    "cette page raconte le trajet complet d'une transaction dans le pipeline, explique "
    "pourquoi chaque outil a été choisi, et rappelle honnêtement ce que ce démonstrateur "
    "ne sait pas faire. Tout ce qui est affiché ici est lu directement dans les rapports "
    "produits par les scripts, jamais recopié à la main."
)

run_manifest = load_json_report("run_manifest.json")
training_manifest = load_json_model("training_manifest.json")

icon_subheader("route-2", "Le trajet d'une transaction, étape par étape")
st.markdown(
    "Avant d'y voir un score de risque, une transaction PaySim traverse plusieurs étapes, "
    "chacune avec un rôle précis. Le schéma ci-dessous montre l'enchaînement complet, du "
    "fichier source jusqu'au tableau de bord."
)
architecture_md = load_doc_text("architecture.md")
mermaid_match = re.search(r"```mermaid\n(.*?)```", architecture_md, re.DOTALL)
if mermaid_match:
    render_mermaid(mermaid_match.group(1).strip())
else:
    st.warning("Le schéma du pipeline est introuvable dans la documentation (docs/architecture.md).")

st.caption("Schéma repris tel quel de la documentation technique du projet (docs/architecture.md).")

st.divider()

icon_subheader("list-details", "Le rôle de chaque étape, expliqué simplement")

PIPELINE_STEPS = [
    (
        "download",
        "Ingestion",
        "Le fichier PaySim est lu et converti dans un format colonnaire compressé (Parquet), "
        "avec un identifiant d'exécution et un horodatage ajoutés à chaque ligne. C'est la "
        "seule étape qui touche au fichier brut : tout ce qui suit travaille sur cette copie.",
        "src/financialguard/data/ingest.py",
    ),
    (
        "shield-check",
        "Contrôles de qualité",
        "Une dizaine de règles vérifient chaque ligne : le montant est-il positif, le type "
        "d'opération est-il connu, les soldes avant/après sont-ils cohérents avec le montant. "
        "Ces règles tournent en une seule passe vectorisée, sans boucle ligne à ligne, pour "
        "rester rapides sur plusieurs millions de transactions.",
        "src/financialguard/contracts/",
    ),
    (
        "arrows-split",
        "Tri entre lignes exploitables et lignes rejetées",
        "Une ligne qui échoue une règle bloquante (schéma incorrect, montant négatif) part en "
        "quarantaine et n'entre jamais dans le modèle. Une ligne qui déclenche seulement un "
        "avertissement (par exemple un solde qui ne se recoupe pas exactement) reste "
        "exploitable, mais garde une trace de l'anomalie : ce n'est pas parce qu'un compte a "
        "un solde inhabituel que la transaction est frauduleuse.",
        "src/financialguard/data/route.py",
    ),
    (
        "sparkles",
        "Construction des indicateurs",
        "À partir des colonnes brutes, le pipeline calcule des indicateurs plus parlants pour "
        "un modèle : l'heure de la journée, l'écart au solde attendu, le nombre d'opérations "
        "récentes du même compte. Chaque indicateur n'utilise que des informations disponibles "
        "avant l'instant de la transaction, jamais ce qui se passe après.",
        "src/financialguard/features/",
    ),
    (
        "chart-dots",
        "Comparaison de deux modèles",
        "Un modèle simple (régression logistique) sert de référence, et un modèle plus "
        "sophistiqué (XGBoost) est entraîné et comparé dessus sur les mêmes données. Le seuil "
        "au-delà duquel une transaction déclenche une alerte n'est pas fixé arbitrairement à "
        "50 % : il est choisi pour équilibrer le coût d'une fraude manquée et celui d'une "
        "fausse alerte à investiguer.",
        "src/financialguard/modeling/",
    ),
    (
        "package",
        "Préparation du jeu de démonstration",
        "Le tableau de bord ne charge jamais le fichier complet (plusieurs centaines de "
        "méga-octets). Un échantillon représentatif et des agrégats déjà calculés sont "
        "préparés à l'avance, pour que l'application reste rapide à ouvrir.",
        "scripts/build_demo_bundle.py",
    ),
    (
        "layout-dashboard",
        "Tableau de bord",
        "Les six pages de l'application lisent uniquement ces fichiers légers et les artefacts "
        "du modèle déjà entraîné. Aucune page ne relance un entraînement : le modèle est chargé "
        "une seule fois et réutilisé pour tous les calculs.",
        "app/Home.py, app/pages/",
    ),
]

for icon_name, title, explanation, path in PIPELINE_STEPS:
    st.markdown(
        f'<div style="display:flex;gap:14px;margin-bottom:1.1rem;align-items:flex-start;">'
        f'<div style="flex-shrink:0;width:40px;height:40px;border-radius:10px;background:{BRAND["surface"]};'
        f'display:flex;align-items:center;justify-content:center;border:1px solid #E3E7EB;">'
        f'{icon_html(icon_name, size=22)}</div>'
        f'<div><b>{title}</b><br/><span style="font-size:0.92rem;color:#3A4652;">{explanation}</span>'
        f'<br/><code style="font-size:0.78rem;color:#8792A0;">{path}</code></div></div>',
        unsafe_allow_html=True,
    )

st.divider()

icon_subheader("tools", "Pourquoi ces outils, et pas d'autres")
st.markdown(
    "**Polars** exécute les transformations sur des millions de lignes en quelques secondes, "
    "sans faire tenir tout le fichier en mémoire d'un coup — un point important quand la "
    "source dépasse 6 millions de lignes. **DuckDB** permet ensuite d'interroger les fichiers "
    "Parquet légers directement en SQL depuis l'application, sans base de données à installer. "
    "**XGBoost** a été retenu comme modèle principal parce qu'il gère bien les relations non "
    "linéaires typiques d'un problème de fraude, tout en restant explicable ligne par ligne. "
    "**Streamlit et Plotly** fournissent l'interface interactive, et **Parquet compressé** "
    "sert de format d'échange commun entre toutes les étapes."
)

st.divider()

icon_subheader("alert-triangle", "Ce que ce démonstrateur ne sait pas faire")
data_card_md = load_doc_text("data-card.md")
limits_match = re.search(r"## Limites\n(.*?)\n## ", data_card_md, re.DOTALL)
limits_text = limits_match.group(1).strip() if limits_match else (
    "Le jeu de données est synthétique et ne couvre pas toutes les typologies de fraude "
    "réelles. Les montants ne sont pas exprimés en FCFA. Une seule période d'un mois est "
    "simulée, ce qui ne permet pas d'observer de dérive sur plusieurs mois."
)
st.markdown(limits_text)

icon_callout(
    "ban",
    "Ce projet ne bloque aucune transaction automatiquement, ne prend aucune décision "
    "bancaire réelle et n'a jamais été mis en contact avec des données personnelles "
    "réelles. Le détail complet est dans la fiche du modèle (docs/model-card.md, point 11).",
    tone="danger",
)

st.divider()

icon_subheader("fingerprint", "D'où viennent exactement ces chiffres")
st.markdown(
    "Pour qu'un résultat affiché ici soit vérifiable, chaque exécution du pipeline garde une "
    "trace : la version exacte du code, l'empreinte du fichier source utilisé, et la graine "
    "aléatoire qui rend l'entraînement reproductible."
)
r1, r2, r3, r4 = st.columns(4)
r1.metric("Empreinte source (SHA-256)", (run_manifest.get("source_sha256") or "n/a")[:16] + "...")
r2.metric("Version pipeline", training_manifest.get("pipeline_version", "n/a"))
r3.metric("Graine aleatoire", str(training_manifest.get("random_seed", "n/a")))
r4.metric("Run modele", training_manifest.get("run_id", "n/a")[:8])

st.caption(
    f"Run d'entrainement complet : `{training_manifest.get('run_id')}`, termine le "
    f"{training_manifest.get('finished_at_utc')}. Empreinte complete du fichier source dans "
    "`reports/run_manifest.json` (`source_sha256`) et `data/raw/manifest.json`."
)

st.divider()

icon_subheader("file-text", "Documentation complète")
st.markdown(
    "Les documents ci-dessous détaillent chacun un aspect du projet, et peuvent être "
    "consultés ou téléchargés directement depuis cette page."
)
doc_files = [
    ("data-card.md", "Data Card — provenance et limites de PaySim"),
    ("model-card.md", "Model Card — protocole, métriques, usages interdits"),
    ("architecture.md", "Architecture — cycle de données et composants"),
    ("business-context.md", "Contexte métier — pourquoi ce sujet"),
    ("security.md", "Sécurité — anonymisation, secrets, périmètre"),
]
for filename, label in doc_files:
    text = load_doc_text(filename)
    if not text:
        continue
    with st.expander(label):
        st.markdown(text)
        st.download_button(
            f"Telecharger {filename}",
            text.encode("utf-8"),
            file_name=filename,
            mime="text/markdown",
            key=f"dl_{filename}",
        )

readme_path = resolve_path("README.md")
if readme_path.exists():
    st.caption(f"README complet du projet disponible dans le depot : `{readme_path}`.")

footer(
    dataset="PaySim (synthetique)",
    generated_at=run_manifest.get("finished_at_utc"),
    model_version=f"pipeline {training_manifest.get('pipeline_version')} — run {training_manifest.get('run_id', '')[:8]}",
)
