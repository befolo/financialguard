# FinancialGuard

**Démonstrateur technique** de pipeline ETL et de détection de fraude sur des
transactions de mobile money — architecture Bronze/Silver/Gold, contrats de
données, moteur de règles + XGBoost, dashboard Streamlit interactif.

> **Indépendance** — Ce projet est un démonstrateur personnel réalisé dans le
> cadre d'une candidature. Il n'est ni commandité, ni validé, ni exploité par
> aucune banque. Les données utilisées sont synthétiques (PaySim) et ne
> permettent aucune décision bancaire réelle. Voir [`docs/business-context.md`](docs/business-context.md).

<!-- GIF de démonstration à ajouter ici -->
<!-- [![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](URL_A_COMPLETER) -->

## Problème métier

La fraude mobile money coûte environ 4 milliards $ par an au continent
africain (GSMA, 2025). Ce projet montre comment ingérer, qualifier et
scorer plusieurs millions de transactions pour isoler les anomalies
techniques et estimer un risque de fraude — avec les résultats affichés
issus de vraies exécutions du pipeline, jamais de chiffres inventés.

## Résultat et limites

Les métriques réelles (volume traité, taux de conformité, PR-AUC, rappel,
coût opérationnel...) sont générées par `make evaluate` et publiées dans
`reports/latest_metrics.json` — jamais codées en dur dans l'application.
PaySim est un jeu **synthétique**, calibré sur des journaux réels mais non
représentatif d'un système bancaire précis ; voir `docs/data-card.md` et
`docs/model-card.md` pour le détail des limites.

## Résultats mesurés

Chiffres réels issus de `reports/latest_metrics.json` (dernière exécution de
`make evaluate`, run du 2026-08-27, XGBoost sur `6 362 604` transactions
Silver, test verrouillé de `130 108` lignes dont `1 656` fraudes) :

- **PR-AUC (average precision)** sur test : `1,0000` (XGBoost) vs `0,9994` (baseline régression logistique)
- **Rappel au seuil retenu** sur test : `100,0 %` des fraudes détectées (XGBoost) vs `99,6 %` (baseline)
- **Précision au seuil retenu** sur test : `100,0 %` (XGBoost) vs `100,0 %` (baseline)
- **Coût opérationnel total** sur test (`coût_fraude_manquée × FN + coût_investigation × FP`) : `0,00` (XGBoost) vs `6,00` (baseline)

Voir `docs/model-card.md` pour la table complète et une mise en garde
importante : ces scores quasi parfaits sont une caractéristique connue de
PaySim (une fraude y vide quasi systématiquement le compte d'origine), pas
une performance transférable à un système bancaire réel.

## Architecture

```mermaid
flowchart TD
    A["PaySim CSV (Kaggle, local)"] --> B["Bronze Parquet partitionne"]
    B --> C["Moteur de controles Polars"]
    C --> D["Silver transactions"]
    C --> Q["Quarantaine technique"]
    D --> E["Features temporelles et soldes"]
    E --> M["Regles + modele XGBoost"]
    M --> G["Gold : scores et agregats"]
    G --> DB["DuckDB / Parquet"]
    DB --> UI["Streamlit + Plotly"]
```

## Données

Source : [PaySim — Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)
(6 362 620 transactions synthétiques, licence à vérifier avant toute
redistribution — le fichier brut n'est jamais commité). Voir
`data/raw/manifest.json` (généré par `make register-data`) pour la
provenance exacte et l'empreinte SHA-256 du fichier utilisé.

## Installation rapide

```bash
uv sync
uv run python scripts/register_raw_data.py
uv run streamlit run app/Home.py
```

## Reproduction complète

```bash
make setup
make register-data
make validate
make train
make evaluate
make build-bundle
make app
```

## Tests

```bash
make test
```

## Métriques

Voir `reports/latest_metrics.json` après `make evaluate`, et la page
"Performance du modèle" de l'application.

## Sécurité

Aucun secret n'est versionné. Les identifiants de compte sont hachés avant
tout affichage. Voir `docs/security.md`.

## Structure du dépôt

Voir `docs/architecture.md`.

## Licence et avertissement

Code sous licence MIT (voir `LICENSE`). Les données PaySim conservent leur
propre licence (à vérifier sur Kaggle avant toute redistribution). Ce
projet n'est affilié à aucune banque.
