# Architecture — FinancialGuard

## Cycle de données

```mermaid
flowchart TD
    A["PaySim CSV (Kaggle, local)"] --> B["Manifeste + empreinte SHA-256"]
    B --> C["Bronze : Parquet partitionne par event_day"]
    C --> D["Moteur de controles Polars vectorise"]
    D --> E["Silver : transactions validees"]
    D --> Q["Quarantaine technique"]
    E --> F["Features temporelles et soldes"]
    F --> M["Regles explicites + XGBoost"]
    M --> G["Gold : scores et agregats horaires"]
    G --> DB["DuckDB / vues sur Parquet"]
    DB --> UI["Streamlit + Plotly (6 pages)"]
```

## Composants

| Composant | Rôle | Emplacement |
|---|---|---|
| Ingestion | CSV → Bronze Parquet, empreinte | `src/financialguard/data/ingest.py` |
| Contrôles qualité | Règles SCHEMA/DOMAIN/IDENTITY/BALANCE vectorisées | `src/financialguard/contracts/` |
| Routage | Silver vs quarantaine | `src/financialguard/data/route.py` |
| Features | Temporelles, soldes, vélocité | `src/financialguard/features/` |
| Modélisation | Baseline logistique + XGBoost, calibration, seuil | `src/financialguard/modeling/` |
| Bundle démo | Échantillon + agrégats légers | `scripts/build_demo_bundle.py` |
| Application | 6 pages Streamlit | `app/Home.py`, `app/pages/` |

## Versions

Chaque exécution est reliée à `code_version + data_sha256 + model_version` dans `reports/run_manifest.json`.

## Limites connues

- PaySim est un jeu **synthétique**, pas un export réel de transactions.
- Le taux de fraude et les montants ne sont pas représentatifs d'un système bancaire réel précis.
- La devise n'est pas nativement en FCFA (voir mention "unités monétaires simulées" dans l'application).

## Liens

- [`data-card.md`](data-card.md)
- [`model-card.md`](model-card.md)
- [`business-context.md`](business-context.md)
- [`demo-script.md`](demo-script.md)
