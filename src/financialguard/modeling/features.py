"""Construction de la matrice de features d'entrainement (etape modelisation, point 2).

Regle de selection : TOUTES les colonnes de data/silver/transactions.parquet sauf
- configs/base.yaml `model.exclude_features` (isFraud, isFlaggedFraud, nameOrig,
  nameDest, transaction_fingerprint) ;
- les colonnes non numeriques non encodees.

`type` (categoriel, seule colonne texte restante hors identifiants) est encode en
one-hot contre la liste FIXE `quality.known_types` (pas les valeurs realisees dans
le lot passe en argument), pour garantir des colonnes identiques et dans le meme
ordre sur train/validation/test meme si une modalite rare est absente d'un segment.

Metadonnees de tracabilite pipeline exclues en plus des colonnes citees ci-dessus,
assumption documentee ici (necessaire pour respecter "colonnes non numeriques non
encodees" et eviter d'apprendre sur des artefacts d'ingestion sans signal
transactionnel reel) :
  - row_seq : index de sequence d'ingestion (ordre arbitraire du fichier source),
    pas un attribut de la transaction elle-meme.
  - ingestion_run_id, source_file, ingested_at_utc : metadonnees de tracabilite du
    pipeline (identiques pour tout un run), non numeriques et sans signal
    predictif transactionnel.

`is_high_amount` est calcule ICI (et non dans features/engineer.py, cf. sa
docstring) : seuil = quantile `model.high_amount_quantile` (defaut 0.95, voir
configs/base.yaml) de `amount_log`, appris SUR TRAIN UNIQUEMENT puis applique tel
quel a validation/test -- aucune fuite train/test.
"""

from __future__ import annotations

import polars as pl

METADATA_EXCLUDE = ["row_seq", "ingestion_run_id", "source_file", "ingested_at_utc"]
CATEGORICAL_COLUMN = "type"
TARGET_COLUMN = "isFraud"


def numeric_feature_columns(config: dict, available_columns: list[str]) -> list[str]:
    """Colonnes numeriques conservees telles quelles (avant encodage de `type` et
    ajout de `is_high_amount`), dans l'ordre du schema Silver pour la reproductibilite."""
    exclude = set(config["model"]["exclude_features"]) | set(METADATA_EXCLUDE)
    return [c for c in available_columns if c not in exclude and c != CATEGORICAL_COLUMN]


def fit_high_amount_threshold(train_df: pl.DataFrame, config: dict) -> float:
    """Seuil de `is_high_amount`, appris UNIQUEMENT sur `train_df` (jamais sur
    validation/test) -- quantile de `amount_log` (configs/base.yaml
    model.high_amount_quantile)."""
    quantile = config["model"]["high_amount_quantile"]
    return float(train_df["amount_log"].quantile(quantile, interpolation="linear"))


def build_feature_frame(
    df: pl.DataFrame, config: dict, high_amount_threshold: float
) -> tuple[pl.DataFrame, list[str]]:
    """Construit la matrice de features (colonnes numeriques + one-hot `type` +
    `is_high_amount`) pour un segment (train/validation/test) donne.

    Retourne (feature_df, feature_columns) ou feature_columns est la liste
    ORDONNEE des colonnes de feature_df -- c'est cet ordre qui est ecrit tel quel
    dans models/feature_schema.json et doit etre respecte a l'inference.
    """
    known_types = config["quality"]["known_types"]
    numeric_cols = numeric_feature_columns(config, df.columns)

    numeric_df = df.select(
        [
            pl.col(c).cast(pl.Int8) if df.schema[c] == pl.Boolean else pl.col(c).cast(pl.Float64)
            for c in numeric_cols
        ]
    )

    type_dummy_cols = [f"type_{t}" for t in known_types]
    type_df = df.select(
        [
            (pl.col(CATEGORICAL_COLUMN) == t).cast(pl.Int8).alias(f"type_{t}")
            for t in known_types
        ]
    )

    is_high_amount = (
        (df["amount_log"] >= high_amount_threshold).cast(pl.Int8).alias("is_high_amount")
    )

    feature_df = pl.concat([numeric_df, type_df, is_high_amount.to_frame()], how="horizontal")
    feature_columns = numeric_cols + type_dummy_cols + ["is_high_amount"]
    return feature_df.select(feature_columns), feature_columns


def to_xy(feature_df: pl.DataFrame, label_series: pl.Series):
    """Convertit en numpy float32 (features) / int8 (label) pour sklearn/XGBoost.
    float32 : volumetrie (millions de lignes) -- reduit de moitie la memoire vs
    float64 sans perte de precision significative pour ces variables."""
    import numpy as np

    X = feature_df.to_numpy().astype(np.float32)
    y = label_series.to_numpy().astype(np.int8)
    return X, y


def feature_schema_payload(
    feature_columns: list[str], config: dict, high_amount_threshold: float
) -> dict:
    return {
        "feature_columns": feature_columns,
        "n_features": len(feature_columns),
        "excluded_features_config": config["model"]["exclude_features"],
        "excluded_features_metadata_assumed": METADATA_EXCLUDE,
        "categorical_encoding": {
            "column": CATEGORICAL_COLUMN,
            "method": "one_hot_fixed_vocabulary",
            "known_types": config["quality"]["known_types"],
            "output_columns": [f"type_{t}" for t in config["quality"]["known_types"]],
        },
        "is_high_amount": {
            "source_column": "amount_log",
            "quantile": config["model"]["high_amount_quantile"],
            "threshold_value": high_amount_threshold,
            "fitted_on": "train_only",
        },
        "target_column": TARGET_COLUMN,
        "dtype": "float32",
    }
