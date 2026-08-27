"""Split temporel train/validation/test sur `step` (etape modelisation, point 1).

Le split est TEMPOREL, jamais aleatoire : les steps (heures simulees) les plus
anciens vont en train, les suivants en validation, les plus recents (segment
verrouille, jamais utilise pour choisir un seuil ou comparer des hyperparametres)
en test.

Les fractions (configs/base.yaml model.split) portent sur le nombre de steps
DISTINCTS couverts par le lot Silver, pas sur le nombre de lignes -- le volume de
transactions par heure n'etant pas uniforme (ni le taux de fraude), les fractions
de LIGNES realisees peuvent differer legerement des fractions de TEMPS visees.
Les deux sont consignees dans reports/split_manifest.json pour verification.

Politique d'arrondi (documentee) : train_steps = floor(n_steps*train_fraction),
val_steps = floor(n_steps*validation_fraction), le reste (residu d'arrondi
inclus) va au test. Ceci garantit que train+validation+test couvrent exactement
tous les steps presents, sans trou ni chevauchement, quelle que soit la
divisibilite exacte des fractions.
"""

from __future__ import annotations

import polars as pl

from financialguard.utils.config import resolve_path
from financialguard.utils.io import write_json

SPLIT_NAMES = ("train", "validation", "test")


def _silver_path(config: dict):
    return resolve_path(config["data"]["silver_path"]) / "transactions.parquet"


def compute_split_boundaries(config: dict) -> dict:
    """Calcule les bornes de step de chaque segment et le bilan de lignes/fraudes
    associe, puis ecrit reports/split_manifest.json. Deterministe et peu couteux
    (une seule colonne lue) : peut etre rappele a chaque etape sans recalcul lourd.
    """
    silver_path = _silver_path(config)
    steps = pl.scan_parquet(silver_path).select("step").collect()["step"]

    min_step = int(steps.min())
    max_step = int(steps.max())
    n_steps = max_step - min_step + 1
    n_distinct_steps = int(steps.n_unique())

    split_cfg = config["model"]["split"]
    train_frac = split_cfg["train_fraction"]
    val_frac = split_cfg["validation_fraction"]
    test_frac = split_cfg["test_fraction"]
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-9:
        raise ValueError("model.split: train/validation/test fractions doivent sommer a 1.0")

    train_steps_count = int(n_steps * train_frac)
    val_steps_count = int(n_steps * val_frac)

    train_start, train_end = min_step, min_step + train_steps_count - 1
    val_start, val_end = train_end + 1, train_end + val_steps_count
    test_start, test_end = val_end + 1, max_step

    if train_end < train_start or val_end < val_start or test_end < test_start:
        raise ValueError(
            "Bornes de split degenerees (pas assez de steps distincts pour les fractions demandees) : "
            f"train=[{train_start},{train_end}] val=[{val_start},{val_end}] test=[{test_start},{test_end}]"
        )

    in_train = pl.col("step").is_between(train_start, train_end)
    in_val = pl.col("step").is_between(val_start, val_end)
    in_test = pl.col("step").is_between(test_start, test_end)
    is_fraud = pl.col("isFraud") == 1

    row = (
        pl.scan_parquet(silver_path)
        .select(
            total_rows=pl.len(),
            train_rows=in_train.sum(),
            val_rows=in_val.sum(),
            test_rows=in_test.sum(),
            train_fraud_rows=(in_train & is_fraud).sum(),
            val_fraud_rows=(in_val & is_fraud).sum(),
            test_fraud_rows=(in_test & is_fraud).sum(),
            total_fraud_rows=is_fraud.sum(),
        )
        .collect()
        .row(0, named=True)
    )

    if row["train_rows"] + row["val_rows"] + row["test_rows"] != row["total_rows"]:
        raise AssertionError(
            "Bilan de lignes du split incorrect : "
            f"{row['train_rows']} + {row['val_rows']} + {row['test_rows']} != {row['total_rows']}"
        )

    manifest = {
        "method": "temporel_sur_step_non_aleatoire",
        "step_column": "step",
        "min_step": min_step,
        "max_step": max_step,
        "n_steps_span": n_steps,
        "n_distinct_steps": n_distinct_steps,
        "requested_fractions": {"train": train_frac, "validation": val_frac, "test": test_frac},
        "rounding_policy": (
            "train_steps=floor(n_steps*train_fraction), val_steps=floor(n_steps*validation_fraction), "
            "le reste (residu d'arrondi inclus) va au segment test (dernier, verrouille)."
        ),
        "boundaries": {
            "train": {"step_start": train_start, "step_end": train_end},
            "validation": {"step_start": val_start, "step_end": val_end},
            "test": {"step_start": test_start, "step_end": test_end},
        },
        "row_counts": {
            "total": row["total_rows"],
            "train": row["train_rows"],
            "validation": row["val_rows"],
            "test": row["test_rows"],
        },
        "row_fractions_achieved": {
            "train": row["train_rows"] / row["total_rows"],
            "validation": row["val_rows"] / row["total_rows"],
            "test": row["test_rows"] / row["total_rows"],
        },
        "fraud_row_counts": {
            "total": row["total_fraud_rows"],
            "train": row["train_fraud_rows"],
            "validation": row["val_fraud_rows"],
            "test": row["test_fraud_rows"],
        },
        "fraud_rate": {
            "train": row["train_fraud_rows"] / row["train_rows"] if row["train_rows"] else 0.0,
            "validation": row["val_fraud_rows"] / row["val_rows"] if row["val_rows"] else 0.0,
            "test": row["test_fraud_rows"] / row["test_rows"] if row["test_rows"] else 0.0,
        },
        "note": (
            "Le test (dernier segment temporel) n'est jamais utilise pour choisir un seuil, comparer "
            "des hyperparametres ou sous-echantillonner -- il est uniquement lu par evaluate.py."
        ),
    }

    write_json(resolve_path("reports") / "split_manifest.json", manifest)
    return manifest


def load_split_frames(config: dict, manifest: dict | None = None) -> dict[str, pl.DataFrame]:
    """Charge le lot Silver complet une fois et le decoupe en 3 DataFrames eager
    (train/validation/test) selon les bornes de step du manifest (calcule si absent)."""
    if manifest is None:
        manifest = compute_split_boundaries(config)

    df = pl.read_parquet(_silver_path(config))
    frames: dict[str, pl.DataFrame] = {}
    for name in SPLIT_NAMES:
        bounds = manifest["boundaries"][name]
        frames[name] = df.filter(pl.col("step").is_between(bounds["step_start"], bounds["step_end"]))
    return frames
