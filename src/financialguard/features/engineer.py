"""Feature engineering sur la couche Silver (etape 4 du pipeline).

Enrichit `data/silver/transactions.parquet` EN PLACE (memes lignes, colonnes en
plus) avec des variables calculees uniquement a partir d'informations disponibles
au moment ou avant le `step` de la transaction courante -- aucune fuite future :

- `amount_log`                : log1p(amount).
- `origin_balance_gap` / `dest_balance_gap` : deja calcules par contracts.rules
  (residus de coherence de solde, formule dependante du type) et simplement
  transmis depuis Silver -- source unique de verite avec les regles BALANCE_001/002.
- `origin_drained`             : le compte origine avait un solde significatif avant
  la transaction et se retrouve pres de zero apres. Seuils assumes et documentes :
  oldbalanceOrg > 1.0 (solde initial non trivial) et newbalanceOrig <= 0.01
  (tolerance absolue de la regle BALANCE_001).
- `amount_to_origin_balance`   : amount / max(oldbalanceOrg, 1).
- `orig_tx_count_window` / `orig_amount_sum_window` : nombre et montant cumule des
  transactions du meme nameOrig dans les 24 steps STRICTEMENT precedents (fenetre
  glissante [step-24, step), step courant exclu -- cf. `closed="left"` de
  `rolling_*_by`), triees par step puis row_seq pour un depart-age deterministe des
  steps ex-aequo.
- `new_destination`            : vrai uniquement pour la toute premiere occurrence
  (par ordre step puis row_seq) du couple (nameOrig, nameDest) dans l'historique
  disponible du lot -- pas seulement "avant ce run", mais avant cette ligne precise.

Simplification assumee et documentee : `is_high_amount` n'est PAS calcule ici. Le
seuil (quantile) doit etre appris uniquement sur les donnees d'entrainement pour
eviter une fuite train/test ; il sera introduit a l'etape modele (hors perimetre
de cette mission ETL), qui reutilisera `amount_log` expose ici.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from financialguard.utils.config import resolve_path

ROLLING_WINDOW = "24i"  # 24 steps = 24 heures simulees


def engineer_features(config: dict) -> Path:
    silver_path = resolve_path(config["data"]["silver_path"]) / "transactions.parquet"
    df = pl.read_parquet(silver_path)

    df = df.with_columns(
        pl.col("amount").log1p().alias("amount_log"),
        (pl.col("amount") / pl.max_horizontal(pl.col("oldbalanceOrg"), pl.lit(1.0))).alias(
            "amount_to_origin_balance"
        ),
        ((pl.col("oldbalanceOrg") > 1.0) & (pl.col("newbalanceOrig") <= 0.01)).alias("origin_drained"),
    )

    df = df.sort(["nameOrig", "step", "row_seq"]).with_columns(pl.lit(1, dtype=pl.UInt32).alias("_one"))

    df = df.with_columns(
        pl.col("amount")
        .rolling_sum_by("step", window_size=ROLLING_WINDOW, closed="left")
        .over("nameOrig")
        .fill_null(0.0)
        .alias("orig_amount_sum_window"),
        pl.col("_one")
        .rolling_sum_by("step", window_size=ROLLING_WINDOW, closed="left")
        .over("nameOrig")
        .fill_null(0)
        .cast(pl.UInt32)
        .alias("orig_tx_count_window"),
        (pl.col("row_seq") == pl.col("row_seq").min().over(["nameOrig", "nameDest"])).alias("new_destination"),
    )

    df = df.drop("_one").sort("row_seq")

    df.write_parquet(silver_path, compression="zstd")
    return silver_path
