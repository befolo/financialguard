"""Generation de transactions synthetiques pour la page "Simulation de lot".

Reutilise TELS QUELS les memes modules que le pipeline reel :
  - `financialguard.contracts.rules.evaluate_rules` pour les regles de qualite
    (memes formules de coherence de solde que Bronze -> Silver) ;
  - `financialguard.modeling.features.build_feature_frame` pour la matrice de
    features (meme ordre de colonnes que `models/feature_schema.json`).
Seule la generation des valeurs BRUTES (type, montant, soldes, comptes) est
propre a cette page -- le reste est le code de production, pas une
reimplementation simplifiee.

Simplifications assumees et documentees :
  - Les compteurs de velocite (`orig_tx_count_window`, `orig_amount_sum_window`)
    ne portent que sur le lot synthetique genere lui-meme -- aucun historique
    reel n'est disponible en memoire pour un lot simule. Un petit pool de
    comptes synthetiques est reutilise a dessein pour que ce signal ne soit
    pas systematiquement nul.
  - Type et montant sont tires de lois apprises sur `data/demo/transaction_sample.parquet`
    (donnees reelles), separement pour la population fraude / non-fraude --
    pas de valeurs inventees en dur.
  - Une transaction "anomalie" reproduit le signal dominant documente dans
    `docs/model-card.md` (compte d'origine quasi vide apres l'operation) :
    c'est une CONSTRUCTION deliberee pour demontrer la reaction du modele,
    pas un echantillonnage de vraies fraudes. Le label qui en resulte
    (`isFraud`) est une anomalie INJECTEE par ce generateur, pas un vrai label
    PaySim -- affiche comme tel dans l'application.
"""

from __future__ import annotations

import time

import numpy as np
import polars as pl
import xgboost as xgb

from financialguard.contracts.rules import evaluate_rules
from financialguard.data.route import SILVER_COLUMNS
from financialguard.modeling.features import build_feature_frame

ROLLING_WINDOW = "24i"
ACCOUNTS_PER_TX = 3  # taille du pool de comptes synthetiques ~ n / ACCOUNTS_PER_TX
# Colonnes intermediaires de `contracts.rules.evaluate_rules` qui ne font PAS partie du
# schema Silver reel (route.py::SILVER_COLUMNS les laisse de cote) -- il faut les retirer
# avant `build_feature_frame`, sinon elles seraient comptees comme features supplementaires
# et desalignaient la matrice X par rapport a `models/feature_schema.json`.
NON_SILVER_INTERMEDIATE_COLUMNS = [
    "dq_schema_001_ok",
    "dq_schema_002_ok",
    "dq_domain_001_ok",
    "dq_domain_002_ok",
    "dq_domain_003_ok",
    "dq_identity_001_ok",
]


def _sample_types_and_amounts(
    rng: np.random.Generator, n: int, stats: dict[tuple[str, int], dict], is_anomaly: bool
) -> tuple[np.ndarray, np.ndarray]:
    """`stats`: {(type, isFraud): {"n", "mu", "sigma"}} appris sur transaction_sample
    (mu/sigma = moyenne/ecart-type de log1p(amount)). Restreint aux types reellement
    observes pour la classe demandee (ex: seuls TRANSFER/CASH_OUT ont des fraudes dans
    PaySim -- on ne genere pas d'anomalie CASH_IN si le reel n'en montre aucune)."""
    if n == 0:
        return np.array([], dtype=object), np.array([], dtype=np.float64)

    key_flag = 1 if is_anomaly else 0
    available = {t: v for (t, f), v in stats.items() if f == key_flag and v["n"] > 0}
    if not available:
        available = {t: v for (t, f), v in stats.items() if v["n"] > 0}

    types = list(available.keys())
    weights = np.array([available[t]["n"] for t in types], dtype=np.float64)
    weights = weights / weights.sum()

    type_idx = rng.choice(len(types), size=n, p=weights)
    sampled_types = np.array(types, dtype=object)[type_idx]

    mus = np.array([available[t]["mu"] for t in types])[type_idx]
    sigmas = np.array([max(available[t]["sigma"] or 0.5, 0.05) for t in types])[type_idx]
    log_amounts = rng.normal(mus, sigmas)
    amounts = np.clip(np.expm1(log_amounts), 1.0, None)
    return sampled_types, amounts


def generate_batch(
    n: int,
    anomaly_rate: float,
    seed: int,
    stats: dict[tuple[str, int], dict],
    config: dict,
    high_amount_threshold: float,
    feature_columns: list[str],
    base_step: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Retourne (df_display, feat_df) -- df_display porte les colonnes lisibles +
    `isFraud` (anomalie injectee), feat_df la matrice de features (ordre fige)."""
    rng = np.random.default_rng(seed)
    n_anomaly = int(round(n * anomaly_rate))
    n_normal = n - n_anomaly
    is_anomaly = np.array([True] * n_anomaly + [False] * n_normal)
    rng.shuffle(is_anomaly)

    anomaly_types, anomaly_amounts = _sample_types_and_amounts(rng, n_anomaly, stats, is_anomaly=True)
    normal_types, normal_amounts = _sample_types_and_amounts(rng, n_normal, stats, is_anomaly=False)

    types = np.empty(n, dtype=object)
    amounts = np.empty(n, dtype=np.float64)
    types[is_anomaly] = anomaly_types
    types[~is_anomaly] = normal_types
    amounts[is_anomaly] = anomaly_amounts
    amounts[~is_anomaly] = normal_amounts

    # Soldes : "draine" (quasi vide apres operation) pour les anomalies, confortable sinon --
    # c'est le signal dominant reel documente dans docs/model-card.md (feature origin_drained,
    # seuil ABSOLU newbalanceOrig <= 0.01 -- voir features/engineer.py). Une marge MULTIPLICATIVE
    # (ex: +3%) laisserait un reliquat de plusieurs milliers d'unites sur de gros montants et
    # manquerait ce seuil absolu : on ajoute donc un residu ABSOLU minuscule pour les anomalies.
    anomaly_residual = rng.uniform(0.0, 0.01, n)
    old_balance_org = np.where(is_anomaly, amounts + anomaly_residual, amounts * rng.uniform(1.5, 6.0, n))
    cash_in = types == "CASH_IN"
    new_balance_orig = np.clip(np.where(cash_in, old_balance_org + amounts, old_balance_org - amounts), 0.0, None)

    old_balance_dest = amounts * rng.uniform(0.1, 3.0, n)
    new_balance_dest = np.clip(np.where(cash_in, old_balance_dest - amounts, old_balance_dest + amounts), 0.0, None)

    n_accounts = max(5, n // ACCOUNTS_PER_TX)
    orig_pool = np.array([f"SIM_ORIG_{i:06d}" for i in range(n_accounts)])
    dest_pool = np.array([f"SIM_DEST_{i:06d}" for i in range(n_accounts)])
    name_orig = orig_pool[rng.integers(0, n_accounts, n)]
    name_dest = dest_pool[rng.integers(0, n_accounts, n)]

    steps = base_step + rng.integers(0, 24, n)  # lot etale sur les 24 prochaines heures simulees

    df = pl.DataFrame(
        {
            "row_seq": np.arange(n, dtype=np.uint32),
            "step": steps.astype(np.int64),
            "type": types.astype(str),
            "amount": amounts,
            "nameOrig": name_orig,
            "oldbalanceOrg": old_balance_org,
            "newbalanceOrig": new_balance_orig,
            "nameDest": name_dest,
            "oldbalanceDest": old_balance_dest,
            "newbalanceDest": new_balance_dest,
            "isFraud": is_anomaly.astype(np.int64),  # anomalie INJECTEE, pas un vrai label PaySim
            "isFlaggedFraud": np.zeros(n, dtype=np.int64),
        }
    ).with_columns(
        (((pl.col("step") - 1) // 24) + 1).alias("event_day"),
        ((pl.col("step") - 1) % 24).alias("event_hour"),
    )

    df = evaluate_rules(df, config)  # memes regles de qualite / gaps de solde que le pipeline reel
    df = df.with_columns(
        (pl.col("transaction_fingerprint").count().over("transaction_fingerprint") > 1).alias("dq_duplicate_found")
    )
    df = df.drop([c for c in NON_SILVER_INTERMEDIATE_COLUMNS if c in df.columns])
    # Reordonne EXACTEMENT comme le schema Silver reel (data.route.SILVER_COLUMNS) -- l'ordre
    # des colonnes du DataFrame determine l'ordre des features retourne par build_feature_frame
    # (numeric_feature_columns parcourt df.columns tel quel) : un ordre different desalignerait
    # silencieusement la matrice X vis-a-vis de models/feature_schema.json.
    df = df.select([c for c in SILVER_COLUMNS if c in df.columns])

    df = df.with_columns(
        pl.col("amount").log1p().alias("amount_log"),
        (pl.col("amount") / pl.max_horizontal(pl.col("oldbalanceOrg"), pl.lit(1.0))).alias("amount_to_origin_balance"),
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

    feat_df, cols = build_feature_frame(df, config, high_amount_threshold)
    if cols != feature_columns:
        raise AssertionError(
            "Colonnes de features generees incoherentes avec models/feature_schema.json -- "
            f"attendu {feature_columns}, obtenu {cols}"
        )
    return df, feat_df


def score_batch(booster: xgb.Booster, feat_df: pl.DataFrame, feature_columns: list[str]) -> np.ndarray:
    X = feat_df.to_numpy().astype(np.float32)
    dmatrix = xgb.DMatrix(X, feature_names=feature_columns)
    return booster.predict(dmatrix)


def run_simulation(
    n: int,
    anomaly_rate: float,
    seed: int,
    stats: dict,
    config: dict,
    high_amount_threshold: float,
    feature_columns: list[str],
    base_step: int,
    booster: xgb.Booster,
) -> dict:
    t0 = time.perf_counter()
    df, feat_df = generate_batch(n, anomaly_rate, seed, stats, config, high_amount_threshold, feature_columns, base_step)
    scores = score_batch(booster, feat_df, feature_columns)
    elapsed = time.perf_counter() - t0

    result_df = df.with_columns(
        pl.Series("fraud_score", scores),
        pl.Series("is_high_amount", feat_df["is_high_amount"].to_numpy()),
    ).select(
        [
            "row_seq",
            "step",
            "event_day",
            "event_hour",
            "type",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "origin_drained",
            "is_high_amount",
            "isFraud",
            "fraud_score",
        ]
    )
    return {"df": result_df, "elapsed_seconds": elapsed, "n": n, "anomaly_rate": anomaly_rate, "seed": seed}
