"""XGBoost avec taille d'entrainement DYNAMIQUE bornee par un budget de temps
(etape modelisation, point 4).

Strategie (documentee) :
  1. Calibrage : on entraine un petit nombre de rounds (config
     `training.calibration_rounds`, defaut 50) sur un sous-echantillon stratifie
     et reproductible (seed=42, config `training.calibration_rows`, defaut
     200 000 lignes) du train complet. On mesure le temps reel de ce calibrage.
  2. Estimation : temps_estime_plein = temps_calibrage
     * (n_train_complet / n_calibrage) * (num_boost_round_cible / rounds_calibrage)
     -- extrapolation lineaire (documentee comme approximation : XGBoost hist
     n'est pas rigoureusement lineaire en n, mais c'est une estimation raisonnable
     et rapide a produire, on ne fait PAS un second entrainement complet juste
     pour mesurer).
  3. Decision : si temps_estime_plein <= budget * marge_de_securite (defaut 0.85,
     config `training.budget_safety_margin`), on entraine sur le TRAIN COMPLET.
     Sinon on sous-echantillonne le train (meme methode stratifiee, seed=42)
     jusqu'a une taille visant a repasser sous le budget avec la meme marge,
     bornee par `training.min_rows_after_sampling` (defaut 500 000) en bas et la
     taille totale du train en haut.
  4. Entrainement REEL (un seul, sur le dataset choisi a l'etape 3), chronometre
     pour de vrai -- c'est ce temps reel qui est consigne dans
     models/training_manifest.json, pas l'estimation.

Le sous-echantillon dynamique (s'il a lieu) est stratifie par label (isFraud) --
preserve le taux de fraude du train complet malgre le tres fort desequilibre.

`scale_pos_weight` est recalcule sur les donnees REELLEMENT utilisees pour
l'entrainement final (train complet ou sous-echantillon), jamais sur le train
complet si un sous-echantillonnage a eu lieu.
"""

from __future__ import annotations

import os
import time

import numpy as np
import xgboost as xgb

RANDOM_SEED = 42


def _stratified_sample_indices(y: np.ndarray, n_target: int, seed: int = RANDOM_SEED) -> np.ndarray:
    """Sous-echantillon stratifie par label, reproductible (seed fixe). Preserve
    le taux de positifs du tableau d'origine (a l'arrondi pres)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_target = min(n_target, len(y))

    frac = n_target / len(y)
    n_pos = min(len(pos_idx), max(1, round(len(pos_idx) * frac)))
    n_neg = min(len(neg_idx), n_target - n_pos)

    sel_pos = rng.choice(pos_idx, size=n_pos, replace=False) if n_pos else np.array([], dtype=np.int64)
    sel_neg = rng.choice(neg_idx, size=n_neg, replace=False) if n_neg else np.array([], dtype=np.int64)
    idx = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(idx)
    return idx


def _base_params(config: dict) -> dict:
    xgb_cfg = config["model"]["training"]["xgboost"]
    return {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "max_depth": xgb_cfg["max_depth"],
        "eta": xgb_cfg["eta"],
        "subsample": xgb_cfg["subsample"],
        "colsample_bytree": xgb_cfg["colsample_bytree"],
        "min_child_weight": xgb_cfg["min_child_weight"],
        "seed": RANDOM_SEED,
        "nthread": os.cpu_count() or 4,
    }


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_columns: list[str],
    config: dict,
) -> tuple[xgb.Booster, dict]:
    train_cfg = config["model"]["training"]
    xgb_cfg = train_cfg["xgboost"]
    budget_seconds = train_cfg["time_budget_seconds"]
    min_rows_after_sampling = train_cfg["min_rows_after_sampling"]
    safety_margin = train_cfg["budget_safety_margin"]
    calibration_rows_cfg = train_cfg["calibration_rows"]
    calibration_rounds = train_cfg["calibration_rounds"]
    num_boost_round = xgb_cfg["num_boost_round"]
    early_stopping_rounds = xgb_cfg["early_stopping_rounds"]

    n_train_full = len(y_train)
    base_params = _base_params(config)

    # --- 1. Calibrage : mesure reelle sur un petit sous-echantillon ---
    calib_n = min(calibration_rows_cfg, n_train_full)
    calib_idx = _stratified_sample_indices(y_train, calib_n, seed=RANDOM_SEED)
    calib_rounds = min(calibration_rounds, num_boost_round)

    calib_params = dict(base_params)
    calib_pos = int(y_train[calib_idx].sum())
    calib_neg = len(calib_idx) - calib_pos
    calib_params["scale_pos_weight"] = calib_neg / max(1, calib_pos)

    d_calib = xgb.DMatrix(X_train[calib_idx], label=y_train[calib_idx])
    t0 = time.perf_counter()
    xgb.train(calib_params, d_calib, num_boost_round=calib_rounds, verbose_eval=False)
    calibration_seconds = time.perf_counter() - t0
    del d_calib

    seconds_per_row_per_round = calibration_seconds / (calib_n * calib_rounds)
    estimated_full_seconds = seconds_per_row_per_round * n_train_full * num_boost_round

    # --- 2-3. Decision : dataset complet ou sous-echantillonnage dynamique ---
    budget_target = budget_seconds * safety_margin
    if estimated_full_seconds <= budget_target:
        sampling_triggered = False
        train_rows_used = n_train_full
        train_idx = np.arange(n_train_full)
        sampling_reason = (
            f"Temps estime pour le train complet ({estimated_full_seconds:.1f}s) sous le budget cible "
            f"({budget_target:.1f}s = {budget_seconds}s * marge {safety_margin}) -- dataset complet utilise."
        )
    else:
        sampling_triggered = True
        target_rows = int(budget_target / (seconds_per_row_per_round * num_boost_round))
        train_rows_used = max(min_rows_after_sampling, min(target_rows, n_train_full))
        train_idx = _stratified_sample_indices(y_train, train_rows_used, seed=RANDOM_SEED)
        sampling_reason = (
            f"Temps estime pour le train complet ({estimated_full_seconds:.1f}s) depasse le budget cible "
            f"({budget_target:.1f}s = {budget_seconds}s * marge {safety_margin}) -- sous-echantillonnage "
            f"stratifie (seed={RANDOM_SEED}) a {train_rows_used} lignes "
            f"(borne min_rows_after_sampling={min_rows_after_sampling})."
        )

    X_used = X_train[train_idx]
    y_used = y_train[train_idx]

    # --- 4. Entrainement REEL, chronometre ---
    final_params = dict(base_params)
    n_pos = int(y_used.sum())
    n_neg = len(y_used) - n_pos
    scale_pos_weight = n_neg / max(1, n_pos)
    final_params["scale_pos_weight"] = scale_pos_weight

    d_train = xgb.DMatrix(X_used, label=y_used, feature_names=feature_columns)
    d_val = xgb.DMatrix(X_val, label=y_val, feature_names=feature_columns)

    t0 = time.perf_counter()
    booster = xgb.train(
        final_params,
        d_train,
        num_boost_round=num_boost_round,
        evals=[(d_train, "train"), (d_val, "validation")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=False,
    )
    real_train_seconds = time.perf_counter() - t0

    best_iteration = int(getattr(booster, "best_iteration", num_boost_round - 1))
    best_score = float(getattr(booster, "best_score", float("nan")))

    manifest = {
        "model_type": "xgboost",
        "random_seed": RANDOM_SEED,
        "hyperparameters": {**final_params, "num_boost_round": num_boost_round, "early_stopping_rounds": early_stopping_rounds},
        "best_iteration": best_iteration,
        "best_validation_aucpr": best_score,
        "dynamic_sizing": {
            "time_budget_seconds": budget_seconds,
            "budget_safety_margin": safety_margin,
            "budget_target_seconds": budget_target,
            "calibration_rows": calib_n,
            "calibration_rounds": calib_rounds,
            "calibration_seconds": calibration_seconds,
            "seconds_per_row_per_round_estimated": seconds_per_row_per_round,
            "estimated_full_train_seconds": estimated_full_seconds,
            "sampling_triggered": sampling_triggered,
            "total_rows_available": n_train_full,
            "train_rows_used": train_rows_used,
            "train_fraud_rows_used": n_pos,
            "reason": sampling_reason,
        },
        "real_train_seconds": real_train_seconds,
        "train_rows_used": len(y_used),
        "train_fraud_rows_used": n_pos,
    }
    return booster, manifest
