"""Metriques finales sur le TEST verrouille, seuil fige (etape modelisation, point 6).

Le seuil utilise ici est celui choisi par `threshold.select_threshold` sur
VALIDATION (point 5) -- il n'est ni recalcule, ni ajuste a partir du test.

Metriques calculees pour chaque modele (baseline et XGBoost), sur les memes
donnees de test :
  - PR-AUC (average_precision_score) et ROC-AUC : independantes du seuil.
  - precision@K (K = configs/base.yaml model.precision_at_k, defaut 100) :
    precision parmi les K transactions au score le plus eleve.
  - Brier score : calibration des probabilites.
  - recall / precision / matrice de confusion / cout total : AU seuil fige.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)


def precision_at_k(y_true: np.ndarray, y_proba: np.ndarray, k: int) -> float:
    k = min(k, len(y_true))
    if k <= 0:
        return 0.0
    top_k_idx = np.argsort(-y_proba, kind="stable")[:k]
    return float(np.asarray(y_true)[top_k_idx].sum() / k)


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    k: int,
    cost_missed_fraud: float,
    cost_investigation: float,
) -> dict:
    y_true = np.asarray(y_true).astype(np.int64)
    y_proba = np.asarray(y_proba).astype(np.float64)
    y_pred = (y_proba >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    cost_total = float(cost_missed_fraud * fn + cost_investigation * fp)

    n_pos = int(y_true.sum())
    pr_auc = float(average_precision_score(y_true, y_proba)) if n_pos > 0 and n_pos < len(y_true) else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_proba)) if n_pos > 0 and n_pos < len(y_true) else float("nan")
    brier = float(brier_score_loss(y_true, y_proba))

    return {
        "threshold": float(threshold),
        "n_rows": len(y_true),
        "n_fraud": n_pos,
        "average_precision_pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier,
        f"precision_at_k{k}": precision_at_k(y_true, y_proba, k),
        "precision": precision,
        "recall": recall,
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "cost_total": cost_total,
        "cost_missed_fraud": cost_missed_fraud,
        "cost_investigation": cost_investigation,
    }
