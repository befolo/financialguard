"""Regression logistique ponderee -- modele de reference (etape modelisation, point 3).

Ponderation : `class_weight="balanced"` (scikit-learn) plutot qu'une ponderation
manuelle -- equivalent a n_samples / (n_classes * bincount(y)), calcule
automatiquement sur le train effectivement utilise, evite un hyperparametre en
dur qui deviendrait faux si le taux de fraude change.

Standardisation : `StandardScaler` ajuste sur le TRAIN uniquement (la regression
logistique est sensible a l'echelle, contrairement a XGBoost) puis applique tel
quel a validation/test.

Aucune contrainte de budget de temps n'est demandee pour ce modele (contrairement
a XGBoost, point 4) : entrainement sur le train complet du split temporel.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
MAX_ITER = 1000


def train_baseline(X_train: np.ndarray, y_train: np.ndarray) -> tuple[StandardScaler, LogisticRegression, dict]:
    t0 = time.perf_counter()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=MAX_ITER,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_scaled, y_train)

    train_seconds = time.perf_counter() - t0

    info = {
        "model_type": "logistic_regression",
        "class_weight": "balanced",
        "max_iter": MAX_ITER,
        "converged_n_iter": int(np.max(model.n_iter_)),
        "random_seed": RANDOM_SEED,
        "train_rows": len(y_train),
        "train_fraud_rows": int(y_train.sum()),
        "train_seconds": train_seconds,
    }
    return scaler, model, info


def predict_proba(scaler: StandardScaler, model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(scaler.transform(X))[:, 1]
