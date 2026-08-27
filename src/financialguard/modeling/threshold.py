"""Choix du seuil de decision par minimisation d'un cout metier, sur VALIDATION
uniquement (etape modelisation, point 5). Le test n'est JAMAIS utilise ici.

cout(seuil) = cout_fraude_manquee * FN(seuil) + cout_investigation * FP(seuil)

Couts par defaut (configurables, configs/base.yaml model.costs) : 1.0 pour une
fraude manquee, 0.05 pour investiguer un faux positif -- documentes dans
configs/base.yaml.

Algorithme (exact, pas d'echantillonnage de seuils) : on trie les scores predits
par ordre decroissant ; le k-ieme seuil possible correspond a "signaler les k
scores les plus eleves". Les cumuls de vrais/faux positifs a chaque k se calculent
en O(n) par sommes cumulees apres le tri (O(n log n)) -- on evalue ainsi le cout a
TOUS les points de fonctionnement atteignables, sans grille arbitraire, meme sur
des segments de validation de plusieurs centaines de milliers de lignes.
"""

from __future__ import annotations

import numpy as np


def select_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_missed_fraud: float,
    cost_investigation: float,
    curve_sample_points: int = 200,
) -> dict:
    y_true = np.asarray(y_true).astype(np.int64)
    y_proba = np.asarray(y_proba).astype(np.float64)
    n = len(y_true)

    order = np.argsort(-y_proba, kind="stable")
    y_sorted = y_true[order]
    proba_sorted = y_proba[order]

    total_pos = int(y_sorted.sum())
    cum_tp = np.cumsum(y_sorted)
    cum_fp = np.cumsum(1 - y_sorted)

    # k = nombre de transactions signalees (top-k scores) ; k = 0..n
    tp = np.concatenate(([0], cum_tp))
    fp = np.concatenate(([0], cum_fp))
    fn = total_pos - tp
    cost = cost_missed_fraud * fn + cost_investigation * fp

    best_k = int(np.argmin(cost))

    if best_k == 0:
        threshold = 1.0
    elif best_k == n:
        threshold = 0.0
    else:
        threshold = float((proba_sorted[best_k - 1] + proba_sorted[best_k]) / 2.0)

    tn = n - total_pos - int(fp[best_k])
    precision = float(tp[best_k] / (tp[best_k] + fp[best_k])) if (tp[best_k] + fp[best_k]) > 0 else 0.0
    recall = float(tp[best_k] / total_pos) if total_pos > 0 else 0.0

    # Echantillon de la courbe de cout pour affichage (pas les n+1 points bruts) :
    # points repartis uniformement en k, plus le point optimal garanti present.
    sample_k = np.unique(
        np.clip(
            np.concatenate(
                [
                    np.linspace(0, n, min(curve_sample_points, n + 1), dtype=np.int64),
                    [best_k],
                ]
            ),
            0,
            n,
        )
    )
    sample_k.sort()
    cost_curve = [
        {
            "k_flagged": int(k),
            "threshold": float(proba_sorted[k - 1]) if k > 0 else 1.0,
            "fp": int(fp[k]),
            "fn": int(fn[k]),
            "cost": float(cost[k]),
        }
        for k in sample_k
    ]

    return {
        "cost_missed_fraud": cost_missed_fraud,
        "cost_investigation": cost_investigation,
        "search_method": (
            "cout exact a chaque point de fonctionnement atteignable (tri des scores + sommes "
            "cumulees), pas une grille de seuils echantillonnee"
        ),
        "n_validation_rows": n,
        "n_validation_fraud": total_pos,
        "selected_threshold": threshold,
        "selected_k_flagged": best_k,
        "cost_at_threshold": float(cost[best_k]),
        "confusion_at_threshold": {
            "tp": int(tp[best_k]),
            "fp": int(fp[best_k]),
            "fn": int(fn[best_k]),
            "tn": int(tn),
        },
        "precision_at_threshold": precision,
        "recall_at_threshold": recall,
        "cost_curve_sample": cost_curve,
    }
