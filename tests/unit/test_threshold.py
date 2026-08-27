"""Tests unitaires pragmatiques pour financialguard.modeling.threshold.

Propriete verifiee : augmenter le seuil de decision ne peut jamais augmenter
le nombre d'alertes emises (le seuil est applique via `y_proba >= threshold`,
cf. financialguard.modeling.evaluate.evaluate_at_threshold), sur un petit
echantillon synthetique. On verifie aussi que select_threshold retourne un
seuil coherent avec cette meme convention et que le cout est bien minimal
au point choisi parmi les points echantillonnes de la courbe.
"""

from __future__ import annotations

import numpy as np
import pytest

from financialguard.modeling.threshold import select_threshold


def _alert_count(y_proba: np.ndarray, threshold: float) -> int:
    # Meme convention que financialguard.modeling.evaluate.evaluate_at_threshold.
    return int((y_proba >= threshold).sum())


@pytest.fixture
def synthetic_sample():
    rng = np.random.default_rng(42)
    n = 500
    y_proba = rng.random(n)
    y_true = (rng.random(n) < 0.05).astype(int)
    return y_true, y_proba


class TestMonotoneAlertCount:
    def test_increasing_threshold_never_increases_alerts(self, synthetic_sample):
        _, y_proba = synthetic_sample
        thresholds = np.linspace(0.0, 1.0, 21)
        alert_counts = [_alert_count(y_proba, t) for t in thresholds]
        for i in range(len(alert_counts) - 1):
            assert alert_counts[i] >= alert_counts[i + 1]

    def test_threshold_zero_flags_everything(self, synthetic_sample):
        _, y_proba = synthetic_sample
        assert _alert_count(y_proba, 0.0) == len(y_proba)

    def test_threshold_above_one_flags_nothing(self, synthetic_sample):
        _, y_proba = synthetic_sample
        assert _alert_count(y_proba, 1.0 + 1e-9) == 0

    def test_cost_curve_sample_k_flagged_is_non_decreasing(self, synthetic_sample):
        # Le cost_curve_sample de select_threshold est indexe par k_flagged
        # (nombre de transactions signalees) : plus k croit (seuil qui descend),
        # plus fn diminue et plus fp augmente -- jamais l'inverse.
        y_true, y_proba = synthetic_sample
        result = select_threshold(y_true, y_proba, cost_missed_fraud=1.0, cost_investigation=0.05)
        curve = result["cost_curve_sample"]
        ks = [point["k_flagged"] for point in curve]
        assert ks == sorted(ks)
        fns = [point["fn"] for point in curve]
        fps = [point["fp"] for point in curve]
        for i in range(len(curve) - 1):
            assert fns[i] >= fns[i + 1]
            assert fps[i] <= fps[i + 1]


class TestSelectThresholdConsistency:
    def test_selected_threshold_alert_count_matches_selected_k(self, synthetic_sample):
        y_true, y_proba = synthetic_sample
        result = select_threshold(y_true, y_proba, cost_missed_fraud=1.0, cost_investigation=0.05)
        threshold = result["selected_threshold"]
        k = result["selected_k_flagged"]
        assert _alert_count(y_proba, threshold) == k

    def test_selected_cost_is_minimal_among_sampled_points(self, synthetic_sample):
        y_true, y_proba = synthetic_sample
        result = select_threshold(y_true, y_proba, cost_missed_fraud=1.0, cost_investigation=0.05)
        best_cost = result["cost_at_threshold"]
        sampled_costs = [point["cost"] for point in result["cost_curve_sample"]]
        assert best_cost <= min(sampled_costs) + 1e-9

    def test_no_positives_selects_no_alerts(self):
        y_true = np.zeros(50, dtype=int)
        y_proba = np.random.default_rng(0).random(50)
        result = select_threshold(y_true, y_proba, cost_missed_fraud=1.0, cost_investigation=0.05)
        # Sans fraude a rattraper, investiguer coute toujours plus que 0 -> aucune alerte.
        assert result["selected_k_flagged"] == 0
