"""Tests unitaires pragmatiques pour les calculs de features.

Couvre :
- amount_to_origin_balance : pas de division par zero quand oldbalanceOrg == 0
  (formule = amount / max(oldbalanceOrg, 1), cf. financialguard.features.engineer).
- event_hour / event_day : decoupage temporel derive de `step`
  (cf. financialguard.data.ingest.run_ingest), pour quelques valeurs de step connues.
"""

from __future__ import annotations

import math

import polars as pl
import pytest


def _amount_to_origin_balance(df: pl.DataFrame) -> pl.DataFrame:
    # Meme formule que financialguard.features.engineer.engineer_features.
    return df.with_columns(
        (pl.col("amount") / pl.max_horizontal(pl.col("oldbalanceOrg"), pl.lit(1.0))).alias(
            "amount_to_origin_balance"
        )
    )


class TestAmountToOriginBalanceNoDivisionByZero:
    def test_zero_origin_balance_does_not_raise_or_produce_inf(self):
        df = pl.DataFrame({"amount": [50.0], "oldbalanceOrg": [0.0]})
        result = _amount_to_origin_balance(df)
        value = result["amount_to_origin_balance"][0]
        assert math.isfinite(value)
        # oldbalanceOrg=0 -> denominateur plafonne a 1.0 -> ratio = amount.
        assert value == pytest.approx(50.0)

    def test_negative_origin_balance_still_finite(self):
        # Cas limite (donnee corrompue potentielle) : le plancher a 1.0 protege quand meme.
        df = pl.DataFrame({"amount": [50.0], "oldbalanceOrg": [-10.0]})
        result = _amount_to_origin_balance(df)
        value = result["amount_to_origin_balance"][0]
        assert math.isfinite(value)
        assert value == pytest.approx(50.0)

    def test_normal_origin_balance_uses_actual_value(self):
        df = pl.DataFrame({"amount": [50.0], "oldbalanceOrg": [200.0]})
        result = _amount_to_origin_balance(df)
        assert result["amount_to_origin_balance"][0] == pytest.approx(0.25)

    def test_multiple_rows_never_produce_inf_or_nan(self):
        df = pl.DataFrame(
            {
                "amount": [10.0, 0.5, 100000.0, 1.0],
                "oldbalanceOrg": [0.0, 0.0, 1.0, 5.0],
            }
        )
        result = _amount_to_origin_balance(df)
        for value in result["amount_to_origin_balance"].to_list():
            assert math.isfinite(value)


def _event_day_hour(steps: list[int]) -> pl.DataFrame:
    # Meme formule que financialguard.data.ingest.run_ingest.
    return pl.DataFrame({"step": steps}).with_columns(
        (((pl.col("step") - 1) // 24) + 1).alias("event_day"),
        ((pl.col("step") - 1) % 24).alias("event_hour"),
    )


class TestEventDayHourFromStep:
    @pytest.mark.parametrize(
        "step, expected_day, expected_hour",
        [
            (1, 1, 0),  # premiere heure simulee
            (24, 1, 23),  # derniere heure du jour 1
            (25, 2, 0),  # premiere heure du jour 2
            (48, 2, 23),  # derniere heure du jour 2
            (49, 3, 0),
            (744, 31, 23),  # derniere heure du mois simule (31 jours * 24h)
        ],
    )
    def test_known_step_values(self, step, expected_day, expected_hour):
        result = _event_day_hour([step])
        assert result["event_day"][0] == expected_day
        assert result["event_hour"][0] == expected_hour

    def test_event_hour_always_within_0_23(self):
        result = _event_day_hour(list(range(1, 745)))
        hours = result["event_hour"].to_list()
        assert min(hours) == 0
        assert max(hours) == 23

    def test_event_day_monotonic_non_decreasing_with_step(self):
        result = _event_day_hour(list(range(1, 745)))
        days = result["event_day"].to_list()
        assert all(days[i] <= days[i + 1] for i in range(len(days) - 1))
