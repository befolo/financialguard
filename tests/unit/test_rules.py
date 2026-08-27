"""Tests unitaires pragmatiques pour financialguard.contracts.rules.

Ne vise pas l'exhaustivite : couvre la tolerance de solde par type
(CASH_IN vs les autres), le rejet DOMAIN_001 (montant nul/negatif/infini),
le rejet DOMAIN_002 (type inconnu) et la stabilite de l'empreinte
(transaction_fingerprint) pour des valeurs identiques.
"""

from __future__ import annotations

import polars as pl
import pytest

from financialguard.contracts.rules import add_transaction_fingerprint, evaluate_rules

QUALITY_CONFIG = {
    "quality": {
        "absolute_balance_tolerance": 0.01,
        "relative_balance_tolerance": 1.0e-9,
        "reject_on_unknown_type": True,
        "duplicate_strategy": "keep_first",
        "known_types": ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
    }
}


def _base_row(**overrides) -> dict:
    row = {
        "step": 1,
        "type": "PAYMENT",
        "amount": 100.0,
        "nameOrig": "C1",
        "oldbalanceOrg": 1000.0,
        "newbalanceOrig": 900.0,
        "nameDest": "M1",
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "isFraud": 0,
        "isFlaggedFraud": 0,
    }
    row.update(overrides)
    return row


def _evaluate(rows: list[dict]) -> pl.DataFrame:
    df = pl.DataFrame(rows)
    return evaluate_rules(df, QUALITY_CONFIG)


class TestBalanceToleranceByType:
    def test_cash_in_increases_origin_balance(self):
        # CASH_IN : le compte origine RECOIT le montant (oldbalance + amount).
        row = _base_row(type="CASH_IN", oldbalanceOrg=1000.0, amount=100.0, newbalanceOrig=1100.0)
        result = _evaluate([row])
        assert result["dq_balance_001_ok"][0] is True

    def test_non_cash_in_decreases_origin_balance(self):
        # Types autres que CASH_IN : le compte origine PAIE le montant (oldbalance - amount).
        row = _base_row(type="PAYMENT", oldbalanceOrg=1000.0, amount=100.0, newbalanceOrig=900.0)
        result = _evaluate([row])
        assert result["dq_balance_001_ok"][0] is True

    def test_cash_in_wrong_direction_fails(self):
        # Meme delta que le cas non-CASH_IN mais applique a un CASH_IN : doit echouer,
        # car la formule attendue est inversee selon le type.
        row = _base_row(type="CASH_IN", oldbalanceOrg=1000.0, amount=100.0, newbalanceOrig=900.0)
        result = _evaluate([row])
        assert result["dq_balance_001_ok"][0] is False

    def test_within_absolute_tolerance_passes(self):
        row = _base_row(type="PAYMENT", oldbalanceOrg=1000.0, amount=100.0, newbalanceOrig=900.005)
        result = _evaluate([row])
        assert result["dq_balance_001_ok"][0] is True

    def test_outside_tolerance_fails(self):
        row = _base_row(type="PAYMENT", oldbalanceOrg=1000.0, amount=100.0, newbalanceOrig=899.0)
        result = _evaluate([row])
        assert result["dq_balance_001_ok"][0] is False


class TestDomain001AmountValidity:
    @pytest.mark.parametrize("amount", [0.0, -50.0, float("inf"), float("nan")])
    def test_invalid_amount_rejected(self, amount):
        row = _base_row(amount=amount)
        result = _evaluate([row])
        assert result["dq_domain_001_ok"][0] is False

    def test_positive_finite_amount_accepted(self):
        row = _base_row(amount=100.0)
        result = _evaluate([row])
        assert result["dq_domain_001_ok"][0] is True


class TestDomain002UnknownType:
    def test_unknown_type_rejected(self):
        row = _base_row(type="ANOTHER_TYPE")
        result = _evaluate([row])
        assert result["dq_domain_002_ok"][0] is False

    @pytest.mark.parametrize("known_type", ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"])
    def test_known_type_accepted(self, known_type):
        row = _base_row(type=known_type)
        result = _evaluate([row])
        assert result["dq_domain_002_ok"][0] is True


class TestFingerprintStability:
    def test_identical_rows_produce_identical_fingerprint(self):
        row = _base_row()
        df = pl.DataFrame([row, row])
        result = add_transaction_fingerprint(df)
        fingerprints = result["transaction_fingerprint"].to_list()
        assert fingerprints[0] == fingerprints[1]
        assert len(fingerprints[0]) == 64  # SHA-256 hex digest

    def test_different_rows_produce_different_fingerprint(self):
        row_a = _base_row(amount=100.0)
        row_b = _base_row(amount=200.0)
        df = pl.DataFrame([row_a, row_b])
        result = add_transaction_fingerprint(df)
        fingerprints = result["transaction_fingerprint"].to_list()
        assert fingerprints[0] != fingerprints[1]

    def test_fingerprint_deterministic_across_calls(self):
        row = _base_row()
        df1 = pl.DataFrame([row])
        df2 = pl.DataFrame([row])
        fp1 = add_transaction_fingerprint(df1)["transaction_fingerprint"][0]
        fp2 = add_transaction_fingerprint(df2)["transaction_fingerprint"][0]
        assert fp1 == fp2
