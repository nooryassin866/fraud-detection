"""Checks that the input files are complete and consistent before scoring.

If these fail, the risk report can't be trusted regardless of the scoring logic.
"""

import pytest

from analyze_fraud import load_inputs


SCORING_FIELDS = [
    "device_risk_score",
    "is_international",
    "amount_usd",
    "velocity_24h",
    "failed_logins_24h",
]


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


def test_ids_are_unique(inputs):
    accounts, transactions, chargebacks = inputs
    assert accounts["account_id"].is_unique
    assert transactions["transaction_id"].is_unique
    assert chargebacks["transaction_id"].is_unique


def test_every_transaction_has_a_known_account(inputs):
    accounts, transactions, _ = inputs
    unknown = set(transactions["account_id"]) - set(accounts["account_id"])
    assert not unknown, f"Transactions for unknown accounts: {sorted(unknown)}"


def test_every_chargeback_matches_a_transaction(inputs):
    _, transactions, chargebacks = inputs
    orphans = set(chargebacks["transaction_id"]) - set(transactions["transaction_id"])
    assert not orphans, f"Chargebacks with no transaction: {sorted(orphans)}"


def test_scoring_fields_have_no_blanks(inputs):
    accounts, transactions, _ = inputs
    assert transactions[SCORING_FIELDS].notna().all().all()
    assert accounts["prior_chargebacks"].notna().all()


def test_values_are_in_valid_ranges(inputs):
    accounts, transactions, chargebacks = inputs
    assert transactions["device_risk_score"].between(0, 100).all()
    assert transactions["is_international"].isin([0, 1]).all()
    assert (transactions["amount_usd"] >= 0).all()
    assert (transactions["velocity_24h"] >= 0).all()
    assert (transactions["failed_logins_24h"] >= 0).all()
    assert (accounts["prior_chargebacks"] >= 0).all()
    assert (chargebacks["loss_amount_usd"] > 0).all()


def test_chargeback_flag_matches_chargeback_file(inputs):
    _, transactions, chargebacks = inputs
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(chargebacks["transaction_id"])
