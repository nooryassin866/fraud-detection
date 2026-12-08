"""Tests for joining transactions to accounts and building model features."""

import pandas as pd
import pytest

from features import build_model_frame


@pytest.fixture
def accounts():
    return pd.DataFrame(
        {
            "account_id": [1, 2],
            "country": ["US", "GB"],
            "prior_chargebacks": [0, 2],
        }
    )


@pytest.fixture
def transactions():
    return pd.DataFrame(
        {
            "transaction_id": [10, 11, 12, 13],
            "account_id": [1, 1, 2, 2],
            "amount_usd": [999.99, 1000.0, 50.0, 2500.0],
            "failed_logins_24h": [0, 1, 2, 3],
        }
    )


def test_every_transaction_is_kept_exactly_once(transactions, accounts):
    df = build_model_frame(transactions, accounts)
    assert len(df) == len(transactions)
    assert df["transaction_id"].is_unique


def test_account_fields_are_attached(transactions, accounts):
    df = build_model_frame(transactions, accounts).set_index("transaction_id")
    assert df.loc[12, "prior_chargebacks"] == 2
    assert df.loc[10, "country"] == "US"


def test_transaction_with_unknown_account_is_kept(transactions, accounts):
    # A transaction must never silently disappear from the risk report.
    extra = pd.DataFrame(
        {"transaction_id": [99], "account_id": [404], "amount_usd": [10.0], "failed_logins_24h": [0]}
    )
    df = build_model_frame(pd.concat([transactions, extra]), accounts)
    assert 99 in set(df["transaction_id"])


def test_large_amount_flag_threshold(transactions, accounts):
    df = build_model_frame(transactions, accounts).set_index("transaction_id")
    assert df.loc[10, "is_large_amount"] == 0  # $999.99
    assert df.loc[11, "is_large_amount"] == 1  # $1,000.00
    assert df.loc[13, "is_large_amount"] == 1


def test_login_pressure_buckets(transactions, accounts):
    df = build_model_frame(transactions, accounts).set_index("transaction_id")
    assert df.loc[10, "login_pressure"] == "none"  # 0 failed logins
    assert df.loc[11, "login_pressure"] == "low"   # 1
    assert df.loc[12, "login_pressure"] == "low"   # 2
    assert df.loc[13, "login_pressure"] == "high"  # 3


def test_inputs_are_not_modified(transactions, accounts):
    before = transactions.copy()
    build_model_frame(transactions, accounts)
    pd.testing.assert_frame_equal(transactions, before)
