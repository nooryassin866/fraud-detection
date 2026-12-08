"""Tests for the transaction risk score and risk labels.

These tests describe how the business expects scoring to behave:
every red flag (risky device, international, large amount, high velocity,
failed logins, prior chargebacks) should push the score UP, never down.
"""

import pytest

from risk_rules import label_risk, score_transaction


def clean_tx(**overrides):
    """A low-risk baseline transaction. Override one field to test one signal."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50.0,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


# ---------------------------------------------------------------------------
# Risk labels
# ---------------------------------------------------------------------------

def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "low"),
        (29, "low"),
        (30, "medium"),
        (59, "medium"),
        (60, "high"),
        (100, "high"),
    ],
)
def test_label_risk_boundaries(score, expected):
    assert label_risk(score) == expected


# ---------------------------------------------------------------------------
# Baseline and bounds
# ---------------------------------------------------------------------------

def test_clean_transaction_scores_zero_and_is_low_risk():
    score = score_transaction(clean_tx())
    assert score == 0
    assert label_risk(score) == "low"


def test_score_is_an_integer():
    assert isinstance(score_transaction(clean_tx()), int)


def test_extra_fields_are_ignored():
    # The pipeline passes whole rows (customer name, country, etc.).
    tx = clean_tx(customer_name="Test", country="US", chargeback_within_60d=1)
    assert score_transaction(tx) == score_transaction(clean_tx())


@pytest.mark.parametrize(
    "tx",
    [
        clean_tx(),
        clean_tx(
            device_risk_score=99,
            is_international=1,
            amount_usd=50_000,
            velocity_24h=50,
            failed_logins_24h=50,
            prior_chargebacks=10,
        ),
        clean_tx(device_risk_score=0, amount_usd=0, velocity_24h=0),
    ],
)
def test_score_stays_between_0_and_100(tx):
    assert 0 <= score_transaction(tx) <= 100


# ---------------------------------------------------------------------------
# Each red flag must raise risk (and never lower it as it gets worse)
# ---------------------------------------------------------------------------

SIGNAL_LADDERS = {
    # field: values from safest to riskiest, crossing every threshold
    "device_risk_score": [0, 39, 40, 69, 70, 100],
    "is_international": [0, 1],
    "amount_usd": [0, 499.99, 500, 999.99, 1000, 5000],
    "velocity_24h": [0, 2, 3, 5, 6, 20],
    "failed_logins_24h": [0, 1, 2, 4, 5, 20],
    "prior_chargebacks": [0, 1, 2, 5],
}


@pytest.mark.parametrize("field", SIGNAL_LADDERS)
def test_worse_signal_never_lowers_score(field):
    scores = [score_transaction(clean_tx(**{field: v})) for v in SIGNAL_LADDERS[field]]
    assert scores == sorted(scores), f"{field} lowers risk as it gets worse: {scores}"


@pytest.mark.parametrize("field", SIGNAL_LADDERS)
def test_riskiest_signal_value_adds_risk(field):
    riskiest = SIGNAL_LADDERS[field][-1]
    assert score_transaction(clean_tx(**{field: riskiest})) > score_transaction(clean_tx())


def test_high_risk_device_scores_higher_than_medium_risk_device():
    assert score_transaction(clean_tx(device_risk_score=80)) > score_transaction(
        clean_tx(device_risk_score=45)
    )


def test_international_adds_risk():
    assert score_transaction(clean_tx(is_international=1)) > score_transaction(clean_tx())


def test_large_amount_adds_risk():
    tx = clean_tx(amount_usd=1200)
    assert score_transaction(tx) >= 25


@pytest.mark.parametrize(
    "amount, expected",
    [(499.99, 0), (500, 10), (999.99, 10), (1000, 25)],
)
def test_amount_thresholds(amount, expected):
    assert score_transaction(clean_tx(amount_usd=amount)) == expected


def test_high_velocity_scores_higher_than_moderate_velocity():
    assert score_transaction(clean_tx(velocity_24h=8)) > score_transaction(
        clean_tx(velocity_24h=4)
    )


@pytest.mark.parametrize(
    "failed_logins, expected",
    [(1, 0), (2, 10), (4, 10), (5, 20)],
)
def test_failed_login_thresholds(failed_logins, expected):
    assert score_transaction(clean_tx(failed_logins_24h=failed_logins)) == expected


def test_prior_chargebacks_add_risk():
    assert score_transaction(clean_tx(prior_chargebacks=1)) > score_transaction(clean_tx())
    assert score_transaction(clean_tx(prior_chargebacks=2)) > score_transaction(
        clean_tx(prior_chargebacks=1)
    )


# ---------------------------------------------------------------------------
# Realistic profiles
# ---------------------------------------------------------------------------

def test_classic_fraud_profile_is_high_risk():
    # Mirrors transaction 50011: risky device, foreign, large, rapid-fire,
    # many failed logins -- confirmed as a $1,400 chargeback.
    tx = clean_tx(
        device_risk_score=85,
        is_international=1,
        amount_usd=1400,
        velocity_24h=8,
        failed_logins_24h=7,
        prior_chargebacks=1,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_account_takeover_profile_is_at_least_medium_risk():
    # Small purchase, but risky device + burst of activity + failed logins.
    tx = clean_tx(device_risk_score=75, velocity_24h=7, failed_logins_24h=6)
    assert label_risk(score_transaction(tx)) in {"medium", "high"}


def test_ordinary_domestic_purchase_is_low_risk():
    tx = clean_tx(device_risk_score=15, amount_usd=120, velocity_24h=1)
    assert label_risk(score_transaction(tx)) == "low"
