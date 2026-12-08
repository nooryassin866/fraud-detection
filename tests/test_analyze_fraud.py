"""Tests for the scoring pipeline and the business risk summary."""

import pandas as pd
import pytest

from analyze_fraud import load_inputs, score_transactions, summarize_results


# ---------------------------------------------------------------------------
# Summary logic on small, hand-checkable data
# ---------------------------------------------------------------------------

@pytest.fixture
def scored():
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5],
            "amount_usd": [100.0, 200.0, 300.0, 1000.0, 50.0],
            "risk_label": ["low", "low", "medium", "high", "high"],
        }
    )


def summary_row(summary, label):
    return summary.set_index("risk_label").loc[label]


def test_summary_counts_and_amounts(scored):
    chargebacks = pd.DataFrame({"transaction_id": [4]})
    summary = summarize_results(scored, chargebacks)

    low = summary_row(summary, "low")
    assert low["transactions"] == 2
    assert low["total_amount_usd"] == pytest.approx(300.0)
    assert low["avg_amount_usd"] == pytest.approx(150.0)


def test_summary_counts_chargebacks_per_label(scored):
    chargebacks = pd.DataFrame({"transaction_id": [2, 4, 5]})
    summary = summarize_results(scored, chargebacks)

    assert summary_row(summary, "low")["chargebacks"] == 1
    assert summary_row(summary, "medium")["chargebacks"] == 0
    assert summary_row(summary, "high")["chargebacks"] == 2
    assert summary_row(summary, "high")["chargeback_rate"] == pytest.approx(1.0)
    assert summary_row(summary, "low")["chargeback_rate"] == pytest.approx(0.5)


def test_summary_ignores_chargebacks_for_unknown_transactions(scored):
    chargebacks = pd.DataFrame({"transaction_id": [4, 999]})
    summary = summarize_results(scored, chargebacks)
    assert summary["chargebacks"].sum() == 1


def test_summary_with_no_chargebacks(scored):
    chargebacks = pd.DataFrame({"transaction_id": pd.Series([], dtype=int)})
    summary = summarize_results(scored, chargebacks)
    assert summary["chargebacks"].sum() == 0
    assert (summary["chargeback_rate"] == 0).all()


def test_summary_totals_match_input(scored):
    chargebacks = pd.DataFrame({"transaction_id": [1, 4]})
    summary = summarize_results(scored, chargebacks)
    assert summary["transactions"].sum() == len(scored)
    assert summary["total_amount_usd"].sum() == pytest.approx(scored["amount_usd"].sum())


def test_summary_extra_chargeback_columns_do_not_break_it(scored):
    chargebacks = pd.DataFrame(
        {"transaction_id": [4], "loss_amount_usd": [1000.0], "chargeback_reason": ["fraud_claim"]}
    )
    summary = summarize_results(scored, chargebacks)
    assert summary["chargebacks"].sum() == 1


# ---------------------------------------------------------------------------
# End-to-end on the real NimbusPay data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_data():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    return transactions, chargebacks, scored


def test_every_transaction_gets_a_valid_score_and_label(real_data):
    transactions, _, scored = real_data
    assert len(scored) == len(transactions)
    assert scored["risk_score"].between(0, 100).all()
    assert scored["risk_label"].isin({"low", "medium", "high"}).all()


def test_real_summary_reconciles_to_source_data(real_data):
    transactions, chargebacks, scored = real_data
    summary = summarize_results(scored, chargebacks)
    assert summary["transactions"].sum() == len(transactions)
    assert summary["chargebacks"].sum() == len(chargebacks)


def test_known_fraud_is_flagged_medium_or_high(real_data):
    # Business expectation: confirmed fraud should not sit in the "low" bucket.
    _, chargebacks, scored = real_data
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    missed = fraud.loc[fraud["risk_label"] == "low", "transaction_id"].tolist()
    assert not missed, f"Confirmed fraud labelled low risk: {missed}"


def test_fraud_scores_higher_than_legitimate_on_average(real_data):
    _, chargebacks, scored = real_data
    is_fraud = scored["transaction_id"].isin(chargebacks["transaction_id"])
    assert scored.loc[is_fraud, "risk_score"].mean() > scored.loc[~is_fraud, "risk_score"].mean()
