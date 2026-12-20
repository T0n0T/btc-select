"""Matched random controls preserve the alert sampling structure."""

import numpy as np
import pandas as pd

from btc_select.price_action_research import _bounded, _rank, matched_random, summarize


def _scored():
    # Every row is an actual closed-4h opportunity, with two separate legs per fold.
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01 03:45", periods=8, freq="4h", tz="UTC"),
        "fold": [0] * 4 + [1] * 4,
        "trend": "up", "alert_eligible_B": True,
        "leg_B": [1, 1, 2, 2, 3, 3, 4, 4],
        "enter_long": [1, 0, 0, 0, 0, 0, 0, 0],
        "prob_B": 0.9, "ret_B": [0.01] * 4 + [-0.02] * 4, "label_B": 1.0,
    })


def test_random_matches_quarter_counts_and_is_seeded():
    frame = _scored()
    summary = {"count": 2, "mean": -0.005, "folds": [
        {"fold": 0, "count": 1, "mean": 0.01}, {"fold": 1, "count": 1, "mean": -0.02},
    ]}
    result = matched_random(frame, "B", summary, draws=100, seed=7)
    repeat = matched_random(frame, "B", summary, draws=100, seed=7)
    assert result["status"] == "matched"
    assert result["median"] == -0.005
    np.testing.assert_array_equal(result["interval_95"], [-0.005, -0.005])
    np.testing.assert_array_equal(result["quarter_block_mean_interval_95"], repeat["quarter_block_mean_interval_95"])


def test_random_never_reuses_one_trend_leg_across_quarters():
    frame = _scored().assign(leg_B=1)
    summary = {"count": 2, "mean": 0.0, "folds": [
        {"fold": 0, "count": 1, "mean": 0.0}, {"fold": 1, "count": 1, "mean": 0.0},
    ]}
    result = matched_random(frame, "B", summary, draws=100, seed=7)
    assert result["status"] == "insufficient_matched_legs"


def test_no_alerts_are_not_assigned_zero_return_or_a_pass():
    result = summarize(_scored().assign(prob_B=np.nan), "B", 0.35)
    assert result["count"] == 0 and result["mean"] is None
    assert result["excess"] is None and result["active_folds"] == 0
    assert matched_random(_scored(), "B", result, draws=100, seed=7)["status"] == "no_alerts"
    positive = {**result, "count": 30, "mean": 0.01, "excess": 0.005, "positive_folds": 2, "positive_excess_folds": 2}
    assert _rank(positive) > _rank(result)


def test_each_validation_slice_purges_its_own_future_outcomes():
    raw = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=400, freq="15min", tz="UTC"),
        "close": np.linspace(100, 104, 400), "atr_4h": 0.1,
        "trend": "up", "alert_eligible_B": True, "alert_eligible_S": False,
    })
    folds = [{"fold_index": i, "val_start": raw.date.iloc[a], "val_end": raw.date.iloc[b]} for i, (a, b) in enumerate(((0, 200), (200, 399)))]
    result = _bounded(raw, folds)
    for _, group in result.groupby("fold"):
        assert group.ret_B.iloc[-96:].isna().all()
        assert group.ret_B.iloc[:-96].notna().all()


def test_random_opportunities_follow_the_strategy_decision_period():
    from btc_select.price_action_research import _pool

    raw = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=400, freq="15min", tz="UTC"),
        "close": 100.0, "atr_4h": 1.0, "trend": "down",
        "alert_eligible_B": True, "alert_eligible_S": False,
    })
    folds = [{"fold_index": 0, "val_start": raw.date.iloc[0], "val_end": raw.date.iloc[-1]}]
    hourly = _pool(_bounded(raw, folds, opportunity_period="1h"), "B")
    four_hourly = _pool(_bounded(raw, folds, opportunity_period="4h"), "B")
    assert len(hourly) > len(four_hourly) * 3
