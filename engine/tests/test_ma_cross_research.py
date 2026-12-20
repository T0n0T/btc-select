"""Funding gaps, calendar attribution, pooling and comparison denominators."""

import numpy as np
import pandas as pd
import pytest

from btc_select.isolated_exit import IsolatedMarket, IsolatedRisk, TrendExit
from btc_select.ma_cross_research import FundingCoverageMarket, calendar_folds, crossing_pool, summarize


def market_inputs():
    date = pd.date_range("2025-01-01", periods=256, freq="15min", tz="UTC")
    frame = pd.DataFrame(dict(date=date, open=100., high=104., low=96., close=100., volume=1.))
    frame.loc[95, "close"] = 99
    marks = frame.drop(columns="volume").copy()
    return frame, marks, pd.Series(.0001, index=date[::32])


def test_unknown_funding_invalidates_the_entire_outcome_but_not_an_entry_at_settlement():
    frame, marks, rates = market_inputs()
    rates = rates.drop(frame.date[64])
    policy, risk = TrendExit(ma=2), IsolatedRisk()
    with pytest.raises(ValueError, match="funding"):
        IsolatedMarket(frame, marks, rates, policy, risk)
    market = FundingCoverageMarket(frame, marks, rates, policy, risk)
    labels = market.labels(frame.loc[[31, 63], "date"], "B")
    unknown, known = labels.loc[31], labels.loc[63]
    assert unknown.status == "missing_funding" and unknown.unknown_settlements == 1
    for column in ("exit_net_return", "exit_time", "last_liquidation_price", "holding_hours", "best_4h_return", "liquidated"):
        assert pd.isna(unknown[column])
    assert known.status == "closed" and known.unknown_settlements == 0
    assert known.funding_cost == 0  # Missing settlement at entry is excluded.
    assert known.exit_net_return == pytest.approx(-.010995)


def test_unknown_future_fee_does_not_remove_an_already_closed_trade():
    frame, marks, rates = market_inputs()
    rates = rates.drop(frame.date[96])  # At the normal exit boundary.
    market = FundingCoverageMarket(frame, marks, rates, TrendExit(ma=2), IsolatedRisk())
    label = market.labels(frame.loc[[31], "date"], "B").iloc[0]
    assert label.status == "closed" and label.unknown_settlements == 0
    assert label.funding_cost == pytest.approx(.0001)


def test_off_grid_funding_stays_unknown_at_its_actual_timestamp():
    frame, marks, rates = market_inputs()
    delayed = frame.date[64] + pd.Timedelta(seconds=1)
    rates = rates.drop(frame.date[64])
    rates.loc[delayed] = .0001
    market = FundingCoverageMarket(frame, marks, rates.sort_index(), TrendExit(ma=2), IsolatedRisk())
    assert list(market.irregular.index) == [delayed]
    # Entry at the scheduled 16:00 still precedes the actual 16:00:01 record.
    label = market.labels(frame.loc[[63], "date"], "B").iloc[0]
    assert label.status == "missing_funding" and pd.isna(label.exit_net_return)


def test_calendar_quarters_include_the_last_partial_period():
    start = pd.Timestamp("2022-01-01", tz="UTC")
    end = pd.Timestamp("2026-12-06", tz="UTC")
    folds = calendar_folds(start, end)
    assert len(folds) == 20 and folds[0]["val_start"] == start
    assert folds[-1]["val_end"] == end and folds[-1]["val_start"].month == 10
    assert all(x["val_end"] == y["val_start"] for x, y in zip(folds[:-1], folds[1:], strict=True))


def test_regime_control_weights_each_leg_equally_and_keeps_missing_outcomes():
    dates = pd.date_range("2023-01-01T03:45:00", periods=4, freq="4h", tz="UTC")
    bars = pd.DataFrame(dict(date=dates, phase="up", **{"%-spread_price_ma48_4h": [.1, .1, -.1, .1]}))
    flags = {"price_ma48": {"B": pd.Series([True, False, False, True])}}
    labels = pd.DataFrame(dict(status="closed", exit_net_return=[.1, 0, -.2, .02]))
    finite = pd.Series(True, index=bars.index)
    folds = calendar_folds(pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2023-01-02", tz="UTC"))
    pool = crossing_pool(bars, flags, finite, "price_ma48", "B", labels, folds, pd.Series(dtype=float))
    np.testing.assert_allclose(pool.matched_mean, [.05, .05, .02])
    np.testing.assert_allclose(pool.regime_mean, (.05 + .02) / 2)
    labels.loc[1, ["status", "exit_net_return"]] = ["missing_funding", np.nan]
    pool = crossing_pool(bars, flags, finite, "price_ma48", "B", labels, folds, pd.Series(dtype=float))
    assert pool.regime_mean.isna().all() and pd.isna(pool.loc[0, "matched_mean"])


def test_benchmarks_preserve_empty_quarters_and_refuse_unknown_selected_outcomes():
    pool = pd.DataFrame(dict(
        date=pd.date_range("2023-01-01", periods=4, freq="4h", tz="UTC"),
        leg=[1, 1, 2, 2], fold=[4, 4, 5, 5], rule=[True, False, False, True],
        phase="mixed", status="closed", liquidated=False, exit_reason="ma", holding_hours=4.,
        exit_net_return=[.08, 0., .01, -.05], matched_mean=[.04, .04, -.02, -.02], regime_mean=[.04, .04, -.02, -.02], matched_count=2,
    ))
    result = summarize(pool, "rule", [4, 5, 6], dict(seed=12, random_draws=1000))
    assert result["alerts"] == 2 and result["mean"] == pytest.approx(.015)
    assert result["same_leg"] == pytest.approx(.01) and result["timing_excess"] == pytest.approx(.005)
    assert result["folds"][-1]["alerts"] == 0
    assert result["positive_folds"] == 1 and result["beats_same_leg"] == 1
    pool.loc[3, "status"] = "missing_funding"
    pool.loc[3, "exit_net_return"] = np.nan
    result = summarize(pool, "rule", [4, 5, 6], dict(seed=12, random_draws=1000))
    assert result["mean"] is None and result["closed"] == 1
    assert result["unknown_funding"] == 1 and result["control_status"] == "incomplete_matched_followup"
    assert result["timing_excess"] is None
