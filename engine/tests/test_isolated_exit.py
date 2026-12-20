"""Independent accounting and causal boundary checks for BTC isolated trend exits."""

import numpy as np
import pandas as pd
import pytest

from btc_select.isolated_exit import IsolatedMarket, IsolatedRisk, TrendExit


def inputs(n=96):
    date = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    frame = pd.DataFrame(dict(date=date, open=100.0, high=104.0, low=96.0, close=100.0, volume=1.0))
    marks = frame.drop(columns="volume").copy()
    rates = pd.Series(0.0, index=date[::32])
    return frame, marks, rates


def outcome(frame, marks, rates, side="B", policy=TrendExit(), i=15):
    market = IsolatedMarket(frame, marks, rates, policy, IsolatedRisk())
    return market.labels(frame.loc[[i], "date"], side).loc[i]


@pytest.mark.parametrize("side,key,line", [("B", "low", 95 / 0.9955), ("S", "high", 105 / 1.0045)])
def test_mark_touch_precedes_normal_close_with_no_fictitious_fill(side, key, line):
    frame, marks, rates = inputs()
    frame.loc[31, "close"] = 99 if side == "B" else 101
    marks.loc[31, key] = line
    t = outcome(frame, marks, rates, side, TrendExit(ma=2))
    assert t.exit_reason == "liquidation" and t.exit_reasons == ("liquidation",)
    assert t.trigger_start == frame.date[31] and t.exit_time == frame.date[32]
    assert t.initial_liquidation_price == pytest.approx(line)
    assert t.exit_net_return == pytest.approx(-0.0505)
    assert t.collateral_return == -1 and pd.isna(t.exit_price) and t.best_4h_return == 0
    # A breach in the trade price alone must never trigger mark liquidation.
    marks.loc[31, key] = 96 if side == "B" else 104
    frame.loc[31, key] = line
    assert outcome(frame, marks, rates, side, TrendExit(ma=2)).exit_reason == "ma"


@pytest.mark.parametrize("side,sign,key,extreme", [("B", 1, "low", 95.5), ("S", -1, "high", 104.5)])
def test_funding_changes_trigger_without_charging_loss_twice(side, sign, key, extreme):
    frame, marks, rates = inputs()
    marks.loc[32, key] = extreme
    assert outcome(frame, marks, rates, side).status == "right_censored"
    rates.iloc[1] = sign * 0.001
    t = outcome(frame, marks, rates, side)
    assert t.trigger_start == frame.date[32]
    assert t.exit_time == frame.date[33]
    assert t.holding_hours == 4.25 and t.funding_cost == pytest.approx(0.001)
    assert t.exit_net_return == pytest.approx(-0.0505)
    assert t.last_liquidation_price == pytest.approx((100 - sign * 4.9) / (1 - sign * 0.0045))


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
def test_exact_funding_endpoints_and_both_fee_notionals(side, sign):
    frame, marks, rates = inputs(128)
    # Entry at 08:00 and exit at the next midnight. Only 16:00 is chargeable.
    rates.iloc[:] = [0.003, 0.002, 0.001, 0.004]
    marks.loc[64, "open"] = 101
    frame.loc[95, "close"] = 100 - sign * 1.5
    t = outcome(frame, marks, rates, side, TrendExit(ma=2), i=31)
    assert t.exit_reason == "ma" and t.holding_hours == 16
    assert t.funding_cost == pytest.approx(sign * 0.00101)
    assert t.exit_net_return == pytest.approx((-1.5 - 0.0005 * (100 + t.exit_price) - sign * 0.101) / 100)


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
def test_only_first_three_complete_closes_and_strict_momentum(side, sign):
    frame, marks, rates = inputs()
    policy = TrendExit(stagnation_bars=3, min_move_pct=1)
    # Trade extrema have repeatedly exceeded 1%. Exactly 1% at close still fails.
    frame.loc[47, "close"] = 100 + sign
    t = outcome(frame, marks, rates, side, policy)
    assert t.exit_reason == "stagnation" and t.holding_hours == 12
    assert t.exit_time == frame.date[64] and t.best_4h_return == pytest.approx(0.01)
    frame.loc[47, "close"] = 100 + sign * 1.01
    t = outcome(frame, marks, rates, side, policy)
    assert t.status == "right_censored" and pd.isna(t.exit_net_return) and pd.isna(t.exit_time)
    # A subsequent liquidating candle must not leak its own favorable close into the target.
    marks.loc[79, "low" if side == "B" else "high"] = 100 - sign * 6
    frame.loc[79, "close"] = 100 + sign * 3
    t = outcome(frame, marks, rates, side, policy)
    assert t.exit_reason == "liquidation" and t.best_4h_return == pytest.approx(0.0101)


def test_ma_priority_no_fill_no_premature_timeout_or_missing_inputs():
    frame, marks, rates = inputs()
    frame.loc[63, "close"] = 99
    policy = TrendExit(ma=2, stagnation_bars=3, min_move_pct=1)
    t = outcome(frame, marks, rates, policy=policy)
    assert t.exit_reasons == ("ma", "stagnation") and t.exit_reason == "ma"
    assert outcome(frame, marks, rates, i=95).status == "unfilled"
    assert outcome(*inputs(63), policy=policy).status == "right_censored"
    with pytest.raises(ValueError, match="4h"):
        outcome(frame, marks, rates, i=14)
    with pytest.raises(ValueError, match="aligned"):
        outcome(frame, marks.drop(index=19), rates)
    with pytest.raises(ValueError, match="aligned"):
        outcome(frame.drop(index=19), marks.drop(index=19), rates)
    with pytest.raises(ValueError, match="funding"):
        outcome(frame, marks, rates.iloc[:-1])
    with pytest.raises(ValueError, match="funding"):
        outcome(frame, marks, rates * np.nan)


def test_invalid_margin_or_half_specified_timeout():
    for leverage in (True, 0, float("inf"), 250):
        with pytest.raises(ValueError):
            IsolatedRisk(leverage=leverage)
    for bad in (dict(stagnation_bars=3), dict(min_move_pct=1), dict(ma=1), dict(period="15m")):
        with pytest.raises(ValueError):
            TrendExit(**bad)
