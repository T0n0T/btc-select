import numpy as np
import pandas as pd
import pytest

from btc_select.rule_exit import DAY, ExitPolicy, ExitState, RuleExitMarket, daily_indicators, tdx_exit

T = pd.Timestamp("2025-02-01", tz="UTC")


def candles(*closes):
    # The first specified close belongs to entry day T. Keep the warmup flat.
    dates = pd.date_range(T - 30 * DAY, periods=(30 + len(closes)) * 96, freq="15min")
    frame = pd.DataFrame(dict(date=dates, open=100.0, high=120.0, low=80.0, close=100.0, volume=1.0))
    for i, close in enumerate(closes):
        frame.loc[frame.date.eq(T + (i + 1) * DAY - pd.Timedelta(minutes=15)), "close"] = close
    return frame


def outcome(frame, side="B", fee=0.001):
    dates = pd.Series([T - pd.Timedelta(minutes=15)], index=[42])
    return RuleExitMarket(frame, ExitPolicy(), fee=fee).labels(dates, side).loc[42]


@pytest.mark.parametrize(
    "args",
    [
        {"timeout_days": 0},
        {"timeout_days": 1.5},
        {"volume_lookback": False},
        {"volume_multiple": 0},
        {"volume_multiple": np.nan},
        {"timeout_return_pct": np.inf},
        {"timeout_return_pct": True},
    ],
)
def test_invalid_policy(args):
    with pytest.raises(ValueError):
        ExitPolicy(**args)


def test_tdx_recursive_initialization_and_exact_cross_for_both_directions():
    data = pd.DataFrame(dict(open=6.0, high=10.0, low=0.0, close=[6.0, 8.0, 9.0], volume=1.0))
    daily = daily_indicators(data, ExitPolicy())
    np.testing.assert_allclose(daily.k, [60, 70, 80])
    np.testing.assert_allclose(daily.d, [60, 190 / 3, 620 / 9])
    k, d, slope = map(pd.Series, ([60.0, 70.0, 70.0], [60.0, 70.0, 71.0], [1.2, 0.8, 0.6]))
    assert tdx_exit(k, d, slope, "B").tolist() == [False, False, True]
    assert tdx_exit(100 - k, 100 - d, -slope, "S").tolist() == [False, False, True]
    assert not tdx_exit(k - 6, d - 6, slope, "B").any()  # D == 65
    assert not tdx_exit(106 - k, 106 - d, -slope, "S").any()  # D == 35
    assert not tdx_exit(k, d, pd.Series([1.0, 0.8, 0.6]), "B").any()
    assert not tdx_exit(k, d, pd.Series([1.2, 0.6, 1.5]), "B").any()
    assert not tdx_exit(k, pd.Series([60, 71, 71]), slope, "B").any()


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
def test_t1_all_reasons_order_and_latest_midpoint(side, sign):
    state = ExitState(side, T, 100, ExitPolicy())
    assert not state.observe(T, 100, 100 + sign, 100 + sign, True)
    assert state.midpoint == 100 + sign
    assert not state.observe(T + DAY, 100 + 5 * sign, 100, 100 + 3 * sign, False)
    assert not state.observe(T + 2 * DAY, 100 + 3 * sign, 100 + 3 * sign, None, False)
    assert state.observe(T + 3 * DAY, 100 + 2 * sign, 100 + 3 * sign, None, True) == (
        "below_ma25" if sign == 1 else "above_ma25",
        "below_volume_bull_midpoint" if sign == 1 else "above_volume_bear_midpoint",
        "t3_return_below_3pct",
        "tdx_kdj_slope",
    )


def test_volume_includes_equality_and_uses_only_previous_five_closes():
    source = pd.DataFrame(
        dict(
            open=100.0,
            high=110.0,
            low=90.0,
            close=[100.0] * 5 + [110.0, 105.0, 90.0],
            volume=[100.0] * 5 + [150.0, 300.0, 300.0],
        )
    )
    out = daily_indicators(source, ExitPolicy())
    assert out.midpoint_B.iloc[5] == 105
    assert np.isnan(out.midpoint_B.iloc[6])  # bullish but below previous close
    assert out.midpoint_S.iloc[7] == 95
    assert np.isnan(daily_indicators(source, ExitPolicy(volume_multiple=1.51)).midpoint_B.iloc[5])


@pytest.mark.parametrize("side,sign", [("B", 1), ("S", -1)])
def test_t3_exact_threshold_once_and_not_an_intraday_high_water_mark(side, sign):
    row = outcome(candles(100, 100 + 7 * sign, 100 + 4 * sign, 100 + 2 * sign), side)
    assert row.exit_reason == "t3_return_below_3pct"
    assert row.holding_days == 4 and row.exit_time == T + 4 * DAY
    assert row.exit_net_return == pytest.approx(0.019)
    late = outcome(candles(100, 100 + 7 * sign, 100 + 4 * sign, 100 + 3 * sign, 100 + 2 * sign), side)
    assert late.status == "right_censored"
    assert pd.isna(late.exit_price) and pd.isna(late.exit_net_return) and pd.isna(late.exit_time)
    assert late.mark_price == 100 + 2 * sign and late.mark_return == pytest.approx(0.02)


def test_entry_calendar_and_missing_bars_never_synthesize_a_price_or_roll_entry():
    frame = candles(100, 100, 100, 102, 101)
    frame = frame[frame.date.ne(T + 3 * DAY + pd.Timedelta(hours=2))]
    row = outcome(frame)
    assert row.exit_reason == "t3_return_below_3pct" and row.exit_time == T + 5 * DAY
    assert row.exit_price == 101 and row.holding_days == 5
    row = outcome(frame[frame.date.ne(T)])
    assert row.status == "untradable_entry" and pd.isna(row.entry_price) and pd.isna(row.exit_net_return)
    row = outcome(frame[frame.date.lt(T)])
    assert row.status == "no_entry_session" and pd.isna(row.mark_price)
    row = outcome(frame[frame.date.le(T)])
    assert row.status == "right_censored" and row.mark_price == 100 and row.entry_price == 100


def test_next_day_open_is_independent_of_signal_close_and_t1_is_first_possible_exit():
    frame = candles(90.0, 95.0, 80.0)
    frame.loc[frame.date.eq(T), "open"] = 110
    dates = pd.Series([T - pd.Timedelta(hours=4), T - pd.Timedelta(minutes=15), T])
    market = RuleExitMarket(frame, ExitPolicy())
    labels = market.labels(dates, "B")
    assert labels.entry_time.tolist() == [T, T, T + DAY]
    assert labels.entry_price.tolist() == [110, 110, 100]
    assert labels.exit_time.iloc[0] == T + 2 * DAY
    assert labels.exit_net_return.iloc[0] == pytest.approx((95 - 110) / 110 - 0.001)
    assert labels.next_open_24h_net.iloc[0] == pytest.approx((90 - 110) / 110 - 0.001)
    changed = frame.copy()
    changed.loc[changed.date.ge(T + 2 * DAY), "close"] = 110
    pd.testing.assert_series_equal(outcome(frame), outcome(changed))


def test_warmup_requires_closed_daily_bars_at_decision_and_partial_last_day_marks_only():
    frame = candles(102, 102)
    # Just before the 25th daily close, and on that close.
    dates = pd.Series([T - 5 * DAY - pd.Timedelta(minutes=n) for n in (30, 15)])
    labels = RuleExitMarket(frame, ExitPolicy()).labels(dates, "B")
    assert labels.status.tolist() == ["missing_warmup", "closed"]
    assert pd.isna(labels.exit_net_return.iloc[0])
    partial = frame.iloc[:-1].copy()
    partial.iloc[-1, partial.columns.get_loc("close")] = 90
    row = outcome(partial)
    assert row.status == "right_censored" and row.mark_price == 90
    assert pd.isna(row.exit_net_return) and row.exit_reasons == []
    empty = RuleExitMarket(frame.iloc[1:4], ExitPolicy()).labels(frame.date.iloc[1:2], "B")
    assert empty.status.iloc[0] == "missing_warmup"
