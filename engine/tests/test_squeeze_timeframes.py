"""Fixed-entry BTC exit clocks and paired comparisons, with no external data dependencies."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

study = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "compare-squeeze-timeframes.py"))
HOUR = pd.Timedelta(hours=1)
ENTRY = pd.Timestamp("2025-01-01 00:00", tz="UTC")


def candles(closes):
    prices = np.repeat([100] * 48 + closes, 4).astype(float)
    dates = pd.date_range(ENTRY - 48 * HOUR, periods=len(prices), freq="15min")
    return pd.DataFrame(
        {"date": dates, "open": prices, "high": prices, "low": prices, "close": prices, "volume": 1}
    )


def outcome(frame, policy):
    period, window, check = study["EXITS"][policy]
    close = study["closed_prices"](frame, period)
    return study["exits"](close, pd.Series([ENTRY], index=[17]), window, check).loc[17]


def test_sampling_and_check_frequency_are_distinct_and_never_use_partial_bars():
    # At 04:00 the close of 99 is above 1h MA48 but below 4h MA12.
    frame = candles([80, 80, 80, 99, 97, 97, 97, 96])
    assert outcome(frame, "15m_192").holding_hours == 0.25
    assert outcome(frame, "1h_48").holding_hours == 1
    result = outcome(frame, "4h_12")
    assert result.exit_time == ENTRY + 4 * HOUR
    assert result.entry_ma == 100
    assert result.exit_ma == pytest.approx((11 * 100 + 99) / 12)
    assert outcome(frame, "1h_48_at_4h").holding_hours == 8
    pd.testing.assert_series_equal(result, outcome(frame.iloc[:-16], "4h_12"))
    with pytest.raises(ValueError, match="Right-censored"):
        outcome(frame.iloc[:-17], "4h_12")


def test_strict_exit_excludes_entry_close_and_equality_even_when_entry_below_ma():
    grid = pd.date_range(ENTRY - 4 * HOUR, periods=4, freq="4h")
    close = pd.Series([105, 100, 100, 99], index=grid)
    result = study["exits"](close, pd.Series([ENTRY]), 2, "4h").iloc[0]
    assert result.entry_ma == 102.5
    assert result.exit_ma == 99.5
    assert result.holding_hours == 8


def test_no_dropping_opportunities_for_gaps_warmup_or_unresolved_last_exit():
    frame = candles([100] * 4 + [95] * 4)
    with pytest.raises(ValueError, match="Incomplete price path"):
        outcome(frame.drop(index=193), "4h_12")
    with pytest.raises(ValueError, match="warmup"):
        outcome(frame.iloc[1:], "4h_12")
    prices = study["closed_prices"](frame, "4h")
    with pytest.raises(ValueError, match="Right-censored"):
        study["exits"](prices, pd.Series([ENTRY, ENTRY + 8 * HOUR]), 12, "4h")


def test_adverse_excursion_includes_entry_and_last_bar_but_no_later_bars():
    frame = candles([100, 100, 100])
    frame.loc[frame.date.eq(ENTRY), "low"] = 96
    frame.loc[frame.date.eq(ENTRY + 1.75 * HOUR), "low"] = 93
    frame.loc[frame.date.eq(ENTRY + 2 * HOUR), "low"] = 50
    trades = pd.DataFrame(
        {"entry_time": ENTRY, "entry_price": 100, "exit_time": [ENTRY + HOUR, ENTRY + 2 * HOUR]}
    )
    np.testing.assert_allclose(study["excursions"](frame, trades), [-0.04, -0.07])


def test_recovery_is_not_counted_as_an_improvement_unless_net_return_improves():
    def trades(hours, net):
        return pd.DataFrame(
            {
                "entry_time": ENTRY,
                "entry_price": 100,
                "times": 3,
                "holding_hours": hours,
                "exit_time": [ENTRY + h * HOUR for h in hours],
                "exit_net_return": net,
                "timing_excess": np.array(net) / 2,
            }
        )

    base = trades([4, 6, 7, 10], [0.01, 0, 0.01, -0.02])
    slower = trades([4, 8, 12, 20], [0.01, -0.01, 0, 0.01])
    buckets = study["hourly_breaks"](base, slower)
    assert buckets["aligned"]["same"] == 1
    assert buckets["still_below"]["worse"] == 1
    assert buckets["recovered"]["better"] == buckets["recovered"]["worse"] == 1
    assert buckets["recovered"]["delta"] == pytest.approx(0.01)
    assert buckets["recovered"]["delta_excess"] == pytest.approx(0.005)
    with pytest.raises(AssertionError):
        study["paired"](base, slower.assign(entry_price=101))
