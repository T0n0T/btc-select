"""Causal rules for the MACD + bullish-engulfing display trend method."""

import numpy as np
import pandas as pd
import pytest

from btc_select.app import Desktop
from btc_select.runtime.candles import PERIOD_MS, STEP_MS
from btc_select.runtime.market_direction import (
    DEFAULT_RULE,
    ClosedBars,
    closed_bars,
    validate_rule,
)
from btc_select.runtime.trend_pattern import (
    direction_from_bars,
    macd_expanding_flags,
    pattern_direction,
    sell_flags,
    state_series,
    yang_engulf_flags,
)


def make_bars(open_, high, low, close, volume, end=0):
    return ClosedBars(
        end=end,
        open=tuple(float(v) for v in open_),
        high=tuple(float(v) for v in high),
        low=tuple(float(v) for v in low),
        close=tuple(float(v) for v in close),
        volume=tuple(float(v) for v in volume),
    )


def test_yang_engulf_matches_chart_indicator_definition() -> None:
    bars = 25
    open_ = np.full(bars, 100.0)
    close = np.full(bars, 100.0)
    high = np.full(bars, 101.0)
    low = np.full(bars, 99.0)
    volume = np.full(bars, 10.0)
    open_[19], close[19] = 100.0, 99.0
    open_[20], close[20] = 99.5, 100.5
    volume[20] = 20.0
    flags = yang_engulf_flags(make_bars(open_, high, low, close, volume))
    assert flags[20]
    assert not flags[19]
    assert int(flags.sum()) == 1

    weak_volume = volume.copy()
    weak_volume[20] = 10.0
    assert not yang_engulf_flags(make_bars(open_, high, low, close, weak_volume))[20]

    prior_bullish = open_.copy()
    prior_bullish[19] = 98.0
    assert not yang_engulf_flags(make_bars(prior_bullish, high, low, close, volume))[20]


def test_macd_expanding_requires_positive_growing_histogram() -> None:
    rising = make_bars(
        np.linspace(100, 100, 60),
        np.linspace(101, 101, 60),
        np.linspace(99, 99, 60),
        100 + np.arange(60) ** 2,
        np.ones(60),
    )
    assert macd_expanding_flags(rising)[-1]
    falling = make_bars(
        np.linspace(100, 100, 60),
        np.linspace(101, 101, 60),
        np.linspace(99, 99, 60),
        200 - np.arange(60) ** 2,
        np.ones(60),
    )
    assert not macd_expanding_flags(falling)[-1]


def test_sell_flags_follow_chart_conditions() -> None:
    n = 80
    close = np.concatenate(
        [
            100 + np.arange(55) * 1.5,
            180 - np.arange(25) * 4.0,
        ]
    )
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 1.0
    low = np.minimum(open_, close) - 1.0
    volume = np.full(n, 10.0)
    flags = sell_flags(make_bars(open_, high, low, close, volume))
    assert flags.any()
    steady = make_bars(
        np.full(n, 100.0),
        np.full(n, 101.0),
        np.full(n, 99.0),
        100 + np.arange(n) * 0.1,
        volume,
    )
    assert not sell_flags(steady).any()


def test_state_machine_transitions_and_priorities() -> None:
    open_ = np.array([10, 10, 10, 10.5, 13, 8, 10, 8, 10, 10, 15, 8], dtype=float)
    close = np.array([10, 10, 12, 11, 9, 10, 10, 10, 10, 14, 9, 10], dtype=float)
    yang = np.array([0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1], dtype=bool)
    macd_up = np.array([0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0], dtype=bool)
    sell = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=bool)
    states = state_series(open_, close, yang, macd_up, sell)
    assert states.tolist() == [0, 0, 1, 1, 0, 1, -1, 0, 0, 1, -1, 0]


def test_new_yang_engulf_during_uptrend_replaces_tracked_body() -> None:
    open_ = np.array([10, 10, 20, 26], dtype=float)
    close = np.array([10, 12, 25, 19], dtype=float)
    yang = np.array([0, 1, 1, 0], dtype=bool)
    macd_up = np.array([0, 1, 0, 0], dtype=bool)
    sell = np.zeros(4, dtype=bool)
    states = state_series(open_, close, yang, macd_up, sell)
    assert states.tolist() == [0, 1, 1, 0]


def test_pattern_direction_uses_closed_periods_and_is_causal() -> None:
    rng = np.random.default_rng(7)
    count = 240
    close = 100 + np.cumsum(rng.normal(0.05, 0.8, count))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + rng.uniform(0.1, 1.0, count)
    low = np.minimum(open_, close) - rng.uniform(0.1, 1.0, count)
    volume = rng.uniform(5, 25, count)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=count, freq="15min", tz="UTC"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
    now = int((frame.date.iloc[-1] + pd.Timedelta(minutes=15)).timestamp() * 1000)
    rule = {**DEFAULT_RULE, "mode": "macd_engulf", "period": "1h"}
    windows = closed_bars(frame, now)
    assert windows["1h"].end == now // PERIOD_MS["1h"] * PERIOD_MS["1h"]
    assert len(windows["1h"].close) == count // 4
    direction = pattern_direction(windows, rule, now)
    assert direction in {"up", "down", "flat"}

    future = frame.copy()
    future.loc[future.date >= pd.Timestamp(now, unit="ms", tz="UTC"), "close"] *= 1.85
    assert closed_bars(future, now) == windows
    assert pattern_direction(closed_bars(future, now), rule, now) == direction

    missing_latest = frame.iloc[:-15].reset_index(drop=True)
    assert pattern_direction(closed_bars(missing_latest, now), rule, now) is None
    short_bars = make_bars(
        np.full(34, 100.0),
        np.full(34, 101.0),
        np.full(34, 99.0),
        np.full(34, 100.0),
        np.full(34, 1.0),
    )
    assert direction_from_bars(short_bars) is None


def test_rule_validation_accepts_macd_engulf() -> None:
    rule = {**DEFAULT_RULE, "mode": "macd_engulf"}
    assert validate_rule(rule) == rule


@pytest.mark.asyncio
async def test_macd_engulf_rule_updates_display_without_strategy_cursor(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("btc_select.app.now_ms", lambda: 96 * STEP_MS)
    app = Desktop(tmp_path)
    try:
        symbol = "BTC"
        app.watched = [symbol]
        app.data[symbol] = {"count": 100, "gaps": 0}
        cursor = {"time": 96 * STEP_MS, "trend": "down", "sent": True}
        app.store.commit_bars(symbol, cursor, [], [])
        app.strategy_trends[symbol] = "down"
        end = 96 * STEP_MS
        count = 40
        bars = make_bars(
            np.full(count, 100.0),
            np.full(count, 101.0),
            np.full(count, 99.0),
            np.full(count, 100.0),
            np.full(count, 1.0),
            end=end,
        )
        app.direction_bars[symbol] = {"4h": bars}
        rule = {**DEFAULT_RULE, "mode": "macd_engulf", "period": "4h"}
        await app.handle("trend_rule", {"value": rule})
        patch = app.changes()
        assert patch["trendRule"] == rule
        assert patch["trends"] == {symbol: "flat"}
        saved = app.store.cursor(symbol)
        assert (saved["time"], saved["trend"], saved["sent"]) == (
            cursor["time"],
            cursor["trend"],
            int(cursor["sent"]),
        )
    finally:
        await app.close()
