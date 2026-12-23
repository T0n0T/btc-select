"""Causal, closed-bar rules for the user-selected display direction."""

import numpy as np
import pandas as pd
import pytest

from btc_select.app import Desktop
from btc_select.runtime.candles import STEP_MS
from btc_select.runtime.market_direction import DEFAULT_RULE, closed_windows, ma_direction, validate_rule


def market_frame(bars=1300):
    dates = pd.date_range("2026-01-01", periods=bars, freq="15min", tz="UTC")
    close = np.arange(bars, dtype=float) + 100
    return pd.DataFrame(
        {
            "date": dates,
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": 1.0,
        }
    )


def test_user_rule_uses_closed_utc_periods_and_reports_missing_data() -> None:
    frame = market_frame()
    target = frame.date.iloc[1199] + pd.Timedelta(minutes=15)
    now = int(target.timestamp() * 1000)
    rule = {**DEFAULT_RULE, "mode": "ma", "period": "1h", "fast": 2, "slow": 3, "neutralBps": 0}
    assert ma_direction(closed_windows(frame, now), rule, now) == "up"

    # Future bars and the still-open UTC period cannot change the display at the target close.
    future = frame.copy()
    future.loc[future.date >= target, "close"] *= 0.1
    assert ma_direction(closed_windows(future, now), rule, now) == "up"

    broken = frame.drop(frame.index[1199]).reset_index(drop=True)
    assert ma_direction(closed_windows(broken, now), rule, now) is None


def test_neutral_band_boundaries_and_parameter_validation() -> None:
    rule = {**DEFAULT_RULE, "mode": "ma", "fast": 1, "slow": 2, "neutralBps": 100}
    assert validate_rule(rule) == rule
    frame = market_frame(2)
    frame.loc[:, "close"] = (99.5, 100.5)
    now = int((frame.date.iloc[-1] + pd.Timedelta(minutes=15)).timestamp() * 1000)
    exact = {**rule, "period": "15m", "neutralBps": 50}
    assert ma_direction(closed_windows(frame, now), exact, now) == "flat"
    for invalid in (
        {**rule, "fast": 2},
        {**rule, "slow": True},
        {**rule, "neutralBps": -1},
        {**rule, "mode": "unknown"},
        {**rule, "extra": True},
    ):
        with pytest.raises(ValueError):
            validate_rule(invalid)


@pytest.mark.asyncio
async def test_trend_display_rule_is_persistent_and_does_not_change_strategy_cursor(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr("btc_select.app.now_ms", lambda: 96 * STEP_MS)
    app = Desktop(tmp_path)
    try:
        symbol = "BTC"
        app.watched = [symbol]
        app.data[symbol] = {"count": 100, "gaps": 0}
        cursor = {"time": 96 * STEP_MS, "trend": "down", "sent": True}
        app.store.commit_bars(symbol, cursor, [], [])
        app.strategy_trends[symbol] = "down"
        app.direction_windows[symbol] = {"4h": (96 * STEP_MS, (100.0, 101.0))}

        rule = {**DEFAULT_RULE, "mode": "ma", "fast": 1, "slow": 2, "neutralBps": 0}
        await app.handle("trend_rule", {"value": rule})
        patch = app.changes()
        assert patch["trendRule"] == rule
        assert patch["trends"] == {symbol: "up"}
        saved = app.store.cursor(symbol)
        assert (saved["time"], saved["trend"], saved["sent"]) == (
            cursor["time"],
            cursor["trend"],
            int(cursor["sent"]),
        )

        monkeypatch.setattr("btc_select.app.now_ms", lambda: 112 * STEP_MS)
        app.check_boundary(112 * STEP_MS)
        assert app.changes()["trends"] == {}
        app.direction_windows[symbol] = {"4h": (112 * STEP_MS, (100.0, 101.0))}
        assert app._refresh_display_trend(symbol, 112 * STEP_MS)
        assert app.trends == {symbol: "up"}

        await app.handle("trend_rule", {"value": {**rule, "mode": "hidden"}})
        assert app.changes()["trends"] == {}
        saved = app.store.cursor(symbol)
        assert (saved["time"], saved["trend"], saved["sent"]) == (
            cursor["time"],
            cursor["trend"],
            int(cursor["sent"]),
        )

        reopened = Desktop(tmp_path)
        try:
            assert reopened.trend_rule == {**rule, "mode": "hidden"}
            assert reopened.trends == {}
        finally:
            await reopened.close()
    finally:
        await app.close()
