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
    _macd_hist,
    combined_yang_engulf,
    direction_from_bars,
    macd_expanding_flags,
    multi_yang_engulf_info,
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


def test_multi_yang_engulf_requires_streaks_body_break_and_group_volume() -> None:
    open_ = np.array([100.0, 102.0, 100.0, 97.0, 98.5, 100.5, 103.5], dtype=float)
    close = np.array([102.0, 100.0, 97.0, 98.5, 100.5, 103.5, 105.0], dtype=float)
    high = np.maximum(open_, close) + 0.5
    low = np.minimum(open_, close) - 0.5
    volume = np.array([10.0, 12.0, 13.0, 8.0, 9.0, 15.0, 20.0], dtype=float)

    flags, body_lows = multi_yang_engulf_info(make_bars(open_, high, low, close, volume))
    assert flags.tolist() == [False, False, False, False, False, True, False]
    assert body_lows[5] == pytest.approx(97.0)
    assert np.isnan(body_lows[6])

    # Insufficient bullish group volume blocks bar 5, then bar 6 triggers once volume exceeds bearish sum.
    delayed_vol = np.array([10.0, 15.0, 15.0, 8.0, 9.0, 12.0, 10.0], dtype=float)
    flags_delayed, lows_delayed = multi_yang_engulf_info(
        make_bars(open_, high, low, close, delayed_vol)
    )
    assert flags_delayed.tolist() == [False, False, False, False, False, False, True]
    assert lows_delayed[6] == pytest.approx(97.0)

    # Single bearish candle before bullish streak does not qualify (requires n >= 2 bearish).
    one_bear_open = np.array([100.0, 102.0, 98.0, 100.0, 103.0], dtype=float)
    one_bear_close = np.array([102.0, 98.0, 100.0, 103.0, 105.0], dtype=float)
    one_bear_flags, _ = multi_yang_engulf_info(
        make_bars(
            one_bear_open,
            np.maximum(one_bear_open, one_bear_close) + 0.5,
            np.minimum(one_bear_open, one_bear_close) - 0.5,
            one_bear_close,
            np.array([10.0, 10.0, 12.0, 15.0, 15.0]),
        )
    )
    assert not one_bear_flags.any()

    # A doji between bearish and bullish runs breaks the adjacency.
    doji_open = np.array([102.0, 100.0, 97.0, 97.0, 99.5, 101.0], dtype=float)
    doji_close = np.array([100.0, 97.0, 97.0, 99.5, 101.0, 104.0], dtype=float)
    doji_flags, _ = multi_yang_engulf_info(
        make_bars(
            doji_open,
            np.maximum(doji_open, doji_close) + 0.5,
            np.minimum(doji_open, doji_close) - 0.5,
            doji_close,
            np.array([10.0, 10.0, 5.0, 15.0, 15.0, 20.0]),
        )
    )
    assert not doji_flags.any()


def test_macd_expanding_detects_any_histogram_increase() -> None:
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

    # Negative MACD histogram shrinking toward zero (still < 0, but > previous bar) also counts.
    rebound_close = np.concatenate(
        [
            np.full(30, 200.0),
            200.0 - np.arange(1, 21) * 3.0,
            np.array([140.0, 141.0, 143.0]),
        ]
    )
    rebound = make_bars(
        rebound_close,
        rebound_close + 1.0,
        rebound_close - 1.0,
        rebound_close,
        np.ones(rebound_close.size),
    )
    hist = _macd_hist(rebound_close)
    assert hist[-1] < 0.0
    assert hist[-1] > hist[-2]
    assert macd_expanding_flags(rebound)[-1]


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


def test_state_machine_body_low_break_and_priorities() -> None:
    # Bar 1: yang without macd -> flat
    # Bar 2: yang + macd (body_low=10) -> up
    # Bar 3: lower wick below 10 but close == 10 -> stays up
    # Bar 4: bearish close 9.5 < 10 even though open 11 < 12 -> flat (Rule ②)
    # Bar 5: yang + macd (body_low=10) -> up
    # Bar 6: both sell and close < 10 -> sell wins -> down
    # Bar 7: yang + macd while down -> flat (alternative down exit)
    # Bar 8: yang + macd while flat -> up
    open_ = np.array([10.0, 10.0, 10.0, 11.5, 11.0, 10.0, 11.0, 9.0, 10.0], dtype=float)
    close = np.array([10.0, 11.0, 12.0, 10.0, 9.5, 13.0, 9.0, 11.0, 12.0], dtype=float)
    high = np.maximum(open_, close) + 0.5
    low = np.array([9.5, 9.5, 9.8, 9.2, 9.0, 9.8, 8.8, 8.8, 9.8], dtype=float)
    yang = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=bool)
    macd_up = np.array([0, 0, 1, 0, 0, 1, 0, 1, 1], dtype=bool)
    sell = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0], dtype=bool)
    states = state_series(open_, high, low, close, yang, macd_up, sell)
    assert states.tolist() == [0, 0, 1, 1, 0, 1, -1, 0, 1]


def test_new_yang_engulf_during_uptrend_updates_tracked_low_but_keeps_wave_low() -> None:
    # Scenario A: new yang updates tracked_low from 10 to 20, so close 19 breaks tracked_low -> flat.
    open_a = np.array([10.0, 10.0, 20.0, 22.0], dtype=float)
    close_a = np.array([10.0, 12.0, 25.0, 19.0], dtype=float)
    high_a = np.maximum(open_a, close_a) + 1.0
    low_a = np.minimum(open_a, close_a) - 1.0
    yang_a = np.array([0, 1, 1, 0], dtype=bool)
    macd_a = np.array([0, 1, 0, 0], dtype=bool)
    sell_a = np.zeros(4, dtype=bool)
    assert state_series(open_a, high_a, low_a, close_a, yang_a, macd_a, sell_a).tolist() == [0, 1, 1, 0]

    # Scenario B: uptrend starts at body_low=100, mid-trend yang at 140, peaks at high=200, then sells.
    # Wave is [100, 200] -> target = 158 (not [140, 200] -> 174.8). Stabilizing at 165 must stay down.
    open_b = np.array([100.0, 100.0, 140.0, 195.0, 180.0, 170.0, 172.0, 171.0], dtype=float)
    close_b = np.array([100.0, 120.0, 160.0, 190.0, 170.0, 172.0, 171.0, 173.0], dtype=float)
    high_b = np.array([101.0, 125.0, 165.0, 200.0, 190.0, 175.0, 176.0, 176.0], dtype=float)
    low_b = np.array([99.0, 99.0, 138.0, 185.0, 165.0, 166.0, 167.0, 168.0], dtype=float)
    yang_b = np.array([0, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    macd_b = np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    sell_b = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=bool)
    assert state_series(open_b, high_b, low_b, close_b, yang_b, macd_b, sell_b).tolist() == [
        0,
        1,
        1,
        -1,
        -1,
        -1,
        -1,
        -1,
    ]


def test_downtrend_pullback_tolerance_and_two_bar_stabilization() -> None:
    # Wave [100, 200] -> midpoint=150, +8% tolerance target=158.
    open_ = np.array([100, 100, 180, 190, 170, 165, 168, 165, 160, 158, 156, 155, 156], dtype=float)
    close = np.array([100, 150, 195, 175, 165, 168, 166, 160, 158, 156, 155, 156, 158], dtype=float)
    high = np.array([101, 155, 200, 192, 172, 170, 169, 166, 161, 160, 157, 158, 160], dtype=float)
    low = np.array([99, 99, 148, 170, 160, 161, 162, 157.5, 158, 152, 152, 154, 155], dtype=float)
    yang = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    macd_up = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    sell = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    states = state_series(open_, high, low, close, yang, macd_up, sell)
    # Bar 4..6: low 160 > 158 -> stays down despite 2 bars not making a new low
    # Bar 7: low 157.5 <= 158 -> reached target, count=0
    # Bar 8: low 158 >= 157.5 -> count=1, still down
    # Bar 9: low 152 < 157.5 -> new low resets count=0, still down
    # Bar 10: low 152 >= 152 -> count=1, still down
    # Bar 11: low 154 >= 152 -> count=2 -> flat
    assert states.tolist() == [0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0]


def test_chart_annotated_sequence_end_to_end() -> None:
    # Reproduces the chart flow: ① up -> ② body-low break to flat -> ③ 2-bear/3-bull multi-engulf to up
    # -> ④ sell to down -> ⑥ pullback into <= 58% zone + 2 bars no new low to flat -> ⑤ up.
    bars = 26
    open_ = np.full(bars, 100.0)
    close = np.full(bars, 100.0)
    volume = np.full(bars, 10.0)

    # Bar 19..20: ① single-bar 阳包阴 (body_low = 100.0)
    open_[19], close[19] = 101.0, 99.5
    open_[20], close[20], volume[20] = 100.0, 102.0, 20.0
    # Bar 21: small continuation up
    open_[21], close[21] = 102.0, 102.5
    # Bar 22..23: 2 consecutive red bars; bar 23 closes below 100.0 -> ② returns to flat
    open_[22], close[22], volume[22] = 102.5, 100.5, 10.0
    open_[23], close[23], volume[23] = 100.5, 98.0, 10.0
    # Bar 24..25 will be extended below so we keep indices readable.
    tail_open = np.array([98.0, 99.5, 101.0, 108.0, 118.0, 114.0, 112.0, 107.0, 108.0, 109.5, 110.5, 110.0])
    tail_close = np.array([99.5, 101.0, 108.0, 118.0, 114.0, 112.0, 107.0, 108.0, 109.5, 110.5, 109.5, 112.0])
    tail_vol = np.array([9.0, 9.0, 25.0, 20.0, 15.0, 12.0, 14.0, 10.0, 10.0, 10.0, 10.0, 25.0])

    open_ = np.concatenate([open_[:24], tail_open])
    close = np.concatenate([close[:24], tail_close])
    volume = np.concatenate([volume[:24], tail_vol])
    high = np.maximum(open_, close) + 0.5
    low = np.minimum(open_, close) - 0.5
    # Peak at bar 27: high = 120.0; wave from ③ (body_low=98.0) to 120.0 -> target = 98 + 0.58 * 22 = 110.76
    high[27] = 120.0
    # Bar 30 pulls down to low = 106.5 (<= 110.76); bars 31, 32 hold >= 106.5 -> ⑥ flat on bar 32.
    low[30] = 106.5
    low[31] = 107.0
    low[32] = 108.0

    closed = make_bars(open_, high, low, close, volume)
    yang, yang_body_low = combined_yang_engulf(closed)
    assert yang[20]  # ① single-bar 阳包阴
    assert yang[26]  # ③ 3rd bullish bar engulfs the 2 red bars [22, 23]
    assert yang_body_low[26] == pytest.approx(98.0)  # first bullish bar open
    assert yang[35]  # ⑤ single-bar 阳包阴

    macd_up = np.zeros(close.size, dtype=bool)
    macd_up[[20, 26, 35]] = True
    sell = np.zeros(close.size, dtype=bool)
    sell[28] = True  # ④ sell signal

    states = state_series(open_, high, low, close, yang, macd_up, sell, yang_body_low)
    assert states[20] == 1  # ① up
    assert states[22] == 1  # first red still above body_low=100
    assert states[23] == 0  # ② close 98 < 100 -> flat
    assert states[25] == 0  # 2nd green still below red group top 102.5
    assert states[26] == 1  # ③ multi-bar engulf -> up
    assert states[28] == -1  # ④ sell -> down
    assert states[30] == -1  # reached pullback target, 0 stable bars
    assert states[31] == -1  # 1 stable bar
    assert states[32] == 0  # ⑥ 2 stable bars -> flat
    assert states[35] == 1  # ⑤ 阳包阴 + macd -> up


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
