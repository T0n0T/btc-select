from __future__ import annotations

import numpy as np
import pandas as pd

from btc_select.strategies.loader import analyze
from btc_select.strategies.price_action import _confirmed_swings, _retest_signals

STRATEGIES = ("SwingBreakoutRetest", "SqueezeExpansion", "SqueezeExpansionRetest", "SqueezeTrend4h")


def _fixture(n: int = 6_000) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    noise = rng.normal(0.0, 0.0018, n)
    close = 30_000.0 * np.exp(np.cumsum(noise))
    open_ = np.r_[close[0], close[:-1]]
    dates = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": np.maximum(open_, close) * 1.002,
            "low": np.minimum(open_, close) * 0.998,
            "close": close,
            "volume": rng.lognormal(5.0, 0.5, n),
        }
    )


def test_new_price_action_strategies_return_causal_contract_columns() -> None:
    frame = _fixture()
    for strategy in STRATEGIES:
        result = analyze(frame, "BTC", strategy, use_czsc=False)
        assert len(result) == len(frame)
        assert set(result["trend"].unique()) <= {"up", "down", "flat"}
        assert result["enter_long"].isin([0, 1]).all()
        assert result["enter_short"].isin([0, 1]).all()
        signals = result["enter_long"].eq(1) | result["enter_short"].eq(1)
        decision = result.loc[signals, "date"] + pd.Timedelta(minutes=15)
        assert (decision.dt.hour % 4 == 0).all()
        assert (decision.dt.minute == 0).all()

    swing = analyze(frame, "BTC", "SwingBreakoutRetest", use_czsc=False)
    assert int(swing["enter_long"].sum() + swing["enter_short"].sum()) > 0
    assert bool(swing["alert_eligible_B"].equals(swing["trend"].eq("up")))
    assert bool(swing["alert_eligible_S"].equals(swing["trend"].eq("down")))

    baseline = analyze(frame, "BTC", "Baseline", use_czsc=False)
    assert baseline["alert_eligible_B"].equals(baseline["trend"].eq("down"))
    assert baseline["alert_eligible_S"].equals(baseline["trend"].eq("up"))


def test_price_action_indicators_do_not_look_ahead() -> None:
    frame = _fixture(8_000)
    cutoff = 6_800
    for strategy in STRATEGIES:
        full = analyze(frame, "BTC", strategy, use_czsc=False)
        prefix = analyze(frame.iloc[:cutoff].reset_index(drop=True), "BTC", strategy, use_czsc=False)
        cols = ["trend", "enter_long", "enter_short", "alert_eligible_B", "alert_eligible_S"]
        cols += [c for c in full.columns if c.startswith("%-")]
        pd.testing.assert_frame_equal(
            full.iloc[:cutoff][cols].reset_index(drop=True),
            prefix[cols].reset_index(drop=True),
        )


def test_swings_are_available_only_after_right_confirmation():
    high = np.array([1, 2, 3, 8, 4, 3, 2, 1], dtype=float)
    low = -high
    upper, lower = _confirmed_swings(high, low, left=3, right=2, max_age=10)
    assert np.isnan(upper[:5]).all()
    assert np.isnan(lower[:5]).all()
    np.testing.assert_array_equal(upper[5:], 8.0)
    np.testing.assert_array_equal(lower[5:], -8.0)


def test_retest_waits_emits_once_and_cancels_expired_or_failed_setups():
    close = np.array([102, 103, 101, 102, 101, 101], dtype=float)
    high, low = close + 0.2, close - 0.2
    low[2] = 99.9
    trigger = np.array([True, False, False, False, False, False])
    empty = np.zeros(6, dtype=bool)
    level = np.full(6, 100.0)
    b, s, age, _ = _retest_signals(close, high, low, trigger, empty, level, level, tolerance=0.005, ttl=3)
    assert b.tolist() == [0, 0, 1, 0, 0, 0]
    assert s.sum() == 0 and age[2] == 2
    assert _retest_signals(close, high, low, trigger, empty, level, level, tolerance=0.005, ttl=1)[0].sum() == 0
    failed = close.copy()
    failed[1] = 98.0
    assert _retest_signals(failed, high, low, trigger, empty, level, level, tolerance=0.005, ttl=3)[0].sum() == 0
    short_close, short_high, short_low = 200.0 - close, 200.0 - low, 200.0 - high
    b, s, _, _ = _retest_signals(short_close, short_high, short_low, empty, trigger, level, level, tolerance=0.005, ttl=3)
    assert b.sum() == 0 and s.tolist() == [0, 0, 1, 0, 0, 0]


def _squeeze_fixture() -> pd.DataFrame:
    n = 115
    close = 100.0 + np.sin(np.arange(n)) * 0.03
    width = np.linspace(1.5, 0.08, n)
    open_ = np.r_[close[0], close[:-1]]
    high, low = np.maximum(close, open_) + width, np.minimum(close, open_) - width
    close[100:103], high[100:103], low[100:103] = [102.0, 100.7, 101.0], [102.2, 102.1, 101.2], [100.0, 100.0, 100.5]
    volume = np.full(n, 100.0)
    volume[100] = 1000.0
    bars = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume})
    frame = bars.loc[bars.index.repeat(16)].reset_index(drop=True)
    frame["date"] = pd.date_range("2024-01-01", periods=len(frame), freq="15min", tz="UTC")
    return frame


def test_squeeze_direct_and_retest_have_deterministic_positive_triggers():
    frame = _squeeze_fixture()
    params = {"expansion_x10": 10, "volume_ratio_x10": 10, "squeeze_pct": 85, "breakout_bps": 0}
    direct = analyze(frame, "BTC", "SqueezeExpansion", use_czsc=False, params=params)
    retest = analyze(frame, "BTC", "SqueezeExpansionRetest", use_czsc=False, params=params)
    assert direct.iloc[100 * 16 + 15]["enter_long"] == 1
    assert retest.iloc[100 * 16 + 15]["enter_long"] == 0
    assert retest.iloc[101 * 16 + 15]["enter_long"] == 1
    for result in (direct, retest):
        features = [c for c in result.columns if c.startswith("%-")]
        candidate = result["enter_long"].eq(1) & result["alert_eligible_B"]
        assert candidate.any()
        assert np.isfinite(result.loc[candidate, features].to_numpy()).all()


def test_gap_resets_pending_setups_indicators_and_stale_mappings():
    frame = _fixture(8000).drop(index=4998).reset_index(drop=True)
    start = pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(minutes=15 * 5008)
    tail = frame.loc[frame["date"] >= start].reset_index(drop=True)
    for strategy in STRATEGIES:
        full = analyze(frame, "BTC", strategy, use_czsc=False)
        isolated = analyze(tail, "BTC", strategy, use_czsc=False)
        actual = full.loc[full["date"] >= start].reset_index(drop=True)
        cols = ["trend", "enter_long", "enter_short"] + [c for c in isolated.columns if c.startswith("%-")]
        pd.testing.assert_frame_equal(actual[cols], isolated[cols])
        after_missing = full.loc[full["date"].between(frame.iloc[4998]["date"], start, inclusive="left")]
        assert after_missing["trend"].eq("flat").all()


def test_squeeze_trend_uses_latest_closed_daily_and_hourly_values():
    frame = _fixture(90 * 96)
    full = analyze(frame, "BTC", "SqueezeTrend4h", use_czsc=False)
    at = 81 * 96 - 1
    yesterday = frame.close.iloc[95:at:96]
    assert np.isclose(full.loc[at - 1, "%-distance_ma60_1d"], yesterday.iloc[-1] / yesterday.tail(60).mean() - 1)
    daily = frame.close.iloc[95:at + 1:96]
    assert np.isclose(full.loc[at, "%-distance_ma60_1d"], daily.iloc[-1] / daily.tail(60).mean() - 1)
    assert np.isclose(full.loc[at, "%-impulse_1h"], frame.close.iloc[at] / frame.open.iloc[at - 3] - 1)
    assert full.loc[at, "%-impulse_1h"] == full.loc[at + 3, "%-impulse_1h"]
    assert full.loc[at, "%-distance_ma60_1d"] == full.loc[at + 95, "%-distance_ma60_1d"]
