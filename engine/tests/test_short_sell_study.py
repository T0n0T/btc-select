"""Causality, stop-loss execution, funding-sign, overlap, and matched-random tests for short_sell_study."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btc_select.runtime.candles import STEP
from btc_select_studies import short_sell_metrics as smet
from btc_select_studies import short_sell_study as sstudy
from test_macd_deep_reversal_strategy import _synthetic_15m


def test_short_tables_point_in_time_causal_across_15m_1h_4h():
    raw = _synthetic_15m(2600)
    boundary = raw.date.iloc[-1] + STEP
    full = sstudy.build_timeframe_tables(raw, boundary)

    # Choose a UTC 4h boundary well after warmup so 15m, 1h, and 4h all align at t.
    t = full["4h"].index[-10]
    raw_prefix = raw.loc[raw.date < t].reset_index(drop=True)
    prefix = sstudy.build_timeframe_tables(raw_prefix, t)

    changed = raw.copy()
    changed.loc[changed.date >= t, ["open", "high", "low", "close", "volume"]] *= 1.65
    perturbed = sstudy.build_timeframe_tables(changed, boundary)

    for tf in ("15m", "1h", "4h"):
        pd.testing.assert_frame_equal(full[tf].loc[:t], prefix[tf].loc[:t], check_exact=True)
        pd.testing.assert_frame_equal(full[tf].loc[:t], perturbed[tf].loc[:t], check_exact=True)


def _flat_market(periods: int = 320) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=periods, freq="15min", tz="UTC")
    return pd.DataFrame(
        {"date": dates, "open": 100.0, "high": 100.2, "low": 99.8, "close": 100.0, "volume": 10.0}
    )


def test_short_stop_loss_gap_through_and_intrabar_conservative_fill():
    raw = _flat_market(200)
    # Entry at bar 16 (open=100.0), atr_4h=1.0, sl_atr=1.5 -> stop_price=101.5.
    # Bar 20 gaps open to 102.4 -> must exit at worse open 102.4 (stop_gap), NOT 101.5!
    raw.loc[20, ["open", "high", "low", "close"]] = [102.4, 102.8, 102.0, 102.1]
    dec = pd.DatetimeIndex([raw.date.iloc[16]])
    oc = smet.simulate_short_outcomes(raw, dec, np.array([1.0]), sl_atr=1.5, horizon_hours=24)
    row = oc.iloc[0]
    assert row["reason"] == "stop_gap"
    assert row["exit"] == pytest.approx(102.4)
    assert row["gross"] == pytest.approx((100.0 - 102.4) / 100.0)
    assert row["net"] == pytest.approx((100.0 - 102.4) / 100.0 - 2 * smet.COST)
    assert row["double_cost_net"] == pytest.approx((100.0 - 102.4) / 100.0 - 4 * smet.COST)
    assert row["label_S"] == 0.0
    assert row["end"] == raw.date.iloc[20] + STEP

    # Intrabar stop hit (open < stop_price <= high) fills at exact stop_price.
    raw2 = _flat_market(200)
    raw2.loc[18, ["open", "high", "low", "close"]] = [100.5, 101.9, 98.0, 98.5]
    oc2 = smet.simulate_short_outcomes(raw2, dec, np.array([1.0]), sl_atr=1.5, horizon_hours=24)
    row2 = oc2.iloc[0]
    assert row2["reason"] == "stop"
    assert row2["exit"] == pytest.approx(101.5)
    assert row2["gross"] == pytest.approx(-0.015)
    assert row2["end"] == raw2.date.iloc[18] + STEP


def test_short_timeout_profit_and_funding_sign_received_by_short():
    raw = _flat_market(200)
    # 24h = 96 bars -> entry bar 16, last bar 111. Price drops to 97.0 -> +3% short gross profit.
    raw.loc[16 + 95, ["open", "high", "low", "close"]] = [97.2, 97.5, 96.8, 97.0]
    dec = pd.DatetimeIndex([raw.date.iloc[16]])
    grid_4h = pd.date_range(raw.date.iloc[0], periods=10, freq="4h")
    # Positive funding rate means longs pay shorts -> short RECEIVES +funding!
    funding = pd.Series(0.0, index=grid_4h)
    funding.iloc[1] = 0.0005  # settled inside (entry, exit]
    funding.iloc[3] = 0.0003  # settled inside (entry, exit]
    funding.iloc[7] = 0.0100  # after exit -> must NOT be counted

    oc = smet.simulate_short_outcomes(raw, dec, np.array([1.0]), sl_atr=2.0, horizon_hours=24, funding_4h=funding)
    row = oc.iloc[0]
    assert row["reason"] == "timeout"
    assert row["gross"] == pytest.approx(0.03)
    assert row["net"] == pytest.approx(0.03 - 2 * smet.COST)
    assert row["label_S"] == 1.0
    assert row["funding"] == pytest.approx(0.0008)
    assert row["after_funding_net"] == pytest.approx(row["net"] + 0.0008)


def test_single_position_overlap_and_post_stop_reentry_and_terminal_purge():
    t0 = pd.Timestamp("2025-01-01 00:00", tz="UTC")
    idx = pd.date_range(t0, periods=6, freq="4h")
    # Trade 0 exits at t0+8h (idx[2]). Signal at idx[1] overlaps -> skipped.
    # Signal at idx[2] is right at exit_ts -> allowed to re-enter!
    # Signal at idx[5] has horizon 24h exceeding boundary idx[5]+4h -> terminal_purged!
    outcomes = pd.DataFrame(
        {
            "end": [idx[2], idx[3], idx[4], idx[5], idx[5] + pd.Timedelta(hours=4), idx[5] + pd.Timedelta(hours=24)],
            "net": [0.01, 0.02, -0.01, 0.03, 0.02, 0.01],
            "gross": [0.0114, 0.0214, -0.0086, 0.0314, 0.0214, 0.0114],
            "double_cost_net": [0.0086, 0.0186, -0.0114, 0.0286, 0.0186, 0.0086],
            "label_S": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            "reason": ["stop", "timeout", "stop", "timeout", "timeout", "timeout"],
            "hold_hours": [8.0, 8.0, 8.0, 8.0, 8.0, 24.0],
        },
        index=idx,
    )
    mask = pd.Series([True, True, True, False, False, True], index=idx)
    boundary = idx[5] + pd.Timedelta(hours=12)
    trades, counts = smet.single_position_replay(
        outcomes, mask, max_horizon=pd.Timedelta(hours=24), boundary=boundary
    )
    assert trades.index.tolist() == [idx[0], idx[2]]
    assert counts["skipped_overlap"] == 1
    assert counts["terminal_purged"] == 1
    assert counts["executed_trades"] == 2


def test_r1_chronological_random_has_no_duration_packing_bias():
    # Half of bars are short-duration stop-losses (-2%, 4h), half are long-duration wins (+2%, 72h).
    # True unconditional per-trade mean is 0.0; greedy interval packing would severely over-sample -2%!
    raw = _flat_market(2000)
    idx = pd.date_range(raw.date.iloc[0], periods=450, freq="1h", tz="UTC")
    rng = np.random.default_rng(123)
    is_win = rng.random(len(idx)) < 0.5
    ends = [t + pd.Timedelta(hours=72 if w else 4) for t, w in zip(idx, is_win, strict=True)]
    nets = np.where(is_win, 0.02, -0.02)
    pool = pd.DataFrame({"end": ends, "net": nets}, index=idx)
    # Create a chronological single-position replay taking every available entry (dense).
    trades, _ = smet.single_position_replay(
        pool, pd.Series(True, index=idx), max_horizon=pd.Timedelta(hours=72), boundary=idx[-1] + pd.Timedelta(hours=72)
    )
    res = smet.matched_replay_random(trades, pool, raw, idx[0], idx[-1] + pd.Timedelta(hours=72), draws=200, seed=42)
    assert res is not None
    # Unbiased chronological R1 mean must stay near 0 (within ±50 bp), never biased to -100+ bp!
    assert abs(res["r1_same_sl_random"]["random_trade_mean_bp"]) < 50.0

