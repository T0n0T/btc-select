"""Causality, accounting, partial-TP, ratchet, and funding-sign tests for dual-side exit optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btc_select.runtime.candles import STEP
from btc_select_studies import exit_optimization as eopt
from btc_select_studies.trend_state.replay import COST


def _market(n: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {"date": dates, "open": 100.0, "high": 100.2, "low": 99.8, "close": 100.0, "volume": 10.0}
    )


def test_long_partial_tp_and_remaining_timeout_exact_cost_and_funding():
    raw = _market(160)
    # Entry bar 16 (open=100, atr=1.0). Bar 20 hits +2.5 ATR TP1 (high=103).
    # Timeout bar 16+95=111 closes at 105 -> 50% at +2.5%, 50% at +5.0% => gross = +3.75%.
    raw.loc[20, ["high", "close"]] = [103.0, 102.0]
    raw.loc[111, ["close", "high"]] = [105.0, 105.1]
    grid_4h = pd.date_range(raw.date.iloc[0], periods=10, freq="4h")
    funding = pd.Series(0.0, index=grid_4h)
    funding.iloc[1] = 0.0010  # before partial exit? bar 16=04:00, bar 20=05:00, funding[1] ends at 08:00 (AFTER partial!)
    funding.iloc[2] = 0.0020  # ends at 12:00 (after partial, before final timeout at 28:00)

    spec = eopt.ExitSpec("test_partial_b", "B", sl_atr=2.0, tp_atr=None, horizon_hours=24, partial_tp_atr=2.5, partial_frac=0.5)
    oc = eopt.simulate_exit_outcomes(raw, pd.DatetimeIndex([raw.date.iloc[16]]), np.array([1.0]), spec, funding_4h=funding)
    row = oc.iloc[0]
    assert row["reason"] == "timeout_after_partial"
    assert row["gross"] == pytest.approx(0.0375)
    # Total round-trip cost is strictly 2 * COST (no double-counting across partial legs!)
    assert row["net"] == pytest.approx(0.0375 - 2 * COST)
    assert row["double_cost_net"] == pytest.approx(0.0375 - 4 * COST)
    # Only the remaining 50% was open at 08:00 and 12:00 settlements => long pays 0.5 * 0.0030 = 0.0015
    assert row["funding"] == pytest.approx(0.0015)
    assert row["after_funding_net"] == pytest.approx(row["net"] - 0.0015)


def test_ratchet_never_uses_same_bar_high_to_tighten_same_bar_stop():
    raw = _market(120)
    # Entry bar 16 (open=100, atr=1.0). Ratchet triggers at +3.0 ATR -> raises SL to +0.5 ATR (100.5).
    # On bar 18, high touches 103.5 AND low touches 100.2 (below 100.5, above initial SL 98.0).
    # Because ratchet only arms AFTER bar 18's stop check, bar 18 must NOT be stopped at 100.5!
    # Then bar 19 dips to 100.3 -> NOW stopped at locked 100.5!
    raw.loc[18, ["open", "high", "low", "close"]] = [100.6, 103.5, 100.2, 101.0]
    raw.loc[19, ["open", "high", "low", "close"]] = [101.0, 101.2, 100.3, 100.4]
    spec = eopt.ExitSpec("test_ratchet_b", "B", sl_atr=2.0, tp_atr=None, horizon_hours=24, ratchet_trigger_atr=3.0, ratchet_lock_atr=0.5)
    oc = eopt.simulate_exit_outcomes(raw, pd.DatetimeIndex([raw.date.iloc[16]]), np.array([1.0]), spec)
    row = oc.iloc[0]
    assert row["reason"] == "ratchet_or_trail"
    assert row["end"] == raw.date.iloc[19] + STEP
    assert row["gross"] == pytest.approx(0.005)


def test_short_ratchet_and_sl_wins_tie_and_funding_received():
    raw = _market(120)
    # Short entry bar 16 (open=100, atr=1.0), SL=1.5 (101.5), TP=1.5 (98.5).
    # Bar 18 touches BOTH 101.6 (SL) and 98.0 (TP) -> conservative SL MUST win!
    raw.loc[18, ["open", "high", "low", "close"]] = [100.0, 101.6, 98.0, 99.0]
    spec = eopt.ExitSpec("test_s_tie", "S", sl_atr=1.5, tp_atr=1.5, horizon_hours=24)
    oc = eopt.simulate_exit_outcomes(raw, pd.DatetimeIndex([raw.date.iloc[16]]), np.array([1.0]), spec)
    assert oc.iloc[0]["reason"] == "stop"
    assert oc.iloc[0]["gross"] == pytest.approx(-0.015)

    # Short partial TP + funding received sign check
    raw2 = _market(160)
    raw2.loc[20, ["low", "close"]] = [98.0, 98.8]  # hits +1.5 ATR short TP1 (98.5)
    raw2.loc[111, ["close", "low"]] = [96.0, 95.9]  # timeout at 96 -> +4% on remaining 50%
    grid_4h = pd.date_range(raw2.date.iloc[0], periods=10, freq="4h")
    funding = pd.Series(0.0, index=grid_4h)
    funding.iloc[2] = 0.0020  # short RECEIVES 0.5 * 0.0020 = +0.0010
    spec_p = eopt.ExitSpec("test_s_part", "S", sl_atr=1.5, tp_atr=None, horizon_hours=24, partial_tp_atr=1.5, partial_frac=0.5)
    oc2 = eopt.simulate_exit_outcomes(raw2, pd.DatetimeIndex([raw2.date.iloc[16]]), np.array([1.0]), spec_p, funding_4h=funding)
    r2 = oc2.iloc[0]
    assert r2["gross"] == pytest.approx(0.5 * 0.015 + 0.5 * 0.04)
    assert r2["after_funding_net"] == pytest.approx(r2["net"] + 0.0010)
