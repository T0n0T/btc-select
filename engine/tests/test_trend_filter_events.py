"""Causality and state-gating tests for the TrendState event filters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_select_studies.trend_state.event_filters import (
    b2_events,
    gate_long_entries,
    gate_long_exits,
    gate_short_entries,
    directional_events,
    macd_events,
)

from test_trend_state import history


def test_b2_events_are_decision_aligned_and_causal():
    raw = history(140)
    full = b2_events(raw)
    assert not full.empty
    assert (full.index.minute == 0).all()
    assert (full.index.hour % 4 == 0).all()
    cut = full.index[len(full) // 2]
    prefix = b2_events(raw.loc[raw.date < cut])
    changed = raw.copy()
    changed.loc[changed.date >= cut, ["open", "high", "low", "close", "volume"]] *= 1.85
    perturbed = b2_events(changed)
    expected = full.loc[full.index <= cut]
    pd.testing.assert_frame_equal(expected, prefix.loc[prefix.index <= cut])
    pd.testing.assert_frame_equal(expected, perturbed.loc[perturbed.index <= cut])


def test_macd_events_reuse_strategy_and_are_causal():
    raw = history(140)
    full = macd_events(raw, "BTC")
    assert not full.empty
    cut = full.index[len(full) // 2]
    prefix = macd_events(raw.loc[raw.date < cut], "BTC")
    changed = raw.copy()
    changed.loc[changed.date >= cut, ["open", "high", "low", "close", "volume"]] *= 1.85
    perturbed = macd_events(changed, "BTC")
    expected = full.loc[full.index <= cut]
    pd.testing.assert_frame_equal(expected, prefix.loc[prefix.index <= cut])
    pd.testing.assert_frame_equal(expected, perturbed.loc[perturbed.index <= cut])


def test_directional_event_combinations_are_causal():
    raw = history(140)
    full = directional_events(raw, "BTC")
    assert full.index.is_monotonic_increasing
    cut = full.index[len(full) // 2]
    prefix = directional_events(raw.loc[raw.date < cut], "BTC")
    changed = raw.copy()
    changed.loc[changed.date >= cut, ["open", "high", "low", "close", "volume"]] *= 1.85
    perturbed = directional_events(changed, "BTC")
    expected = full.loc[full.index <= cut]
    pd.testing.assert_frame_equal(expected, prefix.loc[prefix.index <= cut])
    pd.testing.assert_frame_equal(expected, perturbed.loc[perturbed.index <= cut])


def test_gate_long_entries_blocks_unconfirmed_up_reversals():
    index = pd.date_range("2024-01-01", periods=8, freq="4h", tz="UTC")
    base = pd.Series([0, 1, 1, 0, -1, 1, 1, 0], index=index)
    event = pd.Series([False, False, True, False, False, False, True, False], index=index)
    actual = gate_long_entries(base, event)
    np.testing.assert_array_equal(actual, [0, 0, 1, 0, -1, 0, 1, 0])


def test_gate_long_entries_closes_down_before_blocked_up_entry():
    index = pd.date_range("2024-01-01", periods=4, freq="4h", tz="UTC")
    base = pd.Series([-1, 1, 1, 0], index=index)
    event = pd.Series([False, False, True, False], index=index)
    actual = gate_long_entries(base, event)
    np.testing.assert_array_equal(actual, [-1, 0, 1, 0])


def test_gate_long_exits_only_closes_up_legs():
    index = pd.date_range("2024-01-01", periods=5, freq="4h", tz="UTC")
    base = pd.Series([1, -1, 0, 1, -1], index=index)
    event = pd.Series([True, True, True, False, True], index=index)
    actual = gate_long_exits(base, event)
    np.testing.assert_array_equal(actual, [0, -1, 0, 1, -1])


def test_gate_short_entries_closes_up_before_blocked_down_entry():
    index = pd.date_range("2024-01-01", periods=4, freq="4h", tz="UTC")
    base = pd.Series([1, -1, -1, 0], index=index)
    event = pd.Series([False, False, True, False], index=index)
    actual = gate_short_entries(base, event)
    np.testing.assert_array_equal(actual, [1, 0, -1, 0])

