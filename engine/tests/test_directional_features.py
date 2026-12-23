"""Causality and timeframe-alignment tests for directional event features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btc_select_studies.trend_state.directional_features import (
    directional_event_features,
)
from btc_select_studies.trend_state.features import features
from test_trend_state import history


def _features(raw: pd.DataFrame, boundary: pd.Timestamp):
    x = features(raw, boundary)
    return x, directional_event_features(raw, "BTC-USDT-SWAP", x.index, ("15m", "1h", "4h"))[0]


def test_event_columns_are_independent_and_decision_aligned():
    raw = history(90)
    boundary = raw.date.iloc[-1] + pd.Timedelta(minutes=15)
    x, events = _features(raw, boundary)
    assert events.index.equals(x.index)
    assert list(events.columns) == [
        "%-direction_event_B_15m",
        "%-direction_event_S_15m",
        "%-direction_event_B_1h",
        "%-direction_event_S_1h",
        "%-direction_event_B_4h",
        "%-direction_event_S_4h",
    ]
    assert set(np.unique(events.to_numpy())) <= {0.0, 1.0}
    assert (events.index.hour % 4 == 0).all()
    assert (events.index.minute == 0).all()


def test_event_features_are_causal_under_truncation_and_future_perturbation():
    raw = history(100)
    boundary = raw.date.iloc[-1] + pd.Timedelta(minutes=15)
    base_x, base_events = _features(raw, boundary)
    cut = base_x.index[len(base_x) // 2]

    prefix = raw.loc[raw.date < cut].copy()
    prefix_x, prefix_events = _features(prefix, cut)
    changed = raw.copy()
    changed.loc[changed.date >= cut, ["open", "high", "low", "close", "volume"]] *= 1.85
    changed_x, changed_events = _features(changed, boundary)

    expected = base_events.loc[:cut]
    pd.testing.assert_frame_equal(expected, prefix_events.loc[:cut], check_exact=True)
    pd.testing.assert_frame_equal(expected, changed_events.loc[:cut], check_exact=True)
    assert prefix_x.index[-1] == cut
    assert changed_x.index.equals(base_x.index)


def test_one_minute_features_fail_closed_without_real_minute_source():
    raw = history(90)
    boundary = raw.date.iloc[-1] + pd.Timedelta(minutes=15)
    x = features(raw, boundary)
    with pytest.raises(ValueError, match="genuine 1m"):
        directional_event_features(raw, "BTC-USDT-SWAP", x.index, ("1m",))
