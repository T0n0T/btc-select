"""Causal and deterministic tests for the TrendState sampling ablation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_select_studies.trend_state.sampling import (
    MODES,
    causal_event_frame,
    cusum_events,
    select_training_rows,
)


def sample_features(size=48):
    index = pd.date_range("2024-01-01", periods=size, freq="4h", tz="UTC")
    close = 100 * np.exp(np.cumsum(np.linspace(-0.01, 0.012, size)))
    return pd.DataFrame({"close": close, "%-atr_pct_4h": 0.004}, index=index)


def sample_fit(size=120):
    index = pd.date_range("2023-01-01", periods=size, freq="4h", tz="UTC")
    return pd.DataFrame({"class": np.resize([0, 1, 2], size)}, index=index)


def test_cusum_is_causal_under_truncation_and_future_perturbation():
    frame = sample_features()
    cut = frame.index[24]
    changed = frame.copy()
    changed.loc[changed.index > cut, "close"] *= 1.85
    expected = cusum_events(frame).loc[:cut]
    pd.testing.assert_series_equal(expected, cusum_events(frame.loc[:cut]).loc[:cut])
    pd.testing.assert_series_equal(expected, cusum_events(changed).loc[:cut])


def test_sampling_modes_have_expected_sizes_and_weights():
    fit = sample_fit()
    x = sample_features(len(fit))
    x.index = fit.index
    structure = pd.Series(np.arange(len(x)) % 9 == 0, index=x.index)
    events = causal_event_frame(x, structure)
    plans = {}
    for mode in MODES:
        selected, weights, plan = select_training_rows(fit, mode, events, seed=42)
        plans[mode] = selected
        assert selected.is_monotonic_increasing and selected.is_unique
        assert fit.loc[selected, "class"].nunique() == 3
        if mode == "S5_weighted":
            assert weights is not None
            assert set(weights.unique()) == {1.0, 4.0}
            assert len(selected) == len(fit)
            assert plan.weight_max == 4.0
        else:
            assert weights is None
    assert len(plans["S1_every6"]) == len(plans["S2_random"])
    repeat, _, _ = select_training_rows(fit, "S2_random", events, seed=42)
    pd.testing.assert_index_equal(plans["S2_random"], repeat)
