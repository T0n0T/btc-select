"""Causality, calibration, and accounting tests for the long-side optimization study."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btc_select.runtime.candles import STEP
from btc_select_studies import long_optimization as opt
from test_macd_deep_reversal_strategy import _synthetic_15m


def test_extended_features_are_point_in_time_causal():
    raw = _synthetic_15m()
    boundary = raw.date.iloc[-1] + STEP
    full, base = opt.prepare_extended(raw, boundary)
    cands = full.index[full.enter_long.eq(1)]
    assert len(cands) >= 2
    t = cands[-1]

    prefix, _ = opt.prepare_extended(raw.loc[raw.date < t].reset_index(drop=True), t)
    changed = raw.copy()
    changed.loc[changed.date >= t, ["open", "high", "low", "close", "volume"]] *= 1.75
    perturbed, _ = opt.prepare_extended(changed, boundary)

    check_cols = base + opt.ENGULF4H_COLS + opt.ABSORB_MORPH4H_COLS + opt.MTF_ABSORB_COLS
    pd.testing.assert_frame_equal(full.loc[:t, check_cols], prefix.loc[:t, check_cols], check_exact=True)
    pd.testing.assert_frame_equal(full.loc[:t, check_cols], perturbed.loc[:t, check_cols], check_exact=True)


def test_forward_purged_oof_never_uses_future_or_unsettled_samples():
    t0 = pd.Timestamp("2023-01-01", tz="UTC")
    dates = pd.date_range(t0, periods=60, freq="4D")
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "date": dates - STEP,
            "label_B": rng.integers(0, 2, size=60).astype(float),
            "%-f1": rng.normal(size=60),
            "%-f2": rng.normal(size=60),
        },
        index=dates,
    )
    p_oof, y_oof, blocks = opt._forward_purged_oof_probs(
        df,
        ["%-f1", "%-f2"],
        opt.XGB_SHALLOW,
        (42,),
    )
    assert len(p_oof) == len(y_oof) and len(p_oof) >= 20
    assert len(blocks) >= 3
    for blk in blocks:
        assert blk["latest_fit_settlement"] < blk["block_start"]


def test_prior_anchored_calibrator_is_strictly_monotonic_and_anchored():
    rng = np.random.default_rng(42)
    raw_p = np.linspace(0.1, 0.9, 40)
    y = (raw_p > 0.5).astype(int)
    cal = opt.PriorAnchoredCalibrator().fit_from_probs(raw_p, y, prior=0.55)
    out = cal.transform_probs(raw_p)
    assert np.all(np.diff(out) > 0.0)
    assert cal.min_slope <= cal.slope <= cal.max_slope
    # Constant raw input maps exactly to prior.
    const_cal = opt.PriorAnchoredCalibrator().fit_from_probs(np.full(20, 0.5), rng.integers(0, 2, 20), prior=0.62)
    assert const_cal.transform_probs(np.array([0.5]))[0] == pytest.approx(0.62, abs=1e-6)
