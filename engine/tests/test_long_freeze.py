"""Causality, purge, native JSON reload parity, and engine-config validation tests for Long freeze."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_select.ml.experiment_config import resolve_config
from btc_select_studies import long_freeze as lfreeze


def _synthetic_deep_wave_15m(n_bars: int = 18000, seed: int = 7) -> pd.DataFrame:
    """Create contiguous 15m OHLCV with repeated deep drawdowns & recoveries so deep MACD fires often."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01 00:00", periods=n_bars, freq="15min", tz="UTC")
    t = np.arange(n_bars, dtype=np.float64)
    # Multi-frequency cycles create clean underwater MACD troughs and rebounds.
    wave = (
        0.11 * np.sin(2.0 * np.pi * t / 900.0)
        + 0.06 * np.sin(2.0 * np.pi * t / 320.0)
        + 0.03 * np.cos(2.0 * np.pi * t / 140.0)
    )
    noise = np.cumsum(rng.normal(0.0, 0.0018, size=n_bars))
    close = 30000.0 * np.exp(wave + 0.12 * noise)
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0.0025, 0.001, size=n_bars))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    vol = 100.0 * np.exp(rng.normal(0.0, 0.35, size=n_bars))
    return pd.DataFrame(
        {"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol}
    )


def test_agent_experiment_configs_validate_with_engine() -> None:
    cfg14 = lfreeze.build_agent_experiment_config(slippage_bps=2.0)
    cfg0 = lfreeze.build_agent_experiment_config(slippage_bps=0.0)
    for cfg in (cfg14, cfg0):
        re_resolved = resolve_config(cfg, strategy="Macd4hDeepReversal")
        assert re_resolved["strategy"] == "Macd4hDeepReversal"
        assert re_resolved["features"]["czsc"] is False
        assert re_resolved["features"]["include"] == list(lfreeze.FROZEN_FEATURES)
        assert re_resolved["windows"] == ["full"]
        assert re_resolved["search"]["strategy_trials"] == 0
        assert re_resolved["search"]["xgb_trials"] == {"B": 0, "S": 0}
        assert re_resolved["strategy_params"] == lfreeze.FROZEN_STRATEGY_PARAMS
        assert re_resolved["xgb"]["B"] == lfreeze.FROZEN_XGB_PARAMS


def test_frozen_bundle_roundtrip_strict_purge_and_causality(tmp_path) -> None:
    raw = _synthetic_deep_wave_15m(n_bars=40000, seed=11)
    # Split at bar 32000 as pre-sealed boundary; bars >= 32000 act as unseen future data.
    boundary = pd.Timestamp(raw["date"].iloc[32000])
    pre_sealed = raw.iloc[:32000].copy().reset_index(drop=True)

    bundle = lfreeze.fit_frozen_long_bundle(pre_sealed, boundary, seeds=(42, 43))
    audit = bundle["training_audit"]
    assert pd.Timestamp(audit["latest_train_settlement_utc"]) < boundary
    for blk in bundle["calibration"]["oof_blocks"]:
        assert pd.Timestamp(blk["latest_fit_settlement"]) < pd.Timestamp(blk["block_start"])

    bdir = tmp_path / "frozen_model"
    lfreeze.save_frozen_bundle(bundle, bdir)
    parity = lfreeze.verify_frozen_bundle(bdir)
    assert max(parity.values()) <= lfreeze.PARITY_ATOL

    # Point-in-time causality test on unseen future bars:
    # Truncating or perturbing strictly after decision bar `t` must leave p_B & alert_B55 bitwise identical.
    full_scored = lfreeze.score_frozen_long_frame(raw, bdir)
    post_cands = full_scored.loc[(full_scored.index >= boundary) & full_scored["enter_long"].eq(1)]
    assert len(post_cands) >= 1, "Expected at least one synthetic post-boundary candidate"

    target_decision = pd.Timestamp(post_cands.index[0])
    # Exact 15m rows up to and including the bar closing at target_decision: date + 15m <= target_decision
    cutoff_mask = (raw["date"] + pd.Timedelta(minutes=15)) <= target_decision
    trunc_raw = raw.loc[cutoff_mask].copy().reset_index(drop=True)
    trunc_scored = lfreeze.score_frozen_long_frame(trunc_raw, bdir)

    pert_raw = raw.copy()
    after_mask = ~cutoff_mask
    assert after_mask.any()
    for col in ("open", "high", "low", "close"):
        pert_raw.loc[after_mask, col] = pert_raw.loc[after_mask, col] * 1.85
    pert_raw.loc[after_mask, "volume"] = pert_raw.loc[after_mask, "volume"] * 3.1
    pert_scored = lfreeze.score_frozen_long_frame(pert_raw, bdir)

    for col in ("enter_long", "raw_p_B", "p_B", "alert_B55", *lfreeze.FROZEN_FEATURES):
        v_full = full_scored.loc[target_decision, col]
        v_trunc = trunc_scored.loc[target_decision, col]
        v_pert = pert_scored.loc[target_decision, col]
        assert v_full == v_trunc == v_pert, f"Causality mismatch on {col}: {v_full} vs {v_trunc} vs {v_pert}"
