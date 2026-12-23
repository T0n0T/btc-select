"""Point-in-time truncation and 1.85x future perturbation causality tests for Stage B 4h breakdown features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_select_studies import short_stage_b_breakdown as ssb


def _synthetic_15m(n_bars: int = 12000, seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01 00:00", periods=n_bars, freq="15min", tz="UTC")
    t = np.arange(n_bars, dtype=np.float64)
    wave = 0.09 * np.sin(2.0 * np.pi * t / 1400.0) + 0.05 * np.cos(2.0 * np.pi * t / 360.0)
    close = 30000.0 * np.exp(wave + np.cumsum(rng.normal(0.0, 0.0014, size=n_bars)))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0.0022, 0.0009, size=n_bars))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    vol = 120.0 * np.exp(rng.normal(0.0, 0.35, size=n_bars))
    return pd.DataFrame(
        {"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol}
    )


def test_stage_b_4h_features_and_pools_are_strictly_causal() -> None:
    raw = _synthetic_15m(n_bars=12000, seed=31)
    boundary = pd.Timestamp(raw["date"].iloc[-1]) + pd.Timedelta(minutes=15)
    target_close = (pd.Timestamp(raw["date"].iloc[9000]) + pd.Timedelta(minutes=15)).floor("4h")
    cutoff = (raw["date"] + pd.Timedelta(minutes=15)) <= target_close

    trunc_raw = raw.loc[cutoff].copy().reset_index(drop=True)
    pert_raw = raw.copy()
    after = ~cutoff
    assert after.any()
    for col in ("open", "high", "low", "close"):
        pert_raw.loc[after, col] = pert_raw.loc[after, col] * 1.85
    pert_raw.loc[after, "volume"] = pert_raw.loc[after, "volume"] * 2.9

    full_tbl = ssb.build_4h_stage_b_table(raw, boundary)
    trunc_tbl = ssb.build_4h_stage_b_table(trunc_raw, target_close)
    pert_tbl = ssb.build_4h_stage_b_table(pert_raw, boundary)

    check_cols = sorted(
        set(
            ssb.BASE12_4H
            + ssb.STRUCT_CZSC_6
            + ssb.MACD_STATE_6
            + ssb.BREAK_CONT_6
            + ssb.MACD_DIV_4
            + ssb.NULL_6
            + [ec for _, ec in ssb.POOL_CATALOG]
        )
    )
    for col in check_cols:
        vf = full_tbl.loc[target_close, col]
        vt = trunc_tbl.loc[target_close, col]
        vp = pert_tbl.loc[target_close, col]
        if pd.isna(vf):
            assert pd.isna(vt) and pd.isna(vp), f"NaN mismatch on {col}"
        else:
            assert vf == vt == vp, f"Causality leak on {col}: full={vf}, trunc={vt}, pert={vp}"
