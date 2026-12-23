"""Semantic parity, wave-state, gap-isolation, and point-in-time causality tests for macd_state_features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_select_studies import macd_state_features as msf


def test_incremental_pattern_tracker_matches_bruteforce_prefix() -> None:
    rng = np.random.default_rng(123)
    n = 140
    base = 100.0 + np.cumsum(rng.normal(0.0, 1.5, size=n))
    high = base + np.abs(rng.normal(1.0, 0.5, size=n))
    low = np.maximum(1.0, base - np.abs(rng.normal(1.0, 0.5, size=n)))
    close = np.clip(base, low, high)
    # Create multi-pulse positive and negative histogram segments including exact zeros.
    t = np.arange(n, dtype=np.float64)
    dif = 2.0 * np.sin(t / 7.0) + 0.7 * np.cos(t / 2.3)
    dea = 0.8 * np.sin(t / 7.0 - 0.5)
    dif[25] = dea[25]  # exact zero histogram
    dif[60] = dea[60]
    bars = pd.DataFrame({"high": high, "low": low, "close": close, "dif": dif, "dea": dea})

    tracker = msf._IncrementalPatternTracker(price_tolerance_ratio=0.002)
    for idx in range(n):
        inc_state, inc_divs = tracker.step(
            float(high[idx]), float(low[idx]), float(close[idx]), float(dif[idx]), float(dea[idx])
        )
        ref_state, ref_divs = msf.compute_macd_pattern_reference_single(
            bars.iloc[: idx + 1], price_tolerance_ratio=0.002
        )
        assert inc_state == ref_state, f"State mismatch at bar {idx}: {inc_state} vs {ref_state}"
        assert inc_divs == ref_divs, f"Div mismatch at bar {idx}: {inc_divs} vs {ref_divs}"


def test_neg_strengthening_and_top_divergences_semantics() -> None:
    # Negative histogram expands -> contracts -> re-expands past prior peak => neg_strengthening.
    h = np.array([105, 104, 103, 103, 102], dtype=np.float64)
    lo = np.array([100, 99, 98, 98.5, 97], dtype=np.float64)
    c = np.array([102, 101, 100, 101, 98], dtype=np.float64)
    # hist = 2*(dif-dea) = [-1.0, -2.0, -1.0, -1.2, -2.6]
    dea = np.zeros(5, dtype=np.float64)
    dif = np.array([-0.5, -1.0, -0.5, -0.6, -1.3], dtype=np.float64)

    pt = msf._IncrementalPatternTracker(price_tolerance_ratio=0.002)
    states = [pt.step(float(h[i]), float(lo[i]), float(c[i]), float(dif[i]), float(dea[i]))[0] for i in range(5)]
    assert states[1] == "neg_expanding"
    assert states[2] == "neg_contracting"
    assert states[3] == "neg_expanding"
    assert states[4] == "neg_strengthening"

    # Cross-segment top divergence: pos segment (high=100, hist=2.0, dif=1.0) -> neg -> pos (high=105, hist=1.0, dif=0.6)
    pt2 = msf._IncrementalPatternTracker(price_tolerance_ratio=0.002)
    seq = [
        (100.0, 95.0, 98.0, 1.0, 0.0),   # pos, hist=2.0
        (97.0, 92.0, 94.0, -0.5, 0.0),   # neg, hist=-1.0
        (105.0, 96.0, 103.0, 0.6, 0.1),  # pos, hist=1.0 (lower hist & dif, higher high!)
    ]
    _, divs = [pt2.step(*row) for row in seq][-1]
    assert ("cross_top", "hist", "confirmed") in divs
    assert ("cross_top", "dif", "confirmed") in divs

    # Same-segment suspected top divergence within 0.2% price tolerance (100.0 -> 99.9)
    pt3 = msf._IncrementalPatternTracker(price_tolerance_ratio=0.002)
    seq3 = [
        (100.0, 95.0, 98.0, 1.0, 0.0),   # pulse 1: hist=2.0, high=100.0
        (99.0, 95.0, 97.0, 0.4, 0.0),    # contract: hist=0.8
        (99.9, 96.0, 98.5, 0.6, 0.0),    # pulse 2: hist=1.2 < 2.0, high=99.9 (-0.1% within 0.2%)
    ]
    _, divs3 = [pt3.step(*row) for row in seq3][-1]
    assert ("same_top", "hist", "suspected") in divs3
    assert ("same_top", "dif", "suspected") in divs3


def test_wave_machine_pre_odd_adjusting_and_underwater_reset() -> None:
    wm = msf._IncrementalWaveMachine()
    # Prior completed positive wave underwater sets h, then DEA crosses above 0 -> pre_wave1_pushing,
    # fails to beat baseline_h and dead-crosses -> pre_odd_adjusting (pub state).
    pairs = [
        (-2.0, -1.0),  # hist -2
        (-0.5, -1.0),  # hist +1 (pos start)
        (-0.1, -0.9),  # hist +1.6 (peak h=1.6)
        (-0.8, -0.7),  # hist -0.2 (completed pos segment)
        (0.5, 0.1),    # dea crosses > 0 => pre_wave1_pushing, baseline_h=1.6, hist=+0.8
        (0.3, 0.15),   # hist +0.3
        (0.1, 0.2),    # hist -0.2 dead cross while dea > 0 => pre_odd_adjusting!
        (-0.5, -0.1),  # dea crosses <= 0 => waiting_underwater reset
    ]
    out = [wm.step(d, e) for d, e in pairs]
    assert out[4][0] == "pre_wave1_pushing"
    assert out[4][2] == 1  # pending_wave_index == 1
    assert out[6][0] == "pre_odd_adjusting"
    assert out[7][0] == "waiting_underwater"
    assert out[7][1] == 0


def test_build_ma144_stage_a_features_causality_truncation_and_perturbation() -> None:
    rng = np.random.default_rng(77)
    n_15m = 9600  # 100 days of contiguous 15m bars -> ample 4h/1d history for MACD & CZSC
    dates = pd.date_range("2022-01-01 00:00", periods=n_15m, freq="15min", tz="UTC")
    t = np.arange(n_15m, dtype=np.float64)
    wave = 0.08 * np.sin(2.0 * np.pi * t / 1200.0) + 0.04 * np.cos(2.0 * np.pi * t / 300.0)
    close = 25000.0 * np.exp(wave + np.cumsum(rng.normal(0.0, 0.0012, size=n_15m)))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0.002, 0.0008, size=n_15m))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    vol = 100.0 * np.exp(rng.normal(0.0, 0.3, size=n_15m))
    raw = pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close, "volume": vol})

    def _run_slice(df_15m: pd.DataFrame) -> pd.DataFrame:
        bars_1h = msf.aggregate(df_15m, "1h").reset_index(drop=True)
        dec_1h = pd.DatetimeIndex(bars_1h["date"] + pd.Timedelta(hours=1), name="decision")
        return msf.build_ma144_stage_a_features(
            df_15m, dec_1h, bars_1h, bars_1h["close"].to_numpy(dtype=np.float64), symbol="SYNTH_CAUSAL"
        )

    full_df = _run_slice(raw)
    # Pick a completed UTC 4h-aligned decision timestamp ~75% into the frame.
    target_idx = (n_15m * 3) // 4
    target_close = pd.Timestamp(raw["date"].iloc[target_idx]) + pd.Timedelta(minutes=15)
    target_close = target_close.floor("1h")
    cutoff = (raw["date"] + pd.Timedelta(minutes=15)) <= target_close

    trunc_df = _run_slice(raw.loc[cutoff].copy().reset_index(drop=True))
    pert = raw.copy()
    after = ~cutoff
    assert after.any()
    for col in ("open", "high", "low", "close"):
        pert.loc[after, col] = pert.loc[after, col] * 1.85
    pert.loc[after, "volume"] = pert.loc[after, "volume"] * 2.5
    pert_df = _run_slice(pert)

    # Compare every single numeric feature at target_close bitwise (allowing NaN==NaN).
    for col in full_df.columns:
        vf = float(full_df.loc[target_close, col])
        vt = float(trunc_df.loc[target_close, col])
        vp = float(pert_df.loc[target_close, col])
        if np.isnan(vf):
            assert np.isnan(vt) and np.isnan(vp), f"NaN mismatch on {col}"
        else:
            assert vf == vt == vp, f"Causality leak on {col}: full={vf}, trunc={vt}, pert={vp}"
