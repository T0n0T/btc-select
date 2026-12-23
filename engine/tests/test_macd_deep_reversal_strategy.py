"""Causal closed-bar, gap-isolation, and parameter contracts for Macd4hDeepReversal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_select import BUILTIN_STRATEGIES
from btc_select.ml.experiment_config import resolve_config
from btc_select.ml.signals import WAVE_LABEL_VERSION
from btc_select.strategies.loader import analyze, default_params, param_space, strategy_label_mode


def _synthetic_15m(n_bars: int = 8000, seed: int = 19) -> pd.DataFrame:
    """Create a realistic trending + multi-crash 15m OHLCV series (~83 days)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 14.0 * np.pi, n_bars)
    # Multi-scale sine waves + sharp crash dips + noise so deep underwater MACD waves trigger cleanly
    drift = 0.08 * np.sin(t) + 0.05 * np.sin(2.3 * t + 0.7)
    shocks = rng.normal(0.0, 0.0022, n_bars)
    log_p = np.log(40_000.0) + drift + np.cumsum(shocks)
    # Inject a two-stage crash around bar 5200..5500 to test re-arming on a deeper trough
    if n_bars > 5600:
        log_p[5200:5260] -= np.linspace(0.0, 0.09, 60)
        log_p[5260:5310] -= 0.075
        log_p[5310:5380] -= np.linspace(0.075, 0.19, 70)
        log_p[5380:5560] -= np.linspace(0.19, 0.08, 180)
        log_p[5560:] -= 0.08
    close = np.exp(log_p)
    opens = np.r_[close[0], close[:-1]]
    high = np.maximum(opens, close) * (1.0 + rng.uniform(0.0005, 0.0035, n_bars))
    low = np.minimum(opens, close) * (1.0 - rng.uniform(0.0005, 0.0035, n_bars))
    vol = rng.uniform(40.0, 220.0, n_bars)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n_bars, freq="15min", tz="UTC"),
            "open": opens,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
        }
    )


def test_registration_metadata_and_config_resolution():
    assert "Macd4hDeepReversal" in BUILTIN_STRATEGIES
    assert strategy_label_mode("Macd4hDeepReversal") == WAVE_LABEL_VERSION
    space = param_space("Macd4hDeepReversal")
    defaults = default_params("Macd4hDeepReversal")
    assert set(space) == {"dea_rank_max_pct", "require_dif_deep", "min_trough_bps", "min_shrink_bars"}
    assert defaults["dea_rank_max_pct"] == 35
    assert defaults["require_dif_deep"] == 1
    assert defaults["min_trough_bps"] == 30
    assert defaults["min_shrink_bars"] == 1

    cfg = resolve_config(
        {"strategy_params": {"dea_rank_max_pct": 25, "min_trough_bps": 40}},
        strategy="Macd4hDeepReversal",
    )
    assert cfg["strategy_params"]["dea_rank_max_pct"] == 25
    assert cfg["strategy_params"]["min_trough_bps"] == 40


def test_empty_and_short_frames_do_not_crash():
    empty = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]).astype(
        {"date": "datetime64[ns, UTC]"}
    )
    out_empty = analyze(empty, "BTC", "Macd4hDeepReversal", use_czsc=False)
    assert len(out_empty) == 0
    assert "enter_long" in out_empty.columns and "enter_short" in out_empty.columns

    short = _synthetic_15m(200)
    out_short = analyze(short, "BTC", "Macd4hDeepReversal", use_czsc=False)
    assert len(out_short) == len(short)
    assert out_short["enter_long"].sum() == 0
    assert out_short["enter_short"].sum() == 0


def test_signals_align_to_exact_4h_close_long_only_and_finite_features():
    frame = _synthetic_15m(8000)
    res = analyze(frame, "BTC", "Macd4hDeepReversal", use_czsc=False)

    assert res["enter_short"].eq(0).all()
    long_mask = res["enter_long"].eq(1)
    assert int(long_mask.sum()) >= 2

    # Every signal must fire strictly on the 15m bar closing a 4h UTC candle
    decision = res.loc[long_mask, "date"] + pd.Timedelta(minutes=15)
    assert decision.dt.floor("4h").equals(decision)

    # Every long signal must occur inside trend == "down" (alert_eligible_B == True)
    assert res.loc[long_mask, "trend"].eq("down").all()
    assert res.loc[long_mask, "alert_eligible_B"].all()

    # All strategy %- features must be finite on candidate rows (no silent drop in training)
    feat_cols = [c for c in res.columns if c.startswith("%-")]
    assert len(feat_cols) == 33
    assert np.isfinite(res.loc[long_mask, feat_cols].to_numpy(dtype=np.float64)).all()


def test_strict_point_in_time_causality_truncation_and_perturbation():
    frame = _synthetic_15m(7000)
    cut = 5450
    full = analyze(frame, "BTC", "Macd4hDeepReversal", use_czsc=False)
    cols = ["trend", "enter_long", "enter_short"] + [c for c in full.columns if c.startswith("%-")]

    # 1. Exact prefix truncation check
    prefix = analyze(frame.iloc[:cut].copy(), "BTC", "Macd4hDeepReversal", use_czsc=False)
    pd.testing.assert_frame_equal(full.iloc[:cut][cols], prefix[cols])

    # 2. Extreme future perturbation check (must not alter any bar < cut)
    perturbed = frame.copy()
    perturbed.loc[cut:, ["open", "high", "low", "close"]] *= 1.85
    perturbed.loc[cut:, "volume"] *= 4.0
    pert_res = analyze(perturbed, "BTC", "Macd4hDeepReversal", use_czsc=False)
    pd.testing.assert_frame_equal(full.iloc[:cut][cols], pert_res.iloc[:cut][cols])


def test_missing_candle_gap_never_bridges_or_repaints():
    frame = _synthetic_15m(6000)
    broken = frame.drop(index=3001).reset_index(drop=True)
    out = analyze(broken, "BTC", "Macd4hDeepReversal", use_czsc=False)
    cols = ["trend", "enter_long", "enter_short"] + [c for c in out.columns if c.startswith("%-")]

    # Gap starts at index 3001 (missing 15m bar); next complete 4h bucket starts at 3008 (multiple of 16)
    next_day_start = frame["date"].iloc[3072]  # clean 1d boundary after gap (3072 = 32 * 96)
    tail = analyze(
        broken.loc[broken["date"] >= next_day_start].reset_index(drop=True),
        "BTC",
        "Macd4hDeepReversal",
        use_czsc=False,
    )
    # 4h/1h/1d segments restarted independently after the gap; trend inside incomplete 4h bar is flat
    gap_4h_end = frame["date"].iloc[3008]
    assert out.loc[out["date"].between(frame["date"].iloc[3002], gap_4h_end, inclusive="left"), "trend"].eq("flat").all()
    assert len(tail) == int((out["date"] >= next_day_start).sum())
    assert set(cols).issubset(tail.columns)


def test_rearm_new_trough_controls_multi_leg_signals():
    frame = _synthetic_15m(8000)
    r1 = analyze(
        frame,
        "BTC",
        "Macd4hDeepReversal",
        use_czsc=False,
        params={"dea_rank_max_pct": 50, "require_dif_deep": 0, "min_trough_bps": 20, "rearm_new_trough": 1},
    )
    r0 = analyze(
        frame,
        "BTC",
        "Macd4hDeepReversal",
        use_czsc=False,
        params={"dea_rank_max_pct": 50, "require_dif_deep": 0, "min_trough_bps": 20, "rearm_new_trough": 0},
    )
    assert int(r1["enter_long"].sum()) >= int(r0["enter_long"].sum())
    # Every signal emitted with rearm=0 must also appear with rearm=1
    assert r1.loc[r0["enter_long"].eq(1), "enter_long"].eq(1).all()
