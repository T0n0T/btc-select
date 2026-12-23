"""Short-side 'Sell Event + Stop Loss' study: causal events, continuous factors, and independent past-only S models.

Separates 15m, 1h, and 4h sell events cleanly, adds explicit 1h/4h directional confluence,
computes causal MACD high-water/waveform/volume/sell-margin factors without assuming long-side
symmetry, and provides both Stage 1 rule+SL walk-forward evaluation and Stage 2 independent
past-only S models (hard-gated vs dense continuous) aligned to the TrendState component contract.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import talib
import xgboost as xgb

from btc_select.ml.training_models import _MonotonicPlattCalibrator
from btc_select.ml.validation import compute_brier
from btc_select.runtime.candles import STEP, aggregate
from btc_select.strategies.loader import analyze
from btc_select.strategies.utils import _safe_div, _talib_or_nan

from . import long_optimization as lopt
from . import short_sell_metrics as smet
from .trend_state.data import BAR, validate_history
from .trend_state.event_filters import _b2_segment
from .trend_state.replay import paired_interval, quarters

TF_STEPS = {
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
}
# Fixed pre-registered positive MACD peak minimums proportional to sqrt(timeframe).
MACD_HIGH_PEAK_FRAC = {
    "15m": 0.00075,
    "1h": 0.00150,
    "4h": 0.00300,
}
MACD_HIGH_RANK_MIN = 0.75
S_MODEL_SEEDS = (42, 43, 44, 45, 46)
S_XGB_PARAMS = {
    "n_estimators": 80,
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_child_weight": 5,
    "subsample": 0.85,
    "colsample_bytree": 0.8,
    "reg_lambda": 4.0,
}
S_DENSE_XGB_PARAMS = {
    "n_estimators": 80,
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_child_weight": 20,
    "subsample": 0.85,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
}


def _aggregate_tf(raw_15m: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "15m":
        return raw_15m[["date", "open", "high", "low", "close", "volume"]].copy().reset_index(drop=True)
    return aggregate(raw_15m, tf).reset_index(drop=True)


def _json_sell_margins_segment(bars: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal JSON sell event flag PLUS continuous distance-to-trigger margins."""
    n = len(bars)
    if n == 0:
        return pd.DataFrame(index=bars.index)
    o = bars["open"].to_numpy(dtype=np.float64)
    h = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    c = bars["close"].to_numpy(dtype=np.float64)
    v = bars["volume"].to_numpy(dtype=np.float64)

    close = pd.Series(c)
    atr = pd.Series(talib.ATR(h, low, c, timeperiod=14))
    atr_pct = atr / close.shift(1) * 100.0

    sell_trend = close.ewm(span=21, adjust=False).mean()
    sell_mom = sell_trend.pct_change() * 100.0
    sell_mom_avg = sell_mom.rolling(3, min_periods=3).mean()
    sell_range = (pd.Series(h).rolling(5).max() - pd.Series(low).rolling(5).min()).clip(lower=1e-12)
    sell_rsv = (close - pd.Series(low).rolling(5).min()) / sell_range * 100.0
    sell_k = sell_rsv.ewm(span=3, adjust=False).mean()
    sell_d = sell_k.ewm(span=5, adjust=False).mean()

    dk_spread = sell_d - sell_k
    dk_cross_delta = dk_spread - dk_spread.shift(1)
    sell_cross = sell_d.gt(sell_k) & sell_d.shift(1).le(sell_k.shift(1))
    sell_hot_ratio = sell_mom / atr_pct.clip(lower=1e-6)
    sell_hot_max3 = sell_hot_ratio.rolling(3, min_periods=3).max()
    sell_hot = sell_mom.gt(atr_pct * 0.1).rolling(3, min_periods=3).sum().ge(1)
    sell_flag = sell_cross & sell_d.gt(65.0) & sell_mom.lt(sell_mom_avg) & sell_hot

    # Cross-check exact equality against existing _b2_segment implementation
    ref = _b2_segment(bars)["b2_sell"].to_numpy(bool)
    if not np.array_equal(sell_flag.fillna(False).to_numpy(bool), ref):
        raise ValueError("JSON sell implementation diverged from _b2_segment")

    # Continuous bearish engulfing / rejection margin (mirror of yangEngulf, kept continuous)
    vol_avg20 = pd.Series(v).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    prev_o = np.r_[np.nan, o[:-1]]
    prev_c = np.r_[np.nan, c[:-1]]
    prev_v = np.r_[np.nan, v[:-1]]
    scale_v = np.maximum(vol_avg20, 1e-12)
    z_bull_prev = ((prev_c - prev_o) / np.maximum(prev_o, 1e-12)) / 0.01
    z_engulf_dn = ((prev_o - c) / np.maximum(prev_o, 1e-12)) / 0.01
    z_vmean = (v - 0.9 * vol_avg20) / scale_v
    z_vprev = (v - prev_v) / scale_v
    bear_engulf_min = np.minimum.reduce([z_bull_prev, z_engulf_dn, z_vmean, z_vprev])

    return pd.DataFrame(
        {
            "json_sell": sell_flag.fillna(False).to_numpy(bool),
            "%-sell_kdj_d": (sell_d / 100.0).to_numpy(dtype=np.float64),
            "%-sell_kdj_dk_spread": (dk_spread / 100.0).to_numpy(dtype=np.float64),
            "%-sell_kdj_cross_delta": (dk_cross_delta / 100.0).to_numpy(dtype=np.float64),
            "%-sell_mom_decel": ((sell_mom_avg - sell_mom) / atr_pct.clip(lower=1e-6)).to_numpy(dtype=np.float64),
            "%-sell_mom_hot_max3": sell_hot_max3.to_numpy(dtype=np.float64),
            "%-bear_engulf_margin": bear_engulf_min,
            "%-json_sell_flag": sell_flag.fillna(False).to_numpy(dtype=np.float64),
        },
        index=bars.index,
    )


def _macd_high_water_segment(bars: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Strictly causal positive-MACD high-water wave, top-divergence, and exhaustion factors.

    Explicitly tests the short-side high-water analog of Macd4hDeepReversal without assuming
    symmetry works. All rolling ranks and wave memories update strictly forward in time.
    """
    n = len(bars)
    if n == 0:
        return pd.DataFrame(index=bars.index)
    step = TF_STEPS[tf]
    rank_window = max(120, int(pd.Timedelta(days=180) // step))
    rank_min = 120
    min_peak_frac = MACD_HIGH_PEAK_FRAC[tf]

    o = np.ascontiguousarray(bars["open"].to_numpy(dtype=np.float64))
    h = np.ascontiguousarray(bars["high"].to_numpy(dtype=np.float64))
    low = np.ascontiguousarray(bars["low"].to_numpy(dtype=np.float64))
    c = np.ascontiguousarray(bars["close"].to_numpy(dtype=np.float64))
    v = np.ascontiguousarray(bars["volume"].to_numpy(dtype=np.float64))
    s_c = pd.Series(c)

    if n >= 35:
        dif = (s_c.ewm(span=12, adjust=False).mean() - s_c.ewm(span=26, adjust=False).mean()).to_numpy(
            dtype=np.float64, copy=True
        )
        dea = pd.Series(dif).ewm(span=9, adjust=False).mean().to_numpy(dtype=np.float64, copy=True)
        hist2 = (2.0 * (dif - dea)).copy()
        dif[:34] = np.nan
        dea[:34] = np.nan
        hist2[:34] = np.nan
    else:
        dif = np.full(n, np.nan, dtype=np.float64)
        dea = np.full(n, np.nan, dtype=np.float64)
        hist2 = np.full(n, np.nan, dtype=np.float64)

    dif_pct = _safe_div(dif, c)
    dea_pct = _safe_div(dea, c)
    hist_pct = _safe_div(hist2, c)

    dif_rank180 = (
        pd.Series(dif_pct).rolling(rank_window, min_periods=rank_min).rank(pct=True).to_numpy(dtype=np.float64)
    )
    dea_rank180 = (
        pd.Series(dea_pct).rolling(rank_window, min_periods=rank_min).rank(pct=True).to_numpy(dtype=np.float64)
    )

    atr14 = _talib_or_nan(n, 15, talib.ATR, h, low, c, timeperiod=14)
    rsi14 = _talib_or_nan(n, 15, talib.RSI, c, timeperiod=14) / 100.0
    ma5 = pd.Series(c).rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
    ma20 = pd.Series(c).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    ma60 = pd.Series(c).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64)

    prior_vma20 = pd.Series(v).shift(1).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    vol_ratio20 = np.where(
        np.isfinite(prior_vma20) & (prior_vma20 > 0),
        np.clip(_safe_div(v, prior_vma20, fill=1.0), 0.0, 25.0),
        np.nan,
    )
    max_v6 = pd.Series(v).rolling(6, min_periods=1).max().to_numpy(dtype=np.float64)
    vol_vs_peak6 = _safe_div(v, max_v6, fill=0.0)

    rng = np.maximum(h - low, 0.0)
    uwick = np.maximum(h - np.maximum(o, c), 0.0)
    lwick = np.maximum(np.minimum(o, c) - low, 0.0)
    uwick_ratio = _safe_div(uwick, rng, fill=0.0)
    lwick_ratio = _safe_div(lwick, rng, fill=0.0)
    close_loc = np.where(rng > 0.0, (c - low) / np.maximum(rng, 1e-12), 0.5)

    range_atr = _safe_div(rng, atr14, fill=np.nan)
    effort_per_range = np.where(
        np.isfinite(vol_ratio20) & np.isfinite(range_atr),
        np.clip(_safe_div(vol_ratio20, np.maximum(range_atr, 0.20), fill=np.nan), 0.0, 25.0),
        np.nan,
    )
    body_pct = _safe_div(c - o, o, fill=0.0)
    dif_d1 = np.diff(dif, prepend=np.nan)
    dif_d2 = np.diff(dif_d1, prepend=np.nan)
    dif_accel = _safe_div(dif_d2, c, fill=np.nan)

    # Distance to nearest high-volume bullish bar's open in [t-10, t-1] (short-side analog of dist_bear_open)
    is_big_bull = (
        (c > o)
        & np.isfinite(vol_ratio20)
        & (vol_ratio20 >= 1.5)
        & (_safe_div(c - o, o, fill=0.0) >= (0.01 if tf == "4h" else 0.005 if tf == "1h" else 0.0025))
    )
    dist_bull_open = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        lo_i = max(0, t - 10)
        ref_j = -1
        for j in range(t - 1, lo_i - 1, -1):
            if is_big_bull[j]:
                ref_j = j
                break
        if ref_j < 0:
            best_gain = 0.0
            for j in range(t - 1, lo_i - 1, -1):
                if c[j] > o[j] and o[j] > 0.0:
                    gain = (c[j] - o[j]) / o[j]
                    if gain > best_gain:
                        best_gain = gain
                        ref_j = j
        if ref_j >= 0 and o[ref_j] > 0.0:
            dist_bull_open[t] = (c[t] - o[ref_j]) / o[ref_j]

    # Causal positive MACD wave state machine
    peak_pct_arr = np.zeros(n, dtype=np.float64)
    peak_ratio_prev1 = np.ones(n, dtype=np.float64)
    peak_ratio_max3 = np.ones(n, dtype=np.float64)
    wave_bars_arr = np.zeros(n, dtype=np.float64)
    shrink_ep_arr = np.zeros(n, dtype=np.float64)
    shrink_1b_arr = np.zeros(n, dtype=np.float64)
    shrink_peak_arr = np.zeros(n, dtype=np.float64)
    top_div = np.zeros(n, dtype=np.float64)
    sig_high_rev = np.zeros(n, dtype=bool)

    completed_mags: list[float] = []
    in_pos = False
    wave_len = 0
    peak_hist = 0.0
    peak_mag_frac = 0.0
    peak_high = -np.inf
    consec_shrink = 0
    prev_was_shrink = False
    shrink_episodes = 0
    armed = True
    dea_side_peak_hist = np.nan
    dea_side_peak_high = np.nan

    for t in range(1, n):
        hv = hist2[t]
        hp = hist2[t - 1]
        dv = dif[t]
        ev = dea[t]
        ep = dea[t - 1]
        mpv = hist_pct[t]

        if not (np.isfinite(hv) and np.isfinite(hp) and np.isfinite(dv) and np.isfinite(ev) and np.isfinite(mpv)):
            in_pos = False
            wave_len = 0
            peak_hist = 0.0
            peak_mag_frac = 0.0
            peak_high = -np.inf
            consec_shrink = 0
            prev_was_shrink = False
            shrink_episodes = 0
            armed = True
            dea_side_peak_hist = np.nan
            dea_side_peak_high = np.nan
            continue

        if np.isfinite(ep) and ((ep <= 0.0 < ev) or (ep >= 0.0 > ev)):
            dea_side_peak_hist = np.nan
            dea_side_peak_high = np.nan

        if hv > 0.0:
            if not in_pos:
                in_pos = True
                wave_len = 1
                peak_hist = hv
                peak_mag_frac = abs(mpv)
                peak_high = h[t]
                consec_shrink = 0
                prev_was_shrink = False
                shrink_episodes = 0
                armed = True
            else:
                wave_len += 1
                if hv > peak_hist:
                    peak_hist = hv
                    armed = True  # re-arm on strictly higher positive peak
                if abs(mpv) > peak_mag_frac:
                    peak_mag_frac = abs(mpv)
                if h[t] > peak_high:
                    peak_high = h[t]

                is_shrink = hv < hp
                if is_shrink:
                    consec_shrink += 1
                    if not prev_was_shrink:
                        shrink_episodes += 1
                else:
                    consec_shrink = 0
                prev_was_shrink = is_shrink

            peak_pct_arr[t] = peak_mag_frac
            wave_bars_arr[t] = float(wave_len)
            shrink_ep_arr[t] = float(shrink_episodes)
            if hp > 0.0:
                shrink_1b_arr[t] = float(np.clip(1.0 - hv / hp, -2.0, 2.0))
            if peak_hist > 0.0:
                shrink_peak_arr[t] = float(np.clip(1.0 - hv / peak_hist, 0.0, 2.0))

            if completed_mags:
                p1 = completed_mags[-1]
                if p1 > 1e-9:
                    peak_ratio_prev1[t] = float(np.clip(peak_mag_frac / p1, 0.0, 20.0))
                m3 = max(completed_mags[-3:])
                if m3 > 1e-9:
                    peak_ratio_max3[t] = float(np.clip(peak_mag_frac / m3, 0.0, 20.0))

            if (
                np.isfinite(dea_side_peak_hist)
                and peak_high > dea_side_peak_high
                and peak_hist < dea_side_peak_hist * 0.90
            ):
                top_div[t] = 1.0

            overbought = dv > 0.0 and ev > 0.0
            dea_high = np.isfinite(dea_rank180[t]) and dea_rank180[t] >= MACD_HIGH_RANK_MIN
            dif_high = np.isfinite(dif_rank180[t]) and dif_rank180[t] >= MACD_HIGH_RANK_MIN
            peak_ok = peak_mag_frac >= min_peak_frac
            if armed and overbought and dea_high and dif_high and peak_ok and consec_shrink >= 1:
                sig_high_rev[t] = True
                armed = False
        else:
            if in_pos:
                if wave_len >= 2 and peak_mag_frac > 0.0:
                    completed_mags.append(peak_mag_frac)
                if not np.isfinite(dea_side_peak_hist) or peak_hist > dea_side_peak_hist:
                    dea_side_peak_hist = peak_hist
                    dea_side_peak_high = peak_high
            in_pos = False
            wave_len = 0
            peak_hist = 0.0
            peak_mag_frac = 0.0
            peak_high = -np.inf
            consec_shrink = 0
            prev_was_shrink = False
            shrink_episodes = 0
            armed = True

    return pd.DataFrame(
        {
            "macd_high_rev": sig_high_rev,
            "%-macd_dif_pct": dif_pct,
            "%-macd_dea_pct": dea_pct,
            "%-macd_hist_pct": hist_pct,
            "%-macd_peak_pct": peak_pct_arr,
            "%-macd_dif_rank180": dif_rank180,
            "%-macd_dea_rank180": dea_rank180,
            "%-macd_peak_ratio_prev1": peak_ratio_prev1,
            "%-macd_peak_ratio_max3": peak_ratio_max3,
            "%-macd_wave_bars": wave_bars_arr,
            "%-macd_shrink_episode": shrink_ep_arr,
            "%-macd_shrink_1b_pct": shrink_1b_arr,
            "%-macd_shrink_peak_pct": shrink_peak_arr,
            "%-macd_dif_accel": dif_accel,
            "%-macd_top_div": top_div,
            "%-dist_bull_open": dist_bull_open,
            "%-vol_vs_peak6": vol_vs_peak6,
            "%-vol_ratio20": vol_ratio20,
            "%-effort_per_range": effort_per_range,
            "%-uwick_ratio": uwick_ratio,
            "%-lwick_ratio": lwick_ratio,
            "%-close_location": close_loc,
            "%-body_pct": body_pct,
            "%-range_atr": range_atr,
            "%-dev_ma5": _safe_div(c - ma5, ma5),
            "%-dev_ma20": _safe_div(c - ma20, ma20),
            "%-dev_ma60": _safe_div(c - ma60, ma60),
            "%-rsi14": rsi14,
            "%-atr_pct": _safe_div(atr14, c),
            "atr_native": atr14,
        },
        index=bars.index,
    )


def _causal_htf_align(
    decisions: pd.DatetimeIndex,
    htf_df: pd.DataFrame,
    htf_closes: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Strictly causal backward alignment: decision t sees only HTF bars with htf_close <= t."""
    right = htf_df.copy()
    right.index = htf_closes
    right = right.sort_index()
    loc = right.index.searchsorted(decisions, side="right") - 1
    out = pd.DataFrame(index=decisions)
    valid = loc >= 0
    for col in right.columns:
        vals = np.full(len(decisions), np.nan, dtype=np.float64)
        if valid.any():
            vals[valid] = right[col].to_numpy(dtype=np.float64)[loc[valid]]
        out[col] = vals
    return out


def build_timeframe_tables(
    raw_15m: pd.DataFrame,
    boundary: pd.Timestamp,
    symbol: str = "BTC",
    *,
    timeframes: tuple[str, ...] = ("15m", "1h", "4h"),
    repo_strategies: tuple[str, ...] = (
        "Baseline",
        "Ma144MacdReversal",
        "MaCross4h",
        "SqueezeTrend4h",
        "SwingBreakoutRetest",
    ),
) -> dict[str, pd.DataFrame]:
    """Build physically-bounded, strictly causal event & feature tables separately for 15m, 1h, and 4h.

    Every table is indexed by UTC bar close (`decision_ts`), carries completed 4h ATR14 (`atr_4h`),
    native sell event columns, 1h/4h confluence flags, and numeric `%-` causal features.
    """
    raw = validate_history(raw_15m, boundary)

    # First build 4h and 1d macro context tables (strictly completed UTC bars).
    bars_4h = _aggregate_tf(raw, "4h")
    close_4h = pd.DatetimeIndex(bars_4h["date"] + BAR, name="decision")
    macd_4h = _macd_high_water_segment(bars_4h, "4h")
    json_4h = _json_sell_margins_segment(bars_4h)
    ma48_4h = pd.Series(bars_4h["close"]).rolling(48, min_periods=48).mean().to_numpy(dtype=np.float64)
    ctx_4h_src = pd.DataFrame(
        {
            "atr_4h": macd_4h["atr_native"].to_numpy(dtype=np.float64),
            "%-ctx_4h_macd_hist_pct": macd_4h["%-macd_hist_pct"].to_numpy(dtype=np.float64),
            "%-ctx_4h_macd_dea_rank180": macd_4h["%-macd_dea_rank180"].to_numpy(dtype=np.float64),
            "%-ctx_4h_dev_ma48": _safe_div(bars_4h["close"].to_numpy(float) - ma48_4h, ma48_4h),
            "%-ctx_4h_rsi14": macd_4h["%-rsi14"].to_numpy(dtype=np.float64),
            "%-ctx_4h_atr_pct": macd_4h["%-atr_pct"].to_numpy(dtype=np.float64),
            "%-ctx_4h_sell_kdj_d": json_4h["%-sell_kdj_d"].to_numpy(dtype=np.float64),
            "%-ctx_4h_json_sell_recent12h": pd.Series(json_4h["json_sell"].to_numpy(float))
            .rolling(3, min_periods=1)
            .max()
            .to_numpy(dtype=np.float64),
            "%-ctx_4h_json_sell_recent24h": pd.Series(json_4h["json_sell"].to_numpy(float))
            .rolling(6, min_periods=1)
            .max()
            .to_numpy(dtype=np.float64),
            "%-ctx_4h_macd_high_recent12h": pd.Series(macd_4h["macd_high_rev"].to_numpy(float))
            .rolling(3, min_periods=1)
            .max()
            .to_numpy(dtype=np.float64),
        },
        index=close_4h,
    )

    bars_1d = aggregate(raw, "1d").reset_index(drop=True)
    close_1d = pd.DatetimeIndex(bars_1d["date"] + pd.Timedelta(days=1), name="decision")
    c1d = np.ascontiguousarray(bars_1d["close"].to_numpy(dtype=np.float64))
    ma60_1d = pd.Series(c1d).rolling(60, min_periods=20).mean().to_numpy(dtype=np.float64)
    ctx_1d_src = pd.DataFrame(
        {
            "%-ctx_1d_dev_ma60": _safe_div(c1d - ma60_1d, ma60_1d),
            "%-ctx_1d_rsi14": _talib_or_nan(len(c1d), 15, talib.RSI, c1d, timeperiod=14) / 100.0,
        },
        index=close_1d,
    )

    # Repo built-in strategies' actual enter_short signals (strictly causal on raw_15m).
    repo_sigs: dict[str, pd.DatetimeIndex] = {
        name: pd.DatetimeIndex([], tz="UTC")
        for name in ("Baseline", "Ma144MacdReversal", "MaCross4h", "SqueezeTrend4h", "SwingBreakoutRetest")
    }
    for strat_name in repo_strategies:
        ana = analyze(raw, symbol, strat_name, use_czsc=False)
        dec_ts = pd.DatetimeIndex(pd.to_datetime(ana["date"], utc=True) + STEP)
        repo_sigs[strat_name] = dec_ts[ana["enter_short"].eq(1).to_numpy(bool)]

    # Precompute 1h JSON sell times when 1h or 4h is requested (strictly (t-4h, t]).
    bars_1h = _aggregate_tf(raw, "1h") if ("1h" in timeframes or "4h" in timeframes) else pd.DataFrame()
    json_1h = _json_sell_margins_segment(bars_1h) if not bars_1h.empty else pd.DataFrame()
    sell_1h_in_4h = (
        pd.Series(json_1h["json_sell"].to_numpy(bool))
        .groupby(bars_1h["date"].dt.floor("4h") + BAR)
        .any()
        .reindex(close_4h, fill_value=False)
        .to_numpy(bool)
        if not bars_1h.empty
        else np.zeros(len(close_4h), dtype=bool)
    )

    # Track 4h MaCross4h_S recent 12h for 1h/4h confluence
    macross_4h_flag = pd.Series(close_4h.isin(repo_sigs["MaCross4h"]).astype(float), index=close_4h)
    ctx_4h_src["%-ctx_4h_any_sell_recent12h"] = (
        pd.Series(
            (
                json_4h["json_sell"].to_numpy(bool)
                | macd_4h["macd_high_rev"].to_numpy(bool)
                | macross_4h_flag.to_numpy(bool)
            ).astype(float),
            index=close_4h,
        )
        .rolling(3, min_periods=1)
        .max()
        .to_numpy(dtype=np.float64)
    )

    tables: dict[str, pd.DataFrame] = {}
    for tf in timeframes:
        bars = bars_4h if tf == "4h" else (bars_1h if tf == "1h" else _aggregate_tf(raw, "15m"))
        decisions = pd.DatetimeIndex(bars["date"] + TF_STEPS[tf], name="decision")
        macd_part = macd_4h if tf == "4h" else _macd_high_water_segment(bars, tf)
        json_part = json_4h if tf == "4h" else (json_1h if tf == "1h" else _json_sell_margins_segment(bars))

        tbl = pd.concat(
            [
                bars[["open", "high", "low", "close", "volume"]].set_axis(decisions),
                macd_part.drop(columns=["atr_native"]).set_axis(decisions),
                json_part.set_axis(decisions),
            ],
            axis=1,
        )
        aligned_4h = _causal_htf_align(decisions, ctx_4h_src, close_4h)
        aligned_1d = _causal_htf_align(decisions, ctx_1d_src, close_1d)
        tbl = pd.concat([tbl, aligned_4h, aligned_1d], axis=1)

        # Explicitly define native-timeframe event columns (zero cross-timeframe blurring).
        tbl["ev_all_bars"] = True
        tbl["ev_json_sell"] = tbl["json_sell"].astype(bool)
        tbl["ev_macd_high_rev"] = tbl["macd_high_rev"].astype(bool)

        if tf == "15m":
            tbl["ev_repo_Baseline_S"] = decisions.isin(repo_sigs["Baseline"])
        elif tf == "1h":
            tbl["ev_repo_Ma144_S"] = decisions.isin(repo_sigs["Ma144MacdReversal"])
            tbl["ev_conf_json_1h_and_4h_12h"] = (
                tbl["ev_json_sell"] & tbl["%-ctx_4h_json_sell_recent12h"].fillna(0.0).ge(0.5)
            )
            tbl["ev_conf_json_1h_and_4h_24h"] = (
                tbl["ev_json_sell"] & tbl["%-ctx_4h_json_sell_recent24h"].fillna(0.0).ge(0.5)
            )
            tbl["ev_conf_json_1h_and_macd_high_4h_12h"] = (
                tbl["ev_json_sell"] & tbl["%-ctx_4h_macd_high_recent12h"].fillna(0.0).ge(0.5)
            )
            tbl["ev_conf_ma144_1h_and_4h_sell_12h"] = (
                tbl["ev_repo_Ma144_S"] & tbl["%-ctx_4h_any_sell_recent12h"].fillna(0.0).ge(0.5)
            )
        elif tf == "4h":
            tbl["ev_repo_MaCross4h_S"] = decisions.isin(repo_sigs["MaCross4h"])
            tbl["ev_repo_SqueezeTrend4h_S"] = decisions.isin(repo_sigs["SqueezeTrend4h"])
            tbl["ev_repo_SwingBreakoutRetest_S"] = decisions.isin(repo_sigs["SwingBreakoutRetest"])
            tbl["ev_conf_json_4h_and_1h_in_4h"] = tbl["ev_json_sell"] & sell_1h_in_4h

        tables[tf] = tbl

    return tables


def s_feature_columns(table: pd.DataFrame) -> list[str]:
    """Return ordered causal numeric %-prefixed features for Stage 2 S models."""
    return [c for c in table.columns if c.startswith("%-")]


def candidate_catalog() -> list[tuple[str, str, str]]:
    """Pre-registered list of (candidate_id, timeframe, event_column) tuples."""
    return [
        # No-signal baselines
        ("B0_all_15m", "15m", "ev_all_bars"),
        ("B0_all_1h", "1h", "ev_all_bars"),
        ("B0_all_4h", "4h", "ev_all_bars"),
        # Source 1: JSON sell (separated by timeframe)
        ("S1_json_sell_15m", "15m", "ev_json_sell"),
        ("S1_json_sell_1h", "1h", "ev_json_sell"),
        ("S1_json_sell_4h", "4h", "ev_json_sell"),
        # Source 2: Existing repo strategies' enter_short
        ("S2_repo_Baseline_15m", "15m", "ev_repo_Baseline_S"),
        ("S2_repo_Ma144_1h", "1h", "ev_repo_Ma144_S"),
        ("S2_repo_MaCross4h_4h", "4h", "ev_repo_MaCross4h_S"),
        ("S2_repo_SqueezeTrend4h_4h", "4h", "ev_repo_SqueezeTrend4h_S"),
        ("S2_repo_SwingBreakout_4h", "4h", "ev_repo_SwingBreakoutRetest_S"),
        # Source 3: Causal MACD high-water reversal (explicitly tested, not assumed symmetric)
        ("S3_macd_high_rev_15m", "15m", "ev_macd_high_rev"),
        ("S3_macd_high_rev_1h", "1h", "ev_macd_high_rev"),
        ("S3_macd_high_rev_4h", "4h", "ev_macd_high_rev"),
        # Explicit 1h/4h directional confluence
        ("C1_json_4h_and_1h_in_4h", "4h", "ev_conf_json_4h_and_1h_in_4h"),
        ("C2_json_1h_and_4h_12h", "1h", "ev_conf_json_1h_and_4h_12h"),
        ("C3_json_1h_and_4h_24h", "1h", "ev_conf_json_1h_and_4h_24h"),
        ("C4_json_1h_and_macd_high_4h_12h", "1h", "ev_conf_json_1h_and_macd_high_4h_12h"),
        ("C5_ma144_1h_and_4h_sell_12h", "1h", "ev_conf_ma144_1h_and_4h_sell_12h"),
    ]


def walk_forward_infold_sl_selection(
    table: pd.DataFrame,
    outcomes_by_sl: dict[float | None, pd.DataFrame],
    event_col: str,
    raw_15m: pd.DataFrame,
    *,
    timeframe: str,
    horizon_hours: int,
    folds: list[dict[str, Any]],
    sl_candidates: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5),
) -> dict[str, Any]:
    """Select SL strictly inside each fold's settled past training window (< val_start), replay out-of-fold."""
    max_h = pd.Timedelta(hours=horizon_hours)
    sig_all = table[event_col].astype(bool)
    val_start = folds[0]["val_start"]
    val_end = folds[-1]["val_end"]
    fold_bounds = [(f["fold_index"], f["val_start"], f["val_end"]) for f in folds]

    selected_rows: list[pd.DataFrame] = []
    chosen_sl_by_fold: list[dict[str, Any]] = []

    for f in folds:
        vs, ve = f["val_start"], f["val_end"]
        # Choose SL strictly on settled past training single-position replay before vs
        best_sl = sl_candidates[1]  # fallback 1.5 ATR
        best_obj = -np.inf
        sl_scores: dict[str, float] = {}
        for sl in sl_candidates:
            oc = outcomes_by_sl[sl]
            tr_mask = (oc.index < vs) & ((oc.index + max_h) < vs)
            tr_oc = oc.loc[tr_mask]
            tr_sig = sig_all.loc[tr_mask]
            tr_trades, _ = smet.single_position_replay(tr_oc, tr_sig, max_horizon=max_h, boundary=vs)
            if len(tr_trades) >= 3:
                arr = tr_trades["net"].to_numpy(dtype=np.float64)
                tot = float(np.prod(1.0 + np.clip(arr, -0.99, None)) - 1.0)
                dd = smet.pnl_stats(arr)["max_drawdown"] or 0.0
                obj = float(np.log1p(max(tot, -0.95)) + 0.5 * dd)
            else:
                obj = -1e9
            sl_scores[str(sl)] = obj
            if obj > best_obj:
                best_obj = obj
                best_sl = sl

        chosen_sl_by_fold.append({"fold": int(f["fold_index"]), "chosen_sl": best_sl, "train_scores": sl_scores})
        val_slice = outcomes_by_sl[best_sl].loc[(table.index >= vs) & (table.index < ve)].copy()
        selected_rows.append(val_slice)

    combined_outcomes = pd.concat(selected_rows, verify_integrity=True)
    # Build matching full-index frame for summarize_short_candidate
    res = smet.summarize_short_candidate(
        combined_outcomes,
        sig_all.loc[combined_outcomes.index],
        raw_15m,
        timeframe=timeframe,
        horizon_hours=horizon_hours,
        val_start=val_start,
        val_end=val_end,
        fold_bounds=fold_bounds,
        compute_random=False,
    )
    res["chosen_sl_by_fold"] = chosen_sl_by_fold
    return res


@dataclass(frozen=True)
class SModelSpec:
    name: str
    timeframe: str
    event_col: str  # "ev_all_bars" for dense continuous model, else hard-gated event
    mode: str  # "hard_gated" or "dense_continuous"
    sl_atr: float
    horizon_hours: int


def _xgb_reg_fit_predict(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_pred: np.ndarray,
    xgb_params: dict[str, Any],
    seeds: tuple[int, ...],
) -> np.ndarray:
    """Deterministic multi-seed CPU XGBoost regressor with causal train-only MinMax scaling."""
    X_tr = np.where(np.isfinite(X_fit), X_fit, 0.0).astype(np.float64)
    X_te = np.where(np.isfinite(X_pred), X_pred, 0.0).astype(np.float64)
    lo, hi = X_tr.min(axis=0), X_tr.max(axis=0)
    span = hi - lo
    keep = span > 0.0
    if not np.any(keep):
        return np.full(len(X_te), float(np.mean(y_fit)) if len(y_fit) else 0.0, dtype=np.float64)

    X_tr_s = 2.0 * (X_tr[:, keep] - lo[keep]) / span[keep] - 1.0
    X_te_s = 2.0 * (X_te[:, keep] - lo[keep]) / span[keep] - 1.0
    preds = np.zeros(len(X_te_s), dtype=np.float64)
    for seed in seeds:
        reg = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            device="cpu",
            n_jobs=1,
            random_state=int(seed),
            **xgb_params,
        )
        reg.fit(X_tr_s, y_fit)
        preds += reg.predict(X_te_s)
    return preds / float(len(seeds))


def _forward_oof_short(
    train_df: pd.DataFrame,
    cols: list[str],
    xgb_params: dict[str, Any],
    *,
    purge_td: pd.Timedelta,
    seeds: tuple[int, ...],
    min_init: int = 24,
    n_blocks: int = 5,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Strictly past-only forward-chaining purged OOF for both classifier and expected-return regressor."""
    n = len(train_df)
    if n < min_init + 8:
        return pd.DataFrame(columns=["raw_p", "pred_net", "y_bin", "y_net"]), []

    start_pos = max(min_init, int(np.floor(0.40 * n)))
    if n - start_pos < 8:
        start_pos = max(min_init, n - 8)
    edges = np.unique(np.linspace(start_pos, n, n_blocks + 1, dtype=int))

    decisions = pd.DatetimeIndex(train_df.index)
    X_all = train_df[cols].to_numpy(dtype=np.float64)
    y_bin = (train_df["label_S"].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
    y_net = train_df["net"].to_numpy(dtype=np.float64)

    parts: list[pd.DataFrame] = []
    block_audit: list[dict[str, Any]] = []

    for b_idx in range(len(edges) - 1):
        lo, hi = int(edges[b_idx]), int(edges[b_idx + 1])
        if hi <= lo:
            continue
        block_start = decisions[lo]
        # Purge by FULL max horizon (never leak unsettled labels or future bars).
        past_mask = (decisions + purge_td) < block_start
        n_past = int(past_mask.sum())
        if n_past < 20:
            continue
        yb_past = y_bin[past_mask]
        if int(yb_past.sum()) < 3 or int((1 - yb_past).sum()) < 3:
            continue

        p_blk, _, _ = lopt._xgb_fit_predict(X_all[past_mask], yb_past, X_all[lo:hi], xgb_params, seeds)
        r_blk = _xgb_reg_fit_predict(X_all[past_mask], y_net[past_mask], X_all[lo:hi], xgb_params, seeds)
        parts.append(
            pd.DataFrame(
                {"raw_p": p_blk, "pred_net": r_blk, "y_bin": y_bin[lo:hi], "y_net": y_net[lo:hi]},
                index=decisions[lo:hi],
            )
        )
        block_audit.append(
            {
                "block": b_idx,
                "fit_n": n_past,
                "pred_n": hi - lo,
                "latest_fit_settlement": decisions[past_mask].max() + purge_td,
                "block_start": block_start,
            }
        )

    if not parts:
        return pd.DataFrame(columns=["raw_p", "pred_net", "y_bin", "y_net"]), block_audit
    return pd.concat(parts), block_audit


def _select_inner_threshold(
    oof_scores: pd.Series,
    oof_outcomes: pd.DataFrame,
    *,
    max_horizon: pd.Timedelta,
    boundary: pd.Timestamp,
    candidates: tuple[float, ...],
) -> tuple[float, list[dict[str, Any]]]:
    """Select entry threshold strictly on inner past-only OOF single-position replay."""
    trials: list[dict[str, Any]] = []
    best_th = candidates[0]
    best_obj = -np.inf
    for th in candidates:
        mask = oof_scores.ge(th)
        trades, _ = smet.single_position_replay(
            oof_outcomes, mask, max_horizon=max_horizon, boundary=boundary
        )
        n_tr = len(trades)
        if n_tr >= 3:
            arr = trades["net"].to_numpy(dtype=np.float64)
            tot = float(np.prod(1.0 + np.clip(arr, -0.99, None)) - 1.0)
            dd = smet.pnl_stats(arr)["max_drawdown"] or 0.0
            obj = float(np.log1p(max(tot, -0.95)) + 0.5 * dd)
        else:
            tot, dd, obj = 0.0, 0.0, -1e9
        trials.append({"threshold": float(th), "n_trades": int(n_tr), "net_total": tot, "dd": dd, "objective": obj})
        if obj > best_obj:
            best_obj = obj
            best_th = float(th)
    return best_th, trials


def run_s_model_walk_forward(
    raw_15m: pd.DataFrame,
    spec: SModelSpec,
    folds: list[dict[str, Any]],
    funding_4h: pd.Series | None,
    *,
    symbol: str = "BTC",
    export_final_dir: Any = None,
) -> dict[str, Any]:
    """Run strictly causal, physically-cropped-per-fold walk-forward evaluation for one S model."""
    max_h = pd.Timedelta(hours=spec.horizon_hours)
    xgb_params = dict(S_DENSE_XGB_PARAMS if spec.mode == "dense_continuous" else S_XGB_PARAMS)
    p_grid = (0.45, 0.50, 0.55, 0.60)
    reg_grid = (0.0, 0.0015, 0.0030, 0.0050)

    scored_parts: list[pd.DataFrame] = []
    fold_audits: list[dict[str, Any]] = []
    full_val_outcomes_parts: list[pd.DataFrame] = []

    val_start = folds[0]["val_start"]
    val_end = folds[-1]["val_end"]
    fold_bounds = [(f["fold_index"], f["val_start"], f["val_end"]) for f in folds]

    # Precompute full pre-sealed outcomes on the target timeframe once for clean cross-fold replay
    # (features inside each fold are physically cropped strictly < val_end!).
    needed_repo = ()
    if spec.event_col == "ev_repo_Baseline_S":
        needed_repo = ("Baseline",)
    elif spec.event_col == "ev_repo_Ma144_S":
        needed_repo = ("Ma144MacdReversal",)
    elif spec.event_col == "ev_repo_MaCross4h_S":
        needed_repo = ("MaCross4h",)
    elif spec.event_col == "ev_repo_SqueezeTrend4h_S":
        needed_repo = ("SqueezeTrend4h",)
    elif spec.event_col == "ev_repo_SwingBreakoutRetest_S":
        needed_repo = ("SwingBreakoutRetest",)
    elif spec.event_col == "ev_conf_ma144_1h_and_4h_sell_12h":
        needed_repo = ("Ma144MacdReversal", "MaCross4h")

    full_tables = build_timeframe_tables(
        raw_15m, val_end, symbol=symbol, timeframes=(spec.timeframe,), repo_strategies=needed_repo
    )
    full_tbl = full_tables[spec.timeframe]
    full_outcomes = smet.simulate_short_outcomes(
        raw_15m,
        full_tbl.index,
        full_tbl["atr_4h"].to_numpy(dtype=np.float64),
        sl_atr=spec.sl_atr,
        horizon_hours=spec.horizon_hours,
        funding_4h=funding_4h,
    )
    cols = s_feature_columns(full_tbl)

    for fold in folds:
        vs, ve = fold["val_start"], fold["val_end"]
        # Physically crop raw 15m data strictly < val_end before computing features!
        raw_crop = raw_15m.loc[raw_15m["date"] < ve].reset_index(drop=True)
        crop_tbl = build_timeframe_tables(
            raw_crop, ve, symbol=symbol, timeframes=(spec.timeframe,), repo_strategies=needed_repo
        )[spec.timeframe]
        crop_outcomes = smet.simulate_short_outcomes(
            raw_crop,
            crop_tbl.index,
            crop_tbl["atr_4h"].to_numpy(dtype=np.float64),
            sl_atr=spec.sl_atr,
            horizon_hours=spec.horizon_hours,
            funding_4h=funding_4h,
        )

        # Training set: strictly < vs AND final label settlement (t + H) < vs, finite features.
        ev_mask = crop_tbl[spec.event_col].astype(bool)
        finite_feat = np.isfinite(crop_tbl[cols].to_numpy(dtype=np.float64)).all(axis=1)
        train_mask = (
            ev_mask
            & finite_feat
            & (crop_tbl.index < vs)
            & ((crop_tbl.index + max_h) < vs)
            & crop_outcomes["label_S"].notna()
        )
        train_df = crop_tbl.loc[train_mask, cols].join(crop_outcomes.loc[train_mask, ["label_S", "net", "end"]])

        val_slice = crop_tbl.loc[(crop_tbl.index >= vs) & (crop_tbl.index < ve)].copy()
        val_ev_mask = val_slice[spec.event_col].astype(bool) & np.isfinite(
            val_slice[cols].to_numpy(dtype=np.float64)
        ).all(axis=1)
        test_df = val_slice.loc[val_ev_mask, cols]

        p_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        r_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        exp_prob_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        prior_arr = np.full(len(val_slice), np.nan, dtype=np.float64)
        p_sig_arr = np.zeros(len(val_slice), dtype=bool)
        r_sig_arr = np.zeros(len(val_slice), dtype=bool)
        p50_sig_arr = np.zeros(len(val_slice), dtype=bool)

        record: dict[str, Any] = {
            "fold": int(fold["fold_index"]),
            "val_start": vs,
            "val_end": ve,
            "train_n": int(len(train_df)),
            "train_pos": int((train_df["label_S"] >= 0.5).sum()) if len(train_df) else 0,
            "val_candidates": int(val_ev_mask.sum()),
            "status": "insufficient",
        }

        if (
            len(train_df) >= 32
            and int((train_df["label_S"] >= 0.5).sum()) >= 5
            and int((train_df["label_S"] < 0.5).sum()) >= 5
            and not test_df.empty
        ):
            oof_df, oof_blocks = _forward_oof_short(
                train_df, cols, xgb_params, purge_td=max_h, seeds=S_MODEL_SEEDS
            )
            X_fit = train_df[cols].to_numpy(dtype=np.float64)
            y_bin = (train_df["label_S"].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
            y_net = train_df["net"].to_numpy(dtype=np.float64)
            X_te = test_df[cols].to_numpy(dtype=np.float64)

            raw_te, split_idx, _ = lopt._xgb_fit_predict(X_fit, y_bin, X_te, xgb_params, S_MODEL_SEEDS)
            reg_te = _xgb_reg_fit_predict(X_fit, y_net, X_te, xgb_params, S_MODEL_SEEDS)
            prior = (float(y_bin.sum()) + 1.0) / (float(len(y_bin)) + 2.0)

            if len(oof_df) >= 12 and int(oof_df["y_bin"].sum()) >= 3 and int((1 - oof_df["y_bin"]).sum()) >= 3:
                cal = _MonotonicPlattCalibrator().fit_from_probs(
                    oof_df["raw_p"].to_numpy(float), oof_df["y_bin"].to_numpy(int)
                )
                p_te = cal.transform_probs(raw_te)
                p_oof_cal = pd.Series(cal.transform_probs(oof_df["raw_p"].to_numpy(float)), index=oof_df.index)
                r_oof_s = oof_df["pred_net"]
                oof_oc = crop_outcomes.loc[oof_df.index]
                p_th, p_trials = _select_inner_threshold(
                    p_oof_cal, oof_oc, max_horizon=max_h, boundary=vs, candidates=p_grid
                )
                r_th, r_trials = _select_inner_threshold(
                    r_oof_s, oof_oc, max_horizon=max_h, boundary=vs, candidates=reg_grid
                )
                cal_slope, cal_int = float(cal.slope), float(cal.intercept)
            else:
                p_te = np.full(len(X_te), prior, dtype=np.float64)
                p_th, r_th = 0.50, 0.0
                p_trials, r_trials = [], []
                cal_slope, cal_int = 0.0, 0.0

            mean_win = float(y_net[y_bin == 1].mean())
            mean_loss = float(y_net[y_bin == 0].mean())
            exp_prob_te = p_te * mean_win + (1.0 - p_te) * mean_loss

            pos_idx = val_ev_mask.to_numpy(bool)
            p_arr[pos_idx] = p_te
            r_arr[pos_idx] = reg_te
            exp_prob_arr[pos_idx] = exp_prob_te
            prior_arr[pos_idx] = prior
            p_sig_arr[pos_idx] = p_te >= p_th
            r_sig_arr[pos_idx] = reg_te >= r_th
            p50_sig_arr[pos_idx] = p_te >= 0.50

            top_splits = sorted(
                ((cols[k], v) for k, v in split_idx.items()), key=lambda kv: kv[1], reverse=True
            )[:10]
            record.update(
                {
                    "status": "trained",
                    "latest_train_settlement": train_df.index.max() + max_h,
                    "oof_n": int(len(oof_df)),
                    "oof_blocks": oof_blocks,
                    "cal_slope": cal_slope,
                    "cal_intercept": cal_int,
                    "chosen_p_threshold": float(p_th),
                    "chosen_reg_threshold": float(r_th),
                    "p_threshold_trials": p_trials,
                    "reg_threshold_trials": r_trials,
                    "top_splits": dict(top_splits),
                }
            )

        out_fold = pd.DataFrame(
            {
                "fold": int(fold["fold_index"]),
                "event": val_ev_mask.to_numpy(bool),
                "p_S": p_arr,
                "reg_net_S": r_arr,
                "exp_prob_net_S": exp_prob_arr,
                "prior_S": prior_arr,
                "sig_p_inner": p_sig_arr,
                "sig_p50": p50_sig_arr,
                "sig_reg_inner": r_sig_arr,
            },
            index=val_slice.index,
        )
        scored_parts.append(out_fold)
        full_val_outcomes_parts.append(full_outcomes.loc[val_slice.index])
        fold_audits.append(record)

    scored = pd.concat(scored_parts, verify_integrity=True)
    val_outcomes = pd.concat(full_val_outcomes_parts, verify_integrity=True)

    # Prediction diagnostics on settled candidate rows strictly inside val_end
    valid_pred = (
        scored["event"]
        & scored["p_S"].notna()
        & val_outcomes["label_S"].notna()
        & ((scored.index + max_h) <= val_end)
    )
    sub = scored.loc[valid_pred]
    sub_oc = val_outcomes.loc[valid_pred]

    pred_diag: dict[str, Any] = {"n": int(len(sub))}
    if len(sub) > 0:
        y = sub_oc["label_S"].to_numpy(dtype=np.float64)
        r_actual = sub_oc["net"].to_numpy(dtype=np.float64)
        p = np.clip(sub["p_S"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        pr = np.clip(sub["prior_S"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        rg = sub["reg_net_S"].to_numpy(dtype=np.float64)

        brier_p = compute_brier(y, p)
        brier_pr = compute_brier(y, pr)
        diff_brier = (p - y) ** 2 - (pr - y) ** 2
        q_sub = quarters(sub.index)

        auc_by_fold: dict[int, float] = {}
        for fid, part in sub.groupby("fold"):
            yf = sub_oc.loc[part.index, "label_S"].to_numpy(dtype=np.float64)
            pf = part["p_S"].to_numpy(dtype=np.float64)
            w, m = pf[yf >= 0.5], pf[yf < 0.5]
            if len(w) and len(m):
                auc_by_fold[int(fid)] = float((np.sign(w[:, None] - m).mean() + 1.0) / 2.0)

        p_rank_ic = float(pd.Series(p).corr(pd.Series(r_actual), method="spearman")) if np.std(p) > 1e-12 else None
        r_rank_ic = float(pd.Series(rg).corr(pd.Series(r_actual), method="spearman")) if np.std(rg) > 1e-12 else None

        pred_diag.update(
            {
                "brier": brier_p,
                "brier_prior": brier_pr,
                "brier_delta_vs_prior": float(diff_brier.mean()),
                "brier_delta_ci95": paired_interval(diff_brier, q_sub) if len(set(q_sub)) >= 2 else None,
                "mean_fold_auc": float(np.mean(list(auc_by_fold.values()))) if auc_by_fold else None,
                "auc_by_fold": auc_by_fold,
                "p_rank_ic": p_rank_ic,
                "reg_rank_ic": r_rank_ic,
                "reg_mae": float(np.mean(np.abs(rg - r_actual))),
                "prior_mae": float(np.mean(np.abs(np.median(r_actual) - r_actual))),
            }
        )

    # Evaluate replay for: unfiltered event baseline, inner-selected P threshold, fixed P>=0.50, inner-selected Reg threshold
    replays = {}
    for key, mask_col in (
        ("unfiltered_event", "event"),
        ("p_inner_selected", "sig_p_inner"),
        ("p_ge_050", "sig_p50"),
        ("reg_inner_selected", "sig_reg_inner"),
    ):
        replays[key] = smet.summarize_short_candidate(
            val_outcomes,
            scored[mask_col].astype(bool),
            raw_15m,
            timeframe=spec.timeframe,
            horizon_hours=spec.horizon_hours,
            val_start=val_start,
            val_end=val_end,
            fold_bounds=fold_bounds,
            compute_random=(key in ("p_inner_selected", "p_ge_050", "reg_inner_selected")),
        )

    return {
        "spec": asdict(spec),
        "feature_cols": cols,
        "prediction": pred_diag,
        "replays": replays,
        "folds": fold_audits,
        "scored": scored,
    }
