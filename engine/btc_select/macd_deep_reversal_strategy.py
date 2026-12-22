"""Causal 4h Deep-Water Negative MACD Shrinking Reversal (Long-Only) Strategy for BTC Select.

Candidate logic (strictly causal on closed 15m -> 1h/4h/1d UTC bars):
- Long (B, enter_long):
  1. Completed 4h bar is underwater: DIF < 0, DEA < 0, and MACD histogram (2*(DIF-DEA)) < 0.
  2. Dual-line depth gate: causal rolling 180d percentile rank of DEA/close <= dea_rank_max_pct%
     (and optionally DIF/close <= dea_rank_max_pct% when require_dif_deep == 1).
  3. Current negative MACD wave reached a meaningful trough |hist2/close| >= min_trough_bps bps.
  4. Histogram begins shrinking (consec_shrink >= min_shrink_bars) while still negative,
     optionally re-arming when a strictly deeper trough prints inside the same negative wave.
  5. Emitted strictly once on the 15m bar closing that 4h candle.
- Short (S, enter_short): disabled (always 0; long-only screening strategy).

Downstream XGBoost + monotonic Platt sigmoid calibration scores each candidate using
multi-timeframe, dual-line depth, peak-ratio (climax vs secondary decay), volume absorption
(effort-per-range & bear-open distance), and candle-pin morphology features.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import talib
from freqtrade.strategy import IStrategy, IntParameter
from pandas import DataFrame

from .candles import STEP, aggregate
from .price_action_strategies import _four_hour, _map_completed_bars

STEP_1H = pd.Timedelta(hours=1)
STEP_1D = pd.Timedelta(days=1)
ROLL_180D_BARS = 1080
ROLL_MIN_BARS = 120


def _safe_div(num: np.ndarray, den: np.ndarray, fill: float = np.nan) -> np.ndarray:
    out = np.full(num.shape, fill, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (den != 0.0)
    np.divide(num, den, out=out, where=valid)
    return out


def _talib_or_nan(length: int, min_bars: int, fn, *args: np.ndarray, **kwargs) -> np.ndarray:
    if length < min_bars:
        return np.full(length, np.nan, dtype=np.float64)
    return np.asarray(fn(*args, **kwargs), dtype=np.float64)


def _aggregate_complete_utc(frame: DataFrame, freq: str, bars_per_bucket: int) -> DataFrame:
    """Aggregate closed 15m UTC bars into strictly complete higher-timeframe OHLCV bars."""
    if frame.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]).astype(
            {"date": "datetime64[ns, UTC]"}
        )
    dates = pd.to_datetime(frame["date"], utc=True).dt.as_unit("ns")
    bucket = dates.dt.floor(freq)
    grouped = frame.assign(_bucket=bucket).groupby("_bucket", sort=True)
    out = pd.DataFrame(
        {
            "date": grouped["date"].first(),
            "open": grouped["open"].first().to_numpy(dtype=np.float64),
            "high": grouped["high"].max().to_numpy(dtype=np.float64),
            "low": grouped["low"].min().to_numpy(dtype=np.float64),
            "close": grouped["close"].last().to_numpy(dtype=np.float64),
            "volume": grouped["volume"].sum().to_numpy(dtype=np.float64),
            "_count": grouped["close"].size().to_numpy(dtype=np.int64),
        }
    ).reset_index(drop=True)
    out = out.loc[out["_count"] == bars_per_bucket].drop(columns=["_count"]).reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"], utc=True).dt.as_unit("ns")
    return out


def _merge_htf_segment_safe(
    frame_15m: DataFrame,
    htf_bars: DataFrame,
    feature_cols: list[str],
    step: pd.Timedelta,
) -> dict[str, np.ndarray]:
    """Map closed HTF features onto 15m bars without carrying stale data across gaps."""
    n = len(frame_15m)
    if n == 0 or htf_bars.empty:
        return {col: np.full(n, np.nan, dtype=np.float64) for col in feature_cols}

    dates = pd.to_datetime(frame_15m["date"], utc=True).dt.as_unit("ns")
    decision = pd.DatetimeIndex(dates + STEP)
    available = pd.DatetimeIndex(pd.to_datetime(htf_bars["date"], utc=True).dt.as_unit("ns") + step)
    loc = available.searchsorted(decision, side="right") - 1
    valid = loc >= 0
    if valid.any():
        positions = np.flatnonzero(valid)
        mapped = available.take(loc[valid])
        seg_start = dates.where(dates.diff().ne(STEP)).ffill() + STEP
        fresh = (decision[valid] - mapped < step) & (
            mapped.asi8 >= pd.DatetimeIndex(seg_start.iloc[positions]).asi8
        )
        valid[positions] = fresh

    mapped_cols: dict[str, np.ndarray] = {}
    for col in feature_cols:
        arr = np.full(n, np.nan, dtype=np.float64)
        if valid.any():
            arr[valid] = htf_bars[col].to_numpy(dtype=np.float64)[loc[valid]]
        mapped_cols[col] = arr
    return mapped_cols


def _compute_1h_segment_features(seg: DataFrame) -> DataFrame:
    """Strictly causal 1h micro-reversal context on one contiguous 1h segment."""
    out = seg.copy()
    n = len(out)
    c = np.ascontiguousarray(out["close"].to_numpy(dtype=np.float64))
    low = np.ascontiguousarray(out["low"].to_numpy(dtype=np.float64))
    s_c = pd.Series(c)

    if n >= 34:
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
        hist2 = np.full(n, np.nan, dtype=np.float64)

    dif_prev4 = np.roll(dif, 4)
    dif_prev4[:4] = np.nan
    out["%-1h_dif_slope_4h"] = _safe_div(dif - dif_prev4, c, fill=np.nan)
    out["%-1h_rsi14"] = _talib_or_nan(n, 15, talib.RSI, c, timeperiod=14) / 100.0

    low_cur4 = pd.Series(low).rolling(4, min_periods=4).min().to_numpy(dtype=np.float64)
    low_prev8 = pd.Series(low).shift(4).rolling(8, min_periods=8).min().to_numpy(dtype=np.float64)
    stopped_nl = np.where(
        np.isfinite(low_cur4) & np.isfinite(low_prev8),
        (low_cur4 > low_prev8).astype(np.float64),
        np.nan,
    )
    out["%-1h_stopped_new_low"] = stopped_nl

    low_cur12 = pd.Series(low).rolling(12, min_periods=6).min().to_numpy(dtype=np.float64)
    low_prev24 = pd.Series(low).shift(12).rolling(24, min_periods=12).min().to_numpy(dtype=np.float64)
    h_cur12 = pd.Series(hist2).rolling(12, min_periods=6).min().to_numpy(dtype=np.float64)
    h_prev24 = pd.Series(hist2).shift(12).rolling(24, min_periods=12).min().to_numpy(dtype=np.float64)
    has_div_inputs = (
        np.isfinite(low_cur12)
        & np.isfinite(low_prev24)
        & np.isfinite(h_cur12)
        & np.isfinite(h_prev24)
    )
    bot_div = np.where(
        has_div_inputs,
        ((low_cur12 <= low_prev24 * 1.005) & (h_cur12 > h_prev24 * 0.85) & (h_prev24 < 0.0)).astype(
            np.float64
        ),
        np.nan,
    )
    out["%-1h_bot_div"] = bot_div
    return out


def _compute_1d_segment_features(seg: DataFrame) -> DataFrame:
    """Strictly causal 1d macro regime context on one contiguous 1d segment."""
    out = seg.copy()
    n = len(out)
    c = np.ascontiguousarray(out["close"].to_numpy(dtype=np.float64))
    ma60 = pd.Series(c).rolling(60, min_periods=20).mean().to_numpy(dtype=np.float64)
    out["%-1d_dev_ma60"] = _safe_div(c - ma60, ma60, fill=np.nan)
    out["%-1d_rsi14"] = _talib_or_nan(n, 15, talib.RSI, c, timeperiod=14) / 100.0
    return out


def _compute_4h_segment(
    seg: DataFrame,
    *,
    dea_rank_max: float,
    require_dif_deep: bool,
    min_trough_frac: float,
    min_shrink_bars: int,
    rearm_new_trough: bool,
) -> DataFrame:
    """Compute strictly causal 4h MACD depth, peak ratios, absorption features, trend, and long signals."""
    out = seg.copy()
    n = len(out)
    o = np.ascontiguousarray(out["open"].to_numpy(dtype=np.float64))
    h = np.ascontiguousarray(out["high"].to_numpy(dtype=np.float64))
    low = np.ascontiguousarray(out["low"].to_numpy(dtype=np.float64))
    c = np.ascontiguousarray(out["close"].to_numpy(dtype=np.float64))
    v = np.ascontiguousarray(out["volume"].to_numpy(dtype=np.float64))
    s_c = pd.Series(c)

    if n >= 35:
        ema12 = s_c.ewm(span=12, adjust=False).mean().to_numpy(dtype=np.float64, copy=True)
        ema26 = s_c.ewm(span=26, adjust=False).mean().to_numpy(dtype=np.float64, copy=True)
        dif = (ema12 - ema26).copy()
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
        pd.Series(dif_pct)
        .rolling(ROLL_180D_BARS, min_periods=ROLL_MIN_BARS)
        .rank(pct=True)
        .to_numpy(dtype=np.float64)
    )
    dea_rank180 = (
        pd.Series(dea_pct)
        .rolling(ROLL_180D_BARS, min_periods=ROLL_MIN_BARS)
        .rank(pct=True)
        .to_numpy(dtype=np.float64)
    )

    atr14 = _talib_or_nan(n, 15, talib.ATR, h, low, c, timeperiod=14)
    rsi14 = _talib_or_nan(n, 15, talib.RSI, c, timeperiod=14) / 100.0
    ma5 = pd.Series(c).rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
    ma60 = pd.Series(c).rolling(60, min_periods=60).mean().to_numpy(dtype=np.float64)
    ma144 = pd.Series(c).rolling(144, min_periods=60).mean().to_numpy(dtype=np.float64)

    prior_vma20 = pd.Series(v).shift(1).rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
    vol_ratio20 = _safe_div(v, prior_vma20, fill=1.0)
    vol_ratio20 = np.where(np.isfinite(prior_vma20), np.clip(vol_ratio20, 0.0, 25.0), np.nan)
    max_v_6b = pd.Series(v).rolling(6, min_periods=1).max().to_numpy(dtype=np.float64)
    vol_vs_peak6 = _safe_div(v, max_v_6b, fill=0.0)

    rng = np.maximum(h - low, 0.0)
    lwick = np.maximum(np.minimum(o, c) - low, 0.0)
    lwick_ratio = _safe_div(lwick, rng, fill=0.0)
    prev_lwick_ratio = np.roll(lwick_ratio, 1)
    prev_lwick_ratio[0] = 0.0
    no_pin_2b = ((lwick_ratio < 0.40) & (prev_lwick_ratio < 0.45)).astype(np.float64)

    range_atr = _safe_div(rng, atr14, fill=np.nan)
    effort_per_range = _safe_div(vol_ratio20, np.maximum(range_atr, 0.20), fill=np.nan)
    effort_per_range = np.where(np.isfinite(effort_per_range), np.clip(effort_per_range, 0.0, 25.0), np.nan)

    body_pct = _safe_div(c - o, o, fill=0.0)
    dif_d1 = np.diff(dif, prepend=np.nan)
    dif_d2 = np.diff(dif_d1, prepend=np.nan)
    dif_accel = _safe_div(dif_d2, c, fill=np.nan)

    # Supply absorption: distance to nearest high-volume bearish bar's open in [t-10, t-1]
    is_big_bear = (
        (c < o)
        & np.isfinite(vol_ratio20)
        & (vol_ratio20 >= 1.5)
        & (_safe_div(o - c, o, fill=0.0) >= 0.01)
    )
    dist_bear_open = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        lo = max(0, t - 10)
        ref_j = -1
        for j in range(t - 1, lo - 1, -1):
            if is_big_bear[j]:
                ref_j = j
                break
        if ref_j < 0:
            # Fallback: deepest bearish bar in [t-10, t-1] so candidate rows are never dropped by NaN
            worst_drop = 0.0
            for j in range(t - 1, lo - 1, -1):
                if c[j] < o[j] and o[j] > 0.0:
                    drop = (o[j] - c[j]) / o[j]
                    if drop > worst_drop:
                        worst_drop = drop
                        ref_j = j
        if ref_j >= 0 and o[ref_j] > 0.0:
            dist_bear_open[t] = (c[t] - o[ref_j]) / o[ref_j]

    # Wave-by-wave causal state machine for trough, peak ratios, bottom divergence, and long signal
    trough_pct_arr = np.zeros(n, dtype=np.float64)
    peak_ratio_prev1 = np.ones(n, dtype=np.float64)
    peak_ratio_max3 = np.ones(n, dtype=np.float64)
    wave_bars_arr = np.zeros(n, dtype=np.float64)
    shrink_ep_arr = np.zeros(n, dtype=np.float64)
    shrink_1b_arr = np.zeros(n, dtype=np.float64)
    shrink_trough_arr = np.zeros(n, dtype=np.float64)
    bot_div_4h = np.zeros(n, dtype=np.float64)
    sig_b = np.zeros(n, dtype=np.int64)

    completed_clean_mags: list[float] = []
    in_neg = False
    wave_len = 0
    trough_hist = 0.0
    trough_mag_frac = 0.0
    trough_low = np.inf
    consec_shrink = 0
    prev_was_shrink = False
    shrink_episodes = 0
    armed = True
    dea_side_trough_hist = np.nan
    dea_side_trough_low = np.nan

    for t in range(1, n):
        hv = hist2[t]
        hp = hist2[t - 1]
        dv = dif[t]
        ev = dea[t]
        ep = dea[t - 1]
        mpv = hist_pct[t]

        if not (np.isfinite(hv) and np.isfinite(hp) and np.isfinite(dv) and np.isfinite(ev) and np.isfinite(mpv)):
            in_neg = False
            wave_len = 0
            trough_hist = 0.0
            trough_mag_frac = 0.0
            trough_low = np.inf
            consec_shrink = 0
            prev_was_shrink = False
            shrink_episodes = 0
            armed = True
            dea_side_trough_hist = np.nan
            dea_side_trough_low = np.nan
            continue

        if np.isfinite(ep) and ((ep <= 0.0 < ev) or (ep >= 0.0 > ev)):
            dea_side_trough_hist = np.nan
            dea_side_trough_low = np.nan

        if hv < 0.0:
            if not in_neg:
                in_neg = True
                wave_len = 1
                trough_hist = hv
                trough_mag_frac = abs(mpv)
                trough_low = low[t]
                consec_shrink = 0
                prev_was_shrink = False
                shrink_episodes = 0
                armed = True
            else:
                wave_len += 1
                if hv < trough_hist:
                    trough_hist = hv
                    if rearm_new_trough:
                        armed = True
                if abs(mpv) > trough_mag_frac:
                    trough_mag_frac = abs(mpv)
                if low[t] < trough_low:
                    trough_low = low[t]

                is_shrink = hv > hp
                if is_shrink:
                    consec_shrink += 1
                    if not prev_was_shrink:
                        shrink_episodes += 1
                else:
                    consec_shrink = 0
                prev_was_shrink = is_shrink

            trough_pct_arr[t] = -trough_mag_frac
            wave_bars_arr[t] = float(wave_len)
            shrink_ep_arr[t] = float(shrink_episodes)
            if hp < 0.0:
                shrink_1b_arr[t] = float(np.clip(1.0 - hv / hp, -2.0, 2.0))
            if trough_hist < 0.0:
                shrink_trough_arr[t] = float(np.clip(1.0 - hv / trough_hist, 0.0, 2.0))

            if completed_clean_mags:
                p1 = completed_clean_mags[-1]
                if p1 > 1e-9:
                    peak_ratio_prev1[t] = float(np.clip(trough_mag_frac / p1, 0.0, 20.0))
                m3 = max(completed_clean_mags[-3:])
                if m3 > 1e-9:
                    peak_ratio_max3[t] = float(np.clip(trough_mag_frac / m3, 0.0, 20.0))

            if (
                np.isfinite(dea_side_trough_hist)
                and trough_low < dea_side_trough_low
                and trough_hist > dea_side_trough_hist * 0.90
            ):
                bot_div_4h[t] = 1.0

            # Evaluate candidate trigger strictly at bar t
            underwater = dv < 0.0 and ev < 0.0
            dea_deep = np.isfinite(dea_rank180[t]) and dea_rank180[t] <= dea_rank_max
            dif_deep = (not require_dif_deep) or (
                np.isfinite(dif_rank180[t]) and dif_rank180[t] <= dea_rank_max
            )
            trough_ok = trough_mag_frac >= min_trough_frac
            if armed and underwater and dea_deep and dif_deep and trough_ok and consec_shrink >= min_shrink_bars:
                sig_b[t] = 1
                armed = False
        else:
            if in_neg:
                if wave_len >= 2 and trough_mag_frac > 0.0:
                    completed_clean_mags.append(trough_mag_frac)
                if not np.isfinite(dea_side_trough_hist) or trough_hist < dea_side_trough_hist:
                    dea_side_trough_hist = trough_hist
                    dea_side_trough_low = trough_low
            in_neg = False
            wave_len = 0
            trough_hist = 0.0
            trough_mag_frac = 0.0
            trough_low = np.inf
            consec_shrink = 0
            prev_was_shrink = False
            shrink_episodes = 0
            armed = True

    is_down = np.isfinite(dif) & np.isfinite(dea) & np.isfinite(hist2) & (dif < 0.0) & (dea < 0.0) & (hist2 < 0.0)
    is_up = np.isfinite(dif) & np.isfinite(dea) & np.isfinite(hist2) & (dif > 0.0) & (dea > 0.0) & (hist2 > 0.0)
    state = np.where(is_down, "down", np.where(is_up, "up", "flat"))

    feats = pd.DataFrame(
        {
            "%-macd_dif_pct_4h": dif_pct,
            "%-macd_dea_pct_4h": dea_pct,
            "%-macd_hist_pct_4h": hist_pct,
            "%-macd_trough_pct_4h": trough_pct_arr,
            "%-macd_dif_rank180_4h": dif_rank180,
            "%-macd_dea_rank180_4h": dea_rank180,
            "%-macd_peak_ratio_prev1_4h": peak_ratio_prev1,
            "%-macd_peak_ratio_max3_4h": peak_ratio_max3,
            "%-macd_wave_bars_4h": wave_bars_arr,
            "%-macd_shrink_episode_4h": shrink_ep_arr,
            "%-macd_shrink_1b_pct_4h": shrink_1b_arr,
            "%-macd_shrink_trough_pct_4h": shrink_trough_arr,
            "%-macd_dif_accel_4h": dif_accel,
            "%-macd_bot_div_4h": bot_div_4h,
            "%-dist_bear_open_4h": dist_bear_open,
            "%-vol_vs_peak6_4h": vol_vs_peak6,
            "%-vol_ratio20_4h": vol_ratio20,
            "%-effort_per_range_4h": effort_per_range,
            "%-lwick_ratio_4h": lwick_ratio,
            "%-no_pin_2b_4h": no_pin_2b,
            "%-body_pct_4h": body_pct,
            "%-range_atr_4h": range_atr,
            "%-dev_ma5_4h": _safe_div(c - ma5, ma5),
            "%-dev_ma60_4h": _safe_div(c - ma60, ma60),
            "%-dev_ma144_4h": _safe_div(c - ma144, ma144),
            "%-rsi14_4h": rsi14,
            "%-atr_pct_4h": _safe_div(atr14, c),
            "sig_B": sig_b,
            "state": state,
        },
        index=out.index,
    )
    return pd.concat([out, feats], axis=1)


_FOUR_HOUR_FEATURE_COLS: tuple[str, ...] = (
    "%-macd_dif_pct_4h",
    "%-macd_dea_pct_4h",
    "%-macd_hist_pct_4h",
    "%-macd_trough_pct_4h",
    "%-macd_dif_rank180_4h",
    "%-macd_dea_rank180_4h",
    "%-macd_peak_ratio_prev1_4h",
    "%-macd_peak_ratio_max3_4h",
    "%-macd_wave_bars_4h",
    "%-macd_shrink_episode_4h",
    "%-macd_shrink_1b_pct_4h",
    "%-macd_shrink_trough_pct_4h",
    "%-macd_dif_accel_4h",
    "%-macd_bot_div_4h",
    "%-dist_bear_open_4h",
    "%-vol_vs_peak6_4h",
    "%-vol_ratio20_4h",
    "%-effort_per_range_4h",
    "%-lwick_ratio_4h",
    "%-no_pin_2b_4h",
    "%-body_pct_4h",
    "%-range_atr_4h",
    "%-dev_ma5_4h",
    "%-dev_ma60_4h",
    "%-dev_ma144_4h",
    "%-rsi14_4h",
    "%-atr_pct_4h",
)
_ONE_HOUR_FEATURE_COLS: tuple[str, ...] = (
    "%-1h_dif_slope_4h",
    "%-1h_rsi14",
    "%-1h_stopped_new_low",
    "%-1h_bot_div",
)
_ONE_DAY_FEATURE_COLS: tuple[str, ...] = (
    "%-1d_dev_ma60",
    "%-1d_rsi14",
)


class Macd4hDeepReversal(IStrategy):
    """Causal 4h deep-water negative MACD shrinking reversal (long-only) strategy."""

    INTERFACE_VERSION: int = 3
    timeframe: str = "15m"
    can_short: bool = True
    minimal_roi: ClassVar[dict[str, float]] = {"0": 0.10}
    stoploss: float = -0.10
    use_exit_signal: bool = False
    startup_candle_count: int = 2304
    btc_select_label_mode: str = "atr-tp25-sl20-72h-v1"
    btc_select_alert_trends: ClassVar[dict[str, str]] = {"B": "down", "S": "up"}

    dea_rank_max_pct = IntParameter(15, 50, default=35, space="buy", optimize=True)
    require_dif_deep = IntParameter(0, 1, default=1, space="buy", optimize=True)
    min_trough_bps = IntParameter(20, 100, default=30, space="buy", optimize=True)
    min_shrink_bars = IntParameter(1, 2, default=1, space="buy", optimize=True)
    rearm_new_trough = IntParameter(0, 1, default=1, space="buy", optimize=False)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        out = dataframe.copy()
        n = len(out)
        out["enter_long"] = np.zeros(n, dtype=np.int64)
        out["enter_short"] = np.zeros(n, dtype=np.int64)
        out["trend"] = pd.Series(["flat"] * n, index=out.index, dtype=object)

        if n == 0:
            empty_cols = {
                col: pd.Series(dtype=np.float64, index=out.index)
                for col in (*_FOUR_HOUR_FEATURE_COLS, *_ONE_HOUR_FEATURE_COLS, *_ONE_DAY_FEATURE_COLS)
            }
            return pd.concat([out, pd.DataFrame(empty_cols, index=out.index)], axis=1)

        bars_4h = _four_hour(out)
        features: dict[str, np.ndarray] = {
            col: np.full(n, np.nan, dtype=np.float64) for col in _FOUR_HOUR_FEATURE_COLS
        }

        if not bars_4h.empty:
            pieces = []
            for _, seg in bars_4h.groupby("segment", sort=False):
                pieces.append(
                    _compute_4h_segment(
                        seg.reset_index(drop=True),
                        dea_rank_max=float(self.dea_rank_max_pct.value) / 100.0,
                        require_dif_deep=int(self.require_dif_deep.value) == 1,
                        min_trough_frac=float(self.min_trough_bps.value) / 10_000.0,
                        min_shrink_bars=int(self.min_shrink_bars.value),
                        rearm_new_trough=int(self.rearm_new_trough.value) == 1,
                    )
                )
            bars_4h = pd.concat(pieces, ignore_index=True)
            loc, valid, exact = _map_completed_bars(out, bars_4h)
            if valid.any():
                out.iloc[np.flatnonzero(valid), out.columns.get_loc("trend")] = bars_4h["state"].to_numpy()[
                    loc[valid]
                ]
                for col in _FOUR_HOUR_FEATURE_COLS:
                    arr = features[col]
                    arr[valid] = bars_4h[col].to_numpy(dtype=np.float64)[loc[valid]]
            if exact.any():
                out.iloc[np.flatnonzero(exact), out.columns.get_loc("enter_long")] = (
                    bars_4h["sig_B"].to_numpy(dtype=np.int64)[loc[exact]]
                )

        # 1h micro-reversal context (strictly complete contiguous 1h segments)
        ohlcv = out[["date", "open", "high", "low", "close", "volume"]]
        bars_1h = _aggregate_complete_utc(ohlcv, "1h", 4)
        if not bars_1h.empty:
            bars_1h["segment"] = bars_1h["date"].diff().ne(STEP_1H).cumsum()
            h1_pieces = [
                _compute_1h_segment_features(seg.reset_index(drop=True))
                for _, seg in bars_1h.groupby("segment", sort=False)
            ]
            bars_1h = pd.concat(h1_pieces, ignore_index=True)
        features.update(_merge_htf_segment_safe(out, bars_1h, list(_ONE_HOUR_FEATURE_COLS), STEP_1H))

        # 1d macro regime context (strictly complete contiguous UTC 1d segments)
        bars_1d = aggregate(ohlcv, "1d")
        if not bars_1d.empty:
            bars_1d["segment"] = bars_1d["date"].diff().ne(STEP_1D).cumsum()
            d1_pieces = [
                _compute_1d_segment_features(seg.reset_index(drop=True))
                for _, seg in bars_1d.groupby("segment", sort=False)
            ]
            bars_1d = pd.concat(d1_pieces, ignore_index=True)
        features.update(_merge_htf_segment_safe(out, bars_1d, list(_ONE_DAY_FEATURE_COLS), STEP_1D))

        base = out.drop(columns=[col for col in features if col in out.columns])
        return pd.concat([base, pd.DataFrame(features, index=out.index)], axis=1)

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe
