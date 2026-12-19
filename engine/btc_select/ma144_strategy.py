"""1h MA144/MA200 + Volume Structure + DEA-Bounded MACD Divergence Strategy for BTC Select.

Strategy logic (strictly causal on closed 15m -> 1h/4h/1d UTC bars):
- Long (B, enter_long):
  1. 1h close has meaningful negative deviation below 1h MA144 (default <= -1.8%, tunable).
  2. Within the prior 20 closed 1h bars, find the nearest high-volume bearish bar
     (close < open, body >= 0.25%, volume >= bear_vr * VolMA20).
  3. Current closed 1h bar first reclaims above that bearish bar's open on shrinking volume
     (vol <= shrink_ratio * bear_vol), emitted once on the 15m bar closing that 1h candle.
  4. Optional/tunable hard filter (and always fed as XGBoost features): 1h MACD bottom
     divergence (two adjacent negative MACD histogram peaks shrinking within the same
     slow-line DEA non-zero-crossing interval, supporting cross-segment and intra-segment peaks).

- Short (S, enter_short):
  1. Current closed 1h bar touches or comes near 1h MA144 or MA200 (straddling or within
     short_ma_dist_bps of MA144/MA200).
  2. Prints a high-volume bearish 1h candle (close < open, body >= 0.30%, volume >= short_vr * VolMA20).
  3. Optional/tunable hard filter (and always fed as XGBoost features): 1h MACD top
     divergence (two adjacent positive MACD histogram peaks shrinking within the same
     slow-line DEA non-zero-crossing interval).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import talib
from freqtrade.strategy import IntParameter, IStrategy
from pandas import DataFrame

STEP_15M = pd.Timedelta(minutes=15)
STEP_1H = pd.Timedelta(hours=1)
STEP_4H = pd.Timedelta(hours=4)
STEP_1D = pd.Timedelta(days=1)


def _safe_div(num: np.ndarray, den: np.ndarray, fill: float = np.nan) -> np.ndarray:
    out = np.full(num.shape, fill, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (den != 0.0)
    np.divide(num, den, out=out, where=valid)
    return out


def _talib_or_nan(length: int, min_bars: int, fn, *args: np.ndarray, **kwargs) -> np.ndarray:
    if length < min_bars:
        return np.full(length, np.nan, dtype=np.float64)
    return np.asarray(fn(*args, **kwargs), dtype=np.float64)


def _aggregate_complete_utc(df_15m: pd.DataFrame, freq: str, bars_per_bucket: int) -> pd.DataFrame:
    """Aggregate closed 15m UTC bars into complete higher-timeframe OHLCV bars."""
    if df_15m.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]).astype(
            {"date": "datetime64[ns, UTC]"}
        )
    dates = pd.to_datetime(df_15m["date"], utc=True).dt.as_unit("ns")
    bucket = dates.dt.floor(freq)
    grouped = df_15m.assign(_bucket=bucket).groupby("_bucket", sort=True)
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


def _merge_htf_causal(
    decision_times: pd.Series,
    htf_features: pd.DataFrame,
    htf_open_dates: pd.Series,
    period_delta: pd.Timedelta,
) -> pd.DataFrame:
    """Merge closed HTF features onto 15m bars strictly at or after HTF bar close."""
    n_base = len(decision_times)
    if htf_features.empty:
        return pd.DataFrame(
            {
                col: pd.Series(
                    pd.NaT if pd.api.types.is_datetime64_any_dtype(htf_features[col]) else np.nan,
                    index=range(n_base),
                    dtype=htf_features[col].dtype,
                )
                for col in htf_features.columns
            }
        )
    left = pd.DataFrame({"_dec": decision_times.dt.as_unit("ns").reset_index(drop=True)})
    right = htf_features.reset_index(drop=True).copy()
    right["_avail"] = pd.to_datetime(htf_open_dates, utc=True).dt.as_unit("ns").reset_index(drop=True) + period_delta
    merged = pd.merge_asof(
        left,
        right,
        left_on="_dec",
        right_on="_avail",
        direction="backward",
        allow_exact_matches=True,
    )
    return merged.drop(columns=["_dec", "_avail"])


def _compute_dea_bounded_macd_divergence(
    hist2: np.ndarray,
    dea: np.ndarray,
    close: np.ndarray,
    *,
    side: str,
    fresh_bars: int = 12,
    min_shrink_ratio: float = 0.92,
    min_p1_pct_of_price: float = 0.0010,
    min_p2_pct_of_price: float = 0.0003,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal MACD peak-shrinkage divergence within slow-line (DEA) zero-axis intervals.

    Resets peak memory whenever slow line DEA crosses 0 in either direction.
    Returns (div_flag, shrink_ratio, bars_since_confirm):
    - div_flag: 1.0 when active divergence is confirmed and fresh, else 0.0
    - shrink_ratio: |p2| / |p1| when active (smaller = stronger shrinkage), else 1.0
    - bars_since_confirm: bars elapsed since causal confirmation, else -1.0
    """
    n = len(hist2)
    sign = -1.0 if side == "bottom" else 1.0
    s = np.where(np.isfinite(hist2), hist2 * sign, np.nan)

    div_flag = np.zeros(n, dtype=np.float64)
    shrink_ratio = np.ones(n, dtype=np.float64)
    bars_since = np.full(n, -1.0, dtype=np.float64)

    completed_segments: list[tuple[int, float]] = []
    in_seg = False
    seg_peak_idx = -1
    seg_peak_val = 0.0
    seg_local_peaks: list[tuple[int, float]] = []
    cand_peak_idx = -1
    cand_peak_val = 0.0
    contracting_from_cand = False
    valley_after_cand = np.inf
    active_p2_idx = -1
    active_p2_val = 0.0
    active_ratio = 1.0
    active_confirm_idx = -1

    def _reset_all() -> None:
        nonlocal in_seg, seg_peak_idx, seg_peak_val, seg_local_peaks
        nonlocal cand_peak_idx, cand_peak_val, contracting_from_cand, valley_after_cand
        nonlocal active_p2_idx, active_p2_val, active_ratio, active_confirm_idx
        completed_segments.clear()
        in_seg = False
        seg_peak_idx = -1
        seg_peak_val = 0.0
        seg_local_peaks = []
        cand_peak_idx = -1
        cand_peak_val = 0.0
        contracting_from_cand = False
        valley_after_cand = np.inf
        active_p2_idx = -1
        active_p2_val = 0.0
        active_ratio = 1.0
        active_confirm_idx = -1

    def _valid_p1(idx_p: int, mag: float) -> bool:
        c = close[idx_p]
        return np.isfinite(c) and c > 0.0 and (mag / c) >= min_p1_pct_of_price

    def _valid_p2(idx_p: int, mag: float) -> bool:
        c = close[idx_p]
        return np.isfinite(c) and c > 0.0 and (mag / c) >= min_p2_pct_of_price

    def _check(confirm_i: int, p2_idx: int, p2_val: float) -> tuple[int, float, float, int] | None:
        if not _valid_p2(p2_idx, p2_val):
            return None
        if completed_segments and p2_idx == seg_peak_idx:
            _, p1_val = completed_segments[-1]
            if p1_val > 0.0 and p2_val < p1_val * min_shrink_ratio:
                return (p2_idx, p2_val, p2_val / p1_val, confirm_i)
        if len(seg_local_peaks) >= 2:
            earlier = [(k, v) for (k, v) in seg_local_peaks[:-1] if _valid_p1(k, v)]
            if earlier:
                _, p1_val = max(earlier, key=lambda kv: kv[1])
                lp2_idx, lp2_val = seg_local_peaks[-1]
                _, prev_val = seg_local_peaks[-2]
                if p1_val > 0.0 and lp2_val < p1_val * min_shrink_ratio and lp2_val < prev_val * min_shrink_ratio:
                    return (lp2_idx, lp2_val, lp2_val / p1_val, confirm_i)
        return None

    for i in range(1, n):
        v = s[i]
        v_prev = s[i - 1]
        d = dea[i]
        d_prev = dea[i - 1]
        if not (np.isfinite(v) and np.isfinite(v_prev) and np.isfinite(d) and np.isfinite(d_prev)):
            _reset_all()
            continue

        # Strictly reset peak memory whenever slow line DEA crosses 0.
        if (d_prev <= 0.0 and d > 0.0) or (d_prev >= 0.0 and d < 0.0):
            _reset_all()

        if v > 0.0:
            if not in_seg:
                in_seg = True
                seg_peak_idx = i
                seg_peak_val = v
                seg_local_peaks = []
                cand_peak_idx = i
                cand_peak_val = v
                contracting_from_cand = False
                valley_after_cand = v
            else:
                if v > seg_peak_val:
                    seg_peak_val = v
                    seg_peak_idx = i
                if not contracting_from_cand:
                    if v >= cand_peak_val:
                        cand_peak_val = v
                        cand_peak_idx = i
                        valley_after_cand = v
                    else:
                        contracting_from_cand = True
                        valley_after_cand = v
                        seg_local_peaks.append((cand_peak_idx, cand_peak_val))
                        res = _check(i, cand_peak_idx, cand_peak_val)
                        if res is not None:
                            active_p2_idx, active_p2_val, active_ratio, active_confirm_idx = res
                else:
                    if v < valley_after_cand:
                        valley_after_cand = v
                    elif v > v_prev:
                        if valley_after_cand <= cand_peak_val * 0.90 or v > cand_peak_val:
                            contracting_from_cand = False
                            cand_peak_idx = i
                            cand_peak_val = v
                            valley_after_cand = v
                        if active_confirm_idx >= 0 and v > active_p2_val:
                            active_confirm_idx = -1
        else:
            if in_seg:
                if not contracting_from_cand and cand_peak_idx >= 0:
                    seg_local_peaks.append((cand_peak_idx, cand_peak_val))
                    res = _check(i, cand_peak_idx, cand_peak_val)
                    if res is not None:
                        active_p2_idx, active_p2_val, active_ratio, active_confirm_idx = res
                if _valid_p1(seg_peak_idx, seg_peak_val):
                    completed_segments.append((seg_peak_idx, seg_peak_val))
                in_seg = False
                seg_local_peaks = []
                cand_peak_idx = -1
                cand_peak_val = 0.0
                contracting_from_cand = False
                valley_after_cand = np.inf

        if active_confirm_idx >= 0:
            age_confirm = i - active_confirm_idx
            age_peak = i - active_p2_idx
            if age_confirm <= fresh_bars and age_peak <= fresh_bars + 6 and not (v > active_p2_val):
                div_flag[i] = 1.0
                shrink_ratio[i] = float(active_ratio)
                bars_since[i] = float(age_confirm)
            else:
                active_confirm_idx = -1

    return div_flag, shrink_ratio, bars_since


class Ma144MacdReversal(IStrategy):
    """Causal 1h MA144/MA200 + volume structure + DEA-bounded MACD divergence strategy."""

    INTERFACE_VERSION: int = 3
    timeframe: str = "15m"
    can_short: bool = True
    minimal_roi: ClassVar[dict[str, float]] = {"0": 0.10}
    stoploss: float = -0.10
    use_exit_signal: bool = False
    startup_candle_count: int = 200
    btc_select_label_mode: str = "atr-tp25-sl20-72h-v1"

    # Optuna-tunable thresholds (integer parameters discovered automatically by btc-select).
    long_dev144_bps = IntParameter(120, 350, default=180, space="buy", optimize=True)
    long_bear_vr_x10 = IntParameter(12, 20, default=14, space="buy", optimize=True)
    long_shrink_pct = IntParameter(65, 95, default=85, space="buy", optimize=True)
    short_ma_dist_bps = IntParameter(60, 180, default=120, space="sell", optimize=True)
    short_vol_vr_x10 = IntParameter(12, 22, default=14, space="sell", optimize=True)
    require_macd_div = IntParameter(0, 1, default=1, space="buy", optimize=False)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe.copy()
        n = len(df)
        if n == 0:
            return df

        dates_15m = pd.to_datetime(df["date"], utc=True).dt.as_unit("ns")
        decision_times = dates_15m + STEP_15M
        o15 = np.ascontiguousarray(df["open"].to_numpy(dtype=np.float64))
        h15 = np.ascontiguousarray(df["high"].to_numpy(dtype=np.float64))
        l15 = np.ascontiguousarray(df["low"].to_numpy(dtype=np.float64))
        c15 = np.ascontiguousarray(df["close"].to_numpy(dtype=np.float64))
        v15 = np.ascontiguousarray(df["volume"].to_numpy(dtype=np.float64))

        # --- 15m local microstructure features ---
        rsi15 = _talib_or_nan(n, 15, talib.RSI, c15, timeperiod=14)
        ema15_f = _talib_or_nan(n, 16, talib.EMA, c15, timeperiod=16)
        ema15_s = _talib_or_nan(n, 48, talib.EMA, c15, timeperiod=48)
        atr15 = _talib_or_nan(n, 15, talib.ATR, h15, l15, c15, timeperiod=14)
        vma15 = _talib_or_nan(n, 20, talib.SMA, v15, timeperiod=20)
        c15_s = pd.Series(c15)

        feats_15m = pd.DataFrame(
            {
                "%-rsi_15m": rsi15,
                "%-ema_spread_15m": _safe_div(ema15_f - ema15_s, ema15_s),
                "%-atr_pct_15m": _safe_div(atr15, c15),
                "%-vol_ratio_15m": _safe_div(v15, vma15, fill=1.0),
                "%-ret_1_15m": c15_s.pct_change(1).to_numpy(dtype=np.float64),
                "%-ret_4_15m": c15_s.pct_change(4).to_numpy(dtype=np.float64),
                "%-body_pct_15m": _safe_div(c15 - o15, c15),
            },
            index=df.index,
        )

        # --- 1h primary signal & feature timeframe ---
        df_1h = _aggregate_complete_utc(df[["date", "open", "high", "low", "close", "volume"]], "1h", 4)
        n1h = len(df_1h)
        h1_cols: dict[str, np.ndarray] = {}
        if n1h > 0:
            o1 = np.ascontiguousarray(df_1h["open"].to_numpy(dtype=np.float64))
            h1 = np.ascontiguousarray(df_1h["high"].to_numpy(dtype=np.float64))
            l1 = np.ascontiguousarray(df_1h["low"].to_numpy(dtype=np.float64))
            c1 = np.ascontiguousarray(df_1h["close"].to_numpy(dtype=np.float64))
            v1 = np.ascontiguousarray(df_1h["volume"].to_numpy(dtype=np.float64))

            ma144 = _talib_or_nan(n1h, 144, talib.SMA, c1, timeperiod=144)
            ma200 = _talib_or_nan(n1h, 200, talib.SMA, c1, timeperiod=200)
            ema8_1h = _talib_or_nan(n1h, 8, talib.EMA, c1, timeperiod=8)
            ema24_1h = _talib_or_nan(n1h, 24, talib.EMA, c1, timeperiod=24)
            vma20_1h = _talib_or_nan(n1h, 20, talib.SMA, v1, timeperiod=20)
            rsi_1h = _talib_or_nan(n1h, 15, talib.RSI, c1, timeperiod=14)
            atr_1h = _talib_or_nan(n1h, 15, talib.ATR, h1, l1, c1, timeperiod=14)
            adx_1h = _talib_or_nan(n1h, 28, talib.ADX, h1, l1, c1, timeperiod=14)

            if n1h >= 20:
                bb_u, _, bb_l = talib.BBANDS(c1, timeperiod=20, nbdevup=2.0, nbdevdn=2.0, matype=0)
                bb_pos_1h = _safe_div(c1 - bb_l, bb_u - bb_l, fill=0.5)
                bb_pos_1h[~np.isfinite(bb_u) | ~np.isfinite(bb_l)] = np.nan
            else:
                bb_pos_1h = np.full(n1h, np.nan, dtype=np.float64)

            if n1h >= 34:
                dif_1h, dea_1h, mh_1h = talib.MACD(c1, fastperiod=12, slowperiod=26, signalperiod=9)
                dif_1h = np.asarray(dif_1h, dtype=np.float64)
                dea_1h = np.asarray(dea_1h, dtype=np.float64)
                hist2_1h = np.asarray(mh_1h, dtype=np.float64) * 2.0
            else:
                dif_1h = np.full(n1h, np.nan, dtype=np.float64)
                dea_1h = np.full(n1h, np.nan, dtype=np.float64)
                hist2_1h = np.full(n1h, np.nan, dtype=np.float64)

            dev144 = _safe_div(c1 - ma144, ma144)
            dev200 = _safe_div(c1 - ma200, ma200)
            low_dev144 = _safe_div(l1 - ma144, ma144)
            low_dev144_20 = pd.Series(low_dev144).rolling(20, min_periods=1).min().to_numpy(dtype=np.float64)
            ma144_slope = _safe_div(ma144 - np.roll(ma144, 12), np.roll(ma144, 12))
            ma144_slope[:12] = np.nan
            ma200_slope = _safe_div(ma200 - np.roll(ma200, 12), np.roll(ma200, 12))
            ma200_slope[:12] = np.nan
            vr_1h = _safe_div(v1, vma20_1h)
            body_1h = _safe_div(c1 - o1, o1)

            # DEA-bounded causal MACD divergence (bottom & top)
            bot_div, bot_shrink, bot_age = _compute_dea_bounded_macd_divergence(
                hist2_1h, dea_1h, c1, side="bottom", fresh_bars=12
            )
            top_div, top_shrink, top_age = _compute_dea_bounded_macd_divergence(
                hist2_1h, dea_1h, c1, side="top", fresh_bars=12
            )

            # Nearest left high-volume bearish bar structure + MA144/MA200 proximity
            bear_vr_th = float(self.long_bear_vr_x10.value) / 10.0
            shrink_th = float(self.long_shrink_pct.value) / 100.0
            dev_th = -float(self.long_dev144_bps.value) / 10_000.0
            short_dist_th = float(self.short_ma_dist_bps.value) / 10_000.0
            short_vr_th = float(self.short_vol_vr_x10.value) / 10.0
            need_div = int(self.require_macd_div.value) == 1

            left_bear_age = np.full(n1h, -1.0, dtype=np.float64)
            left_bear_vr = np.zeros(n1h, dtype=np.float64)
            left_bear_body = np.zeros(n1h, dtype=np.float64)
            close_vs_bear_open = np.zeros(n1h, dtype=np.float64)
            vol_vs_bear = np.ones(n1h, dtype=np.float64)
            reclaim_flag = np.zeros(n1h, dtype=np.float64)

            near_ma144_dist = np.minimum(
                np.minimum(np.abs(h1 - ma144), np.abs(o1 - ma144)), np.abs(c1 - ma144)
            )
            near_ma144_dist = _safe_div(near_ma144_dist, ma144)
            straddle_144 = (l1 <= ma144) & (ma144 <= h1)
            near_ma200_dist = np.minimum(
                np.minimum(np.abs(h1 - ma200), np.abs(o1 - ma200)), np.abs(c1 - ma200)
            )
            near_ma200_dist = _safe_div(near_ma200_dist, ma200)
            straddle_200 = (l1 <= ma200) & (ma200 <= h1)
            dist_nearest_ma = np.fmin(near_ma144_dist, near_ma200_dist)

            # Causal 1h trend:
            # - "down" when below MA144 with bearish 1h momentum (DIF < 0 or EMA8 < EMA24)
            # - "up" when 1h momentum is positive (DIF > 0 or DEA > 0 or EMA8 > EMA24)
            # - "flat" otherwise / warmup
            is_h1_down = (
                np.isfinite(dev144)
                & (dev144 <= -0.005)
                & (
                    (np.isfinite(dif_1h) & (dif_1h < 0.0))
                    | (np.isfinite(ema8_1h) & np.isfinite(ema24_1h) & (ema8_1h < ema24_1h))
                )
            )
            is_h1_up = ~is_h1_down & (
                (np.isfinite(dif_1h) & (dif_1h > 0.0))
                | (np.isfinite(dea_1h) & (dea_1h > 0.0))
                | (np.isfinite(ema8_1h) & np.isfinite(ema24_1h) & (ema8_1h > ema24_1h))
            )
            h1_trend_code = np.where(is_h1_up, 1.0, np.where(is_h1_down, -1.0, 0.0))

            h1_long_sig = np.zeros(n1h, dtype=np.float64)
            h1_short_sig = np.zeros(n1h, dtype=np.float64)
            used_bear_idx: set[int] = set()

            is_bear_bar = (
                (c1 < o1)
                & np.isfinite(vr_1h)
                & (vr_1h >= bear_vr_th)
                & ((o1 - c1) / np.where(o1 > 0.0, o1, np.nan) >= 0.0025)
            )

            for i in range(1, n1h):
                # Find nearest left high-volume bearish bar in [i-20, i-1]
                j_lo = max(0, i - 20)
                ref_j = -1
                for j in range(i - 1, j_lo - 1, -1):
                    if is_bear_bar[j]:
                        ref_j = j
                        break
                if ref_j >= 0:
                    ref_open = o1[ref_j]
                    left_bear_age[i] = float(i - ref_j)
                    left_bear_vr[i] = float(vr_1h[ref_j])
                    left_bear_body[i] = float((o1[ref_j] - c1[ref_j]) / ref_open) if ref_open > 0.0 else 0.0
                    close_vs_bear_open[i] = float((c1[i] - ref_open) / ref_open) if ref_open > 0.0 else 0.0
                    vol_vs_bear[i] = float(v1[i] / v1[ref_j]) if v1[ref_j] > 0.0 else 1.0

                    first_reclaim = c1[i] >= ref_open and c1[i - 1] < ref_open and (ref_j not in used_bear_idx)
                    if first_reclaim and vol_vs_bear[i] <= shrink_th:
                        reclaim_flag[i] = 1.0
                        if (
                            is_h1_down[i]
                            and np.isfinite(dev144[i])
                            and dev144[i] <= dev_th
                            and (not need_div or bot_div[i] > 0.5)
                        ):
                            h1_long_sig[i] = 1.0
                            used_bear_idx.add(ref_j)

                # Short candidate: near 1h MA144 or MA200 + high-volume bearish candle (+ optional MACD top div)
                if (
                    is_h1_up[i]
                    and c1[i] < o1[i]
                    and np.isfinite(vr_1h[i])
                    and vr_1h[i] >= short_vr_th
                    and o1[i] > 0.0
                    and ((o1[i] - c1[i]) / o1[i]) >= 0.003
                ):
                    near_144 = bool(straddle_144[i]) or (
                        np.isfinite(near_ma144_dist[i]) and near_ma144_dist[i] <= short_dist_th
                    )
                    near_200 = bool(straddle_200[i]) or (
                        np.isfinite(near_ma200_dist[i]) and near_ma200_dist[i] <= short_dist_th
                    )
                    if (near_144 or near_200) and (not need_div or top_div[i] > 0.5):
                        h1_short_sig[i] = 1.0

            h1_cols = {
                "%-h1_dev_ma144": dev144,
                "%-h1_dev_ma200": dev200,
                "%-h1_low_dev_ma144_20": low_dev144_20,
                "%-h1_ma144_ma200_spread": _safe_div(ma144 - ma200, ma200),
                "%-h1_ma144_slope_12": ma144_slope,
                "%-h1_ma200_slope_12": ma200_slope,
                "%-h1_dist_nearest_ma": dist_nearest_ma,
                "%-h1_touch_ma144": (straddle_144 | (near_ma144_dist <= short_dist_th)).astype(np.float64),
                "%-h1_touch_ma200": (straddle_200 | (near_ma200_dist <= short_dist_th)).astype(np.float64),
                "%-h1_vol_ratio_20": vr_1h,
                "%-h1_body_pct": body_1h,
                "%-h1_upper_wick_pct": _safe_div(h1 - np.maximum(o1, c1), c1),
                "%-h1_lower_wick_pct": _safe_div(np.minimum(o1, c1) - l1, c1),
                "%-h1_left_bear_age": left_bear_age,
                "%-h1_left_bear_vr": left_bear_vr,
                "%-h1_left_bear_body_pct": left_bear_body,
                "%-h1_close_vs_bear_open": close_vs_bear_open,
                "%-h1_vol_vs_bear": vol_vs_bear,
                "%-h1_reclaim_flag": reclaim_flag,
                "%-h1_macd_dif_pct": _safe_div(dif_1h, c1),
                "%-h1_macd_dea_pct": _safe_div(dea_1h, c1),
                "%-h1_macd_hist_pct": _safe_div(hist2_1h, c1),
                "%-h1_dea_above_zero": np.where(np.isfinite(dea_1h), (dea_1h > 0.0).astype(np.float64), np.nan),
                "%-h1_macd_bot_div": bot_div,
                "%-h1_macd_bot_shrink": bot_shrink,
                "%-h1_macd_bot_age": bot_age,
                "%-h1_macd_top_div": top_div,
                "%-h1_macd_top_shrink": top_shrink,
                "%-h1_macd_top_age": top_age,
                "%-h1_rsi_14": rsi_1h,
                "%-h1_atr_pct_14": _safe_div(atr_1h, c1),
                "%-h1_adx_14": adx_1h,
                "%-h1_bb_pos_20": bb_pos_1h,
                "_h1_trend_code": h1_trend_code,
                "_h1_long_sig": h1_long_sig,
                "_h1_short_sig": h1_short_sig,
                "_h1_close_time": (df_1h["date"] + STEP_1H).to_numpy(),
            }
            h1_feat_df = pd.DataFrame(h1_cols)
        else:
            h1_feat_df = pd.DataFrame(
                {
                    c: pd.Series(dtype=np.float64)
                    for c in (
                        "%-h1_dev_ma144",
                        "%-h1_dev_ma200",
                        "%-h1_low_dev_ma144_20",
                        "%-h1_ma144_ma200_spread",
                        "%-h1_ma144_slope_12",
                        "%-h1_ma200_slope_12",
                        "%-h1_dist_nearest_ma",
                        "%-h1_touch_ma144",
                        "%-h1_touch_ma200",
                        "%-h1_vol_ratio_20",
                        "%-h1_body_pct",
                        "%-h1_upper_wick_pct",
                        "%-h1_lower_wick_pct",
                        "%-h1_left_bear_age",
                        "%-h1_left_bear_vr",
                        "%-h1_left_bear_body_pct",
                        "%-h1_close_vs_bear_open",
                        "%-h1_vol_vs_bear",
                        "%-h1_reclaim_flag",
                        "%-h1_macd_dif_pct",
                        "%-h1_macd_dea_pct",
                        "%-h1_macd_hist_pct",
                        "%-h1_dea_above_zero",
                        "%-h1_macd_bot_div",
                        "%-h1_macd_bot_shrink",
                        "%-h1_macd_bot_age",
                        "%-h1_macd_top_div",
                        "%-h1_macd_top_shrink",
                        "%-h1_macd_top_age",
                        "%-h1_rsi_14",
                        "%-h1_atr_pct_14",
                        "%-h1_adx_14",
                        "%-h1_bb_pos_20",
                        "_h1_trend_code",
                        "_h1_long_sig",
                        "_h1_short_sig",
                    )
                }
            )
            h1_feat_df["_h1_close_time"] = pd.Series(dtype="datetime64[ns, UTC]")

        merged_1h = _merge_htf_causal(
            decision_times,
            h1_feat_df,
            df_1h["date"] if n1h > 0 else pd.Series(dtype="datetime64[ns, UTC]"),
            STEP_1H,
        )
        merged_1h.index = df.index

        # --- 4h & 1d background context via DataProvider (closed bars only) ---
        df_4h = self.dp.get_pair_dataframe(pair=metadata["pair"], timeframe="4h")
        if not df_4h.empty:
            c4 = np.ascontiguousarray(df_4h["close"].to_numpy(dtype=np.float64))
            h4 = np.ascontiguousarray(df_4h["high"].to_numpy(dtype=np.float64))
            l4 = np.ascontiguousarray(df_4h["low"].to_numpy(dtype=np.float64))
            n4 = len(df_4h)
            e4_f = _talib_or_nan(n4, 12, talib.EMA, c4, timeperiod=12)
            e4_s = _talib_or_nan(n4, 26, talib.EMA, c4, timeperiod=26)
            a4 = _talib_or_nan(n4, 15, talib.ATR, h4, l4, c4, timeperiod=14)
            mh4 = (
                np.asarray(talib.MACD(c4, fastperiod=12, slowperiod=26, signalperiod=9)[2], dtype=np.float64)
                if n4 >= 34
                else np.full(n4, np.nan, dtype=np.float64)
            )
            htf_4h = pd.DataFrame(
                {
                    "%-rsi_4h": _talib_or_nan(n4, 15, talib.RSI, c4, timeperiod=14),
                    "%-ema_spread_4h": _safe_div(e4_f - e4_s, e4_s),
                    "%-atr_pct_4h": _safe_div(a4, c4),
                    "%-adx_4h": _talib_or_nan(n4, 28, talib.ADX, h4, l4, c4, timeperiod=14),
                    "%-macd_hist_pct_4h": _safe_div(mh4, c4),
                    "%-ret_1_4h": pd.Series(c4).pct_change(1).to_numpy(dtype=np.float64),
                }
            )
            merged_4h = _merge_htf_causal(decision_times, htf_4h, df_4h["date"], STEP_4H)
        else:
            merged_4h = pd.DataFrame(
                {
                    c: np.full(n, np.nan, dtype=np.float64)
                    for c in (
                        "%-rsi_4h",
                        "%-ema_spread_4h",
                        "%-atr_pct_4h",
                        "%-adx_4h",
                        "%-macd_hist_pct_4h",
                        "%-ret_1_4h",
                    )
                }
            )
        merged_4h.index = df.index

        df_1d = self.dp.get_pair_dataframe(pair=metadata["pair"], timeframe="1d")
        if not df_1d.empty:
            cd = np.ascontiguousarray(df_1d["close"].to_numpy(dtype=np.float64))
            hd = np.ascontiguousarray(df_1d["high"].to_numpy(dtype=np.float64))
            ld = np.ascontiguousarray(df_1d["low"].to_numpy(dtype=np.float64))
            nd = len(df_1d)
            ed_f = _talib_or_nan(nd, 10, talib.EMA, cd, timeperiod=10)
            ed_s = _talib_or_nan(nd, 20, talib.EMA, cd, timeperiod=20)
            ad = _talib_or_nan(nd, 15, talib.ATR, hd, ld, cd, timeperiod=14)
            htf_1d = pd.DataFrame(
                {
                    "%-rsi_1d": _talib_or_nan(nd, 15, talib.RSI, cd, timeperiod=14),
                    "%-ema_spread_1d": _safe_div(ed_f - ed_s, ed_s),
                    "%-atr_pct_1d": _safe_div(ad, cd),
                    "%-adx_1d": _talib_or_nan(nd, 28, talib.ADX, hd, ld, cd, timeperiod=14),
                    "%-ret_1_1d": pd.Series(cd).pct_change(1).to_numpy(dtype=np.float64),
                }
            )
            merged_1d = _merge_htf_causal(decision_times, htf_1d, df_1d["date"], STEP_1D)
        else:
            merged_1d = pd.DataFrame(
                {
                    c: np.full(n, np.nan, dtype=np.float64)
                    for c in ("%-rsi_1d", "%-ema_spread_1d", "%-atr_pct_1d", "%-adx_1d", "%-ret_1_1d")
                }
            )
        merged_1d.index = df.index

        # Fire 1h signals strictly once on the 15m candle whose close matches the 1h candle close.
        h1_close_times = pd.to_datetime(merged_1h["_h1_close_time"], utc=True).dt.as_unit("ns")
        is_exact_1h_close = (h1_close_times == decision_times).fillna(False).to_numpy(dtype=bool)
        merged_1h["_is_exact_1h_close"] = is_exact_1h_close.astype(np.float64)
        merged_1h = merged_1h.drop(columns=["_h1_close_time"])

        extra_parts = [feats_15m, merged_1h, merged_4h, merged_1d]
        extra = pd.concat(extra_parts, axis=1)
        base = df.drop(columns=[c for c in extra.columns if c in df.columns])
        return pd.concat([base, extra], axis=1)

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        out = dataframe.copy()
        n = len(out)
        if n == 0:
            out["trend"] = pd.Series(dtype=object)
            out["enter_long"] = pd.Series(dtype=np.int64)
            out["enter_short"] = pd.Series(dtype=np.int64)
            return out

        t_code = out["_h1_trend_code"].fillna(0.0).to_numpy(dtype=np.float64)
        trend_arr = np.where(t_code > 0.5, "up", np.where(t_code < -0.5, "down", "flat"))

        exact_close = out["_is_exact_1h_close"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5
        long_1h = out["_h1_long_sig"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5
        short_1h = out["_h1_short_sig"].fillna(0.0).to_numpy(dtype=np.float64) > 0.5

        out["trend"] = pd.Series(trend_arr, index=out.index, dtype=object)
        out["enter_long"] = np.where(exact_close & long_1h & (t_code < -0.5), 1, 0).astype(np.int64)
        out["enter_short"] = np.where(exact_close & short_1h & (t_code > 0.5), 1, 0).astype(np.int64)
        return out

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe
