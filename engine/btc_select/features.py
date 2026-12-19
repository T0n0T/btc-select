"""Causal multi-timeframe TA-Lib indicators, gap detection, and incremental CZSC features."""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd
import talib
from czsc import CZSC, Direction, Freq, Mark, RawBar

from .candles import aggregate

STEP_15M = pd.Timedelta(minutes=15)
STEP_4H = pd.Timedelta(hours=4)
STEP_1D = pd.Timedelta(days=1)

REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = ("date", "open", "high", "low", "close", "volume")
CZSC_TIMEFRAMES: tuple[str, ...] = ("15m", "4h", "1d")

_TF_CONFIG: dict[str, tuple[pd.Timedelta, Freq]] = {
    "15m": (STEP_15M, Freq.F15),
    "4h": (STEP_4H, Freq.F240),
    "1d": (STEP_1D, Freq.D),
}


def validate_ohlcv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a closed 15m UTC OHLCV frame and return a clean UTC-ns RangeIndex copy."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("frame must be a pandas DataFrame")

    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing required columns: {missing}")

    for flag_col in ("is_closed", "closed"):
        if flag_col in frame.columns:
            flag_vals = frame[flag_col]
            if flag_vals.isna().any() or not bool(flag_vals.astype(bool).all()):
                raise ValueError(f"Input frame contains unclosed bars ({flag_col}=False)")

    if frame.empty:
        out = frame[list(REQUIRED_OHLCV_COLUMNS)].copy()
        out["date"] = pd.to_datetime(out["date"], utc=True).astype("datetime64[ns, UTC]")
        for col in ("open", "high", "low", "close", "volume"):
            out[col] = out[col].astype(np.float64)
        return out.reset_index(drop=True)

    date_series = frame["date"]
    if not pd.api.types.is_datetime64_any_dtype(date_series):
        raise ValueError("date column must be a UTC tz-aware datetime64 dtype")
    if date_series.dt.tz is None:
        raise ValueError("date column must be UTC tz-aware (got tz-naive timestamps)")
    if date_series.isna().any():
        raise ValueError("date column must not contain NaT values")

    dates_utc = date_series.dt.tz_convert("UTC").dt.as_unit("ns")
    if not dates_utc.is_monotonic_increasing:
        raise ValueError("date column must be sorted in ascending chronological order")
    if dates_utc.duplicated().any():
        raise ValueError("date column must not contain duplicate timestamps")
    if not bool((dates_utc.dt.floor("15min") == dates_utc).all()):
        raise ValueError("date column timestamps must be aligned to 15-minute UTC open boundaries")

    work = pd.DataFrame({"date": dates_utc.reset_index(drop=True)})
    for col in ("open", "high", "low", "close", "volume"):
        try:
            arr = pd.to_numeric(frame[col], errors="raise").to_numpy(dtype=np.float64)
        except Exception as exc:
            raise ValueError(f"Column {col!r} must contain numeric values") from exc
        if not np.isfinite(arr).all():
            raise ValueError(f"Column {col!r} must contain only finite numeric values")
        work[col] = arr

    if (work["high"] < work["low"]).any():
        raise ValueError("Invalid OHLCV bars: high < low detected")
    if (work["volume"] < 0).any():
        raise ValueError("Invalid OHLCV bars: negative volume detected")

    return work


def _safe_div(num: np.ndarray, den: np.ndarray, fill: float = np.nan) -> np.ndarray:
    """Elementwise division avoiding zero/non-finite denominator warnings."""
    out = np.full(num.shape, fill, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (den != 0.0)
    np.divide(num, den, out=out, where=valid)
    return out


def _talib_or_nan(length: int, min_bars: int, fn: Any, *args: np.ndarray, **kwargs: Any) -> np.ndarray:
    """Call a TA-Lib indicator safely when short inputs have fewer bars than required."""
    if length < min_bars:
        return np.full(length, np.nan, dtype=np.float64)
    return np.asarray(fn(*args, **kwargs), dtype=np.float64)


def compute_timeframe_ta(
    df_tf: pd.DataFrame,
    tf: str,
    *,
    fast_period: int = 16,
    slow_period: int = 48,
    rsi_period: int = 14,
) -> pd.DataFrame:
    """Compute causal TA-Lib features and gap flags for one timeframe ('15m', '4h', or '1d')."""
    if tf not in _TF_CONFIG:
        raise ValueError(f"Unsupported timeframe: {tf!r}")
    step, _ = _TF_CONFIG[tf]
    n = len(df_tf)

    if tf == "15m":
        cols = [
            f"%-rsi_{tf}",
            f"%-ema_fast_dist_{tf}",
            f"%-ema_slow_dist_{tf}",
            f"%-ema_spread_{tf}",
            f"%-atr_pct_{tf}",
            f"%-adx_{tf}",
            f"%-di_diff_{tf}",
            f"%-bb_pos_{tf}",
            f"%-bb_width_{tf}",
            f"%-macd_hist_pct_{tf}",
            f"%-vol_ratio_{tf}",
            f"%-ret_1_{tf}",
            f"%-ret_4_{tf}",
            f"%-body_pct_{tf}",
            f"%-range_pct_{tf}",
            f"%-upper_wick_pct_{tf}",
            f"%-lower_wick_pct_{tf}",
            f"%-gap_{tf}",
            f"%-gap_bars_{tf}",
            "_ema_fast_15m",
            "_ema_slow_15m",
            "_rsi_15m",
        ]
    elif tf == "4h":
        cols = [
            "atr_4h",
            "%-atr_pct_4h",
            "%-rsi_4h",
            "%-ema_fast_dist_4h",
            "%-ema_slow_dist_4h",
            "%-ema_spread_4h",
            "%-adx_4h",
            "%-di_diff_4h",
            "%-bb_pos_4h",
            "%-macd_hist_pct_4h",
            "%-ret_1_4h",
            "_ema_fast_4h",
            "_ema_slow_4h",
            "_gap_seq_4h",
            "_open_time_4h",
        ]
    else:
        cols = [
            "%-atr_pct_1d",
            "%-rsi_1d",
            "%-ema_fast_dist_1d",
            "%-ema_slow_dist_1d",
            "%-ema_spread_1d",
            "%-adx_1d",
            "%-ret_1_1d",
            "_ema_fast_1d",
            "_ema_slow_1d",
            "_gap_seq_1d",
            "_open_time_1d",
        ]

    if n == 0:
        out = pd.DataFrame({c: pd.Series(dtype=np.float64) for c in cols})
        if "_open_time_4h" in out:
            out["_open_time_4h"] = pd.Series(dtype="datetime64[ns, UTC]")
        if "_open_time_1d" in out:
            out["_open_time_1d"] = pd.Series(dtype="datetime64[ns, UTC]")
        return out

    dates = df_tf["date"].reset_index(drop=True)
    open_a = np.ascontiguousarray(df_tf["open"].to_numpy(dtype=np.float64))
    high_a = np.ascontiguousarray(df_tf["high"].to_numpy(dtype=np.float64))
    low_a = np.ascontiguousarray(df_tf["low"].to_numpy(dtype=np.float64))
    close_a = np.ascontiguousarray(df_tf["close"].to_numpy(dtype=np.float64))
    vol_a = np.ascontiguousarray(df_tf["volume"].to_numpy(dtype=np.float64))

    diffs = dates.diff()
    is_gap = (diffs > step).fillna(False).to_numpy(dtype=bool)
    gap_bars = np.zeros(n, dtype=np.float64)
    if is_gap.any():
        gap_bars[is_gap] = ((diffs.iloc[is_gap] // step) - 1).to_numpy(dtype=np.float64)

    close_s = pd.Series(close_a)
    ret_1 = close_s.pct_change(1).to_numpy(dtype=np.float64, copy=True)
    ret_1[is_gap] = np.nan

    if tf == "15m":
        ema_fast = _talib_or_nan(n, fast_period, talib.EMA, close_a, timeperiod=fast_period)
        ema_slow = _talib_or_nan(n, slow_period, talib.EMA, close_a, timeperiod=slow_period)
        rsi = _talib_or_nan(n, rsi_period + 1, talib.RSI, close_a, timeperiod=rsi_period)
        atr = _talib_or_nan(n, 15, talib.ATR, high_a, low_a, close_a, timeperiod=14)
        adx = _talib_or_nan(n, 28, talib.ADX, high_a, low_a, close_a, timeperiod=14)
        plus_di = _talib_or_nan(n, 15, talib.PLUS_DI, high_a, low_a, close_a, timeperiod=14)
        minus_di = _talib_or_nan(n, 15, talib.MINUS_DI, high_a, low_a, close_a, timeperiod=14)

        if n >= 20:
            upper, mid, lower = talib.BBANDS(close_a, timeperiod=20, nbdevup=2.0, nbdevdn=2.0, matype=0)
            bb_pos = _safe_div(close_a - lower, upper - lower, fill=0.5)
            bb_pos[~np.isfinite(upper) | ~np.isfinite(lower)] = np.nan
            bb_width = _safe_div(upper - lower, mid)
        else:
            bb_pos = np.full(n, np.nan, dtype=np.float64)
            bb_width = np.full(n, np.nan, dtype=np.float64)

        if n >= 34:
            _, _, macdhist = talib.MACD(close_a, fastperiod=12, slowperiod=26, signalperiod=9)
            macd_hist_pct = _safe_div(macdhist, close_a)
        else:
            macd_hist_pct = np.full(n, np.nan, dtype=np.float64)

        vol_sma = _talib_or_nan(n, 20, talib.SMA, vol_a, timeperiod=20)
        vol_ratio = _safe_div(vol_a, vol_sma, fill=1.0)
        vol_ratio[~np.isfinite(vol_sma)] = np.nan

        ret_4 = close_s.pct_change(4).to_numpy(dtype=np.float64, copy=True)
        gap_in_4 = pd.Series(is_gap.astype(np.int64)).rolling(4, min_periods=1).max().to_numpy(dtype=bool)
        ret_4[gap_in_4] = np.nan

        return pd.DataFrame(
            {
                "%-rsi_15m": rsi,
                "%-ema_fast_dist_15m": _safe_div(close_a - ema_fast, ema_fast),
                "%-ema_slow_dist_15m": _safe_div(close_a - ema_slow, ema_slow),
                "%-ema_spread_15m": _safe_div(ema_fast - ema_slow, ema_slow),
                "%-atr_pct_15m": _safe_div(atr, close_a),
                "%-adx_15m": adx,
                "%-di_diff_15m": plus_di - minus_di,
                "%-bb_pos_15m": bb_pos,
                "%-bb_width_15m": bb_width,
                "%-macd_hist_pct_15m": macd_hist_pct,
                "%-vol_ratio_15m": vol_ratio,
                "%-ret_1_15m": ret_1,
                "%-ret_4_15m": ret_4,
                "%-body_pct_15m": _safe_div(close_a - open_a, close_a),
                "%-range_pct_15m": _safe_div(high_a - low_a, close_a),
                "%-upper_wick_pct_15m": _safe_div(high_a - np.maximum(open_a, close_a), close_a),
                "%-lower_wick_pct_15m": _safe_div(np.minimum(open_a, close_a) - low_a, close_a),
                "%-gap_15m": is_gap.astype(np.float64),
                "%-gap_bars_15m": gap_bars,
                "_ema_fast_15m": ema_fast,
                "_ema_slow_15m": ema_slow,
                "_rsi_15m": rsi,
            }
        )

    if tf == "4h":
        atr_4h = _talib_or_nan(n, 15, talib.ATR, high_a, low_a, close_a, timeperiod=14)
        ema_fast = _talib_or_nan(n, 12, talib.EMA, close_a, timeperiod=12)
        ema_slow = _talib_or_nan(n, 26, talib.EMA, close_a, timeperiod=26)
        rsi = _talib_or_nan(n, 15, talib.RSI, close_a, timeperiod=14)
        adx = _talib_or_nan(n, 28, talib.ADX, high_a, low_a, close_a, timeperiod=14)
        plus_di = _talib_or_nan(n, 15, talib.PLUS_DI, high_a, low_a, close_a, timeperiod=14)
        minus_di = _talib_or_nan(n, 15, talib.MINUS_DI, high_a, low_a, close_a, timeperiod=14)

        if n >= 20:
            upper, _, lower = talib.BBANDS(close_a, timeperiod=20, nbdevup=2.0, nbdevdn=2.0, matype=0)
            bb_pos = _safe_div(close_a - lower, upper - lower, fill=0.5)
            bb_pos[~np.isfinite(upper) | ~np.isfinite(lower)] = np.nan
        else:
            bb_pos = np.full(n, np.nan, dtype=np.float64)

        if n >= 34:
            _, _, macdhist = talib.MACD(close_a, fastperiod=12, slowperiod=26, signalperiod=9)
            macd_hist_pct = _safe_div(macdhist, close_a)
        else:
            macd_hist_pct = np.full(n, np.nan, dtype=np.float64)

        return pd.DataFrame(
            {
                "atr_4h": atr_4h,
                "%-atr_pct_4h": _safe_div(atr_4h, close_a),
                "%-rsi_4h": rsi,
                "%-ema_fast_dist_4h": _safe_div(close_a - ema_fast, ema_fast),
                "%-ema_slow_dist_4h": _safe_div(close_a - ema_slow, ema_slow),
                "%-ema_spread_4h": _safe_div(ema_fast - ema_slow, ema_slow),
                "%-adx_4h": adx,
                "%-di_diff_4h": plus_di - minus_di,
                "%-bb_pos_4h": bb_pos,
                "%-macd_hist_pct_4h": macd_hist_pct,
                "%-ret_1_4h": ret_1,
                "_ema_fast_4h": ema_fast,
                "_ema_slow_4h": ema_slow,
                "_gap_seq_4h": is_gap.astype(np.float64),
                "_open_time_4h": dates,
            }
        )

    # tf == "1d"
    atr_1d = _talib_or_nan(n, 15, talib.ATR, high_a, low_a, close_a, timeperiod=14)
    ema_fast = _talib_or_nan(n, 10, talib.EMA, close_a, timeperiod=10)
    ema_slow = _talib_or_nan(n, 20, talib.EMA, close_a, timeperiod=20)
    rsi = _talib_or_nan(n, 15, talib.RSI, close_a, timeperiod=14)
    adx = _talib_or_nan(n, 28, talib.ADX, high_a, low_a, close_a, timeperiod=14)

    return pd.DataFrame(
        {
            "%-atr_pct_1d": _safe_div(atr_1d, close_a),
            "%-rsi_1d": rsi,
            "%-ema_fast_dist_1d": _safe_div(close_a - ema_fast, ema_fast),
            "%-ema_slow_dist_1d": _safe_div(close_a - ema_slow, ema_slow),
            "%-ema_spread_1d": _safe_div(ema_fast - ema_slow, ema_slow),
            "%-adx_1d": adx,
            "%-ret_1_1d": ret_1,
            "_ema_fast_1d": ema_fast,
            "_ema_slow_1d": ema_slow,
            "_gap_seq_1d": is_gap.astype(np.float64),
            "_open_time_1d": dates,
        }
    )


def _czsc_column_names(tf: str) -> list[str]:
    names = [
        f"%-czsc_{tf}_has_fx",
        f"%-czsc_{tf}_fx_mark",
        f"%-czsc_{tf}_bars_since_fx",
        f"%-czsc_{tf}_top_fx_age",
        f"%-czsc_{tf}_bot_fx_age",
        f"%-czsc_{tf}_top_fx_dist",
        f"%-czsc_{tf}_bot_fx_dist",
        f"%-czsc_{tf}_has_bi",
        f"%-czsc_{tf}_bi_dir",
        f"%-czsc_{tf}_bi_amp",
        f"%-czsc_{tf}_bi_signed_amp",
        f"%-czsc_{tf}_bi_extend",
        f"%-czsc_{tf}_has_zs",
        f"%-czsc_{tf}_zs_pos",
        f"%-czsc_{tf}_zs_zg_dist",
        f"%-czsc_{tf}_zs_zd_dist",
        f"%-czsc_{tf}_zs_width",
    ]
    if tf in ("4h", "1d"):
        names.extend([f"_czsc_{tf}_zs_zg", f"_czsc_{tf}_zs_zd"])
    return names


# Reuse already observed structures between Optuna trials and between closes.
# Pop while working so no two threads can mutate the same CZSC analyzer.
_snapshots = OrderedDict()
_snapshot_lock = Lock()


def compute_czsc_timeframe_features(
    df_tf: pd.DataFrame,
    symbol: str,
    tf: str,
    *,
    max_bi_num: int = 50,
    min_bi_len: int = 6,
) -> pd.DataFrame:
    """Incrementally compute causal CZSC fractal, finished-stroke, and zone features in O(N)."""
    if tf not in _TF_CONFIG:
        raise ValueError(f"Unsupported timeframe: {tf!r}")
    _, freq = _TF_CONFIG[tf]
    cols = _czsc_column_names(tf)
    n = len(df_tf)
    if n == 0:
        return pd.DataFrame({c: pd.Series(dtype=np.float64) for c in cols})

    snap_key = (symbol, tf, max_bi_num, min_bi_len)
    source = df_tf[list(REQUIRED_OHLCV_COLUMNS)].reset_index(drop=True)
    with _snapshot_lock:
        saved = _snapshots.pop(snap_key, None)
    offset = 0
    if saved is not None:
        old, previous, analyzer, fx_confirm_idx, last_bi_sig, cached_zs = saved
        if len(old) <= n and source.iloc[: len(old)].equals(old):
            offset = len(old)
            if offset == n:
                with _snapshot_lock:
                    _snapshots[snap_key] = saved
                return previous.copy(deep=False)
    df_tf = source.iloc[offset:].reset_index(drop=True)
    n = len(df_tf)
    dts_naive = pd.to_datetime(df_tf["date"], utc=True).dt.tz_localize(None).dt.to_pydatetime()
    opens = df_tf["open"].to_numpy(dtype=np.float64)
    highs = df_tf["high"].to_numpy(dtype=np.float64)
    lows = df_tf["low"].to_numpy(dtype=np.float64)
    closes = df_tf["close"].to_numpy(dtype=np.float64)
    vols = df_tf["volume"].to_numpy(dtype=np.float64)

    sym = str(symbol)
    bars: list[RawBar] = [
        RawBar(
            symbol=sym,
            id=i + offset,
            freq=freq,
            dt=dts_naive[i],
            open=float(opens[i]),
            close=float(closes[i]),
            high=float(highs[i]),
            low=float(lows[i]),
            vol=float(vols[i]),
            amount=float(closes[i] * vols[i]),
        )
        for i in range(n)
    ]

    has_fx = np.zeros(n, dtype=np.float64)
    fx_mark = np.zeros(n, dtype=np.float64)
    bars_since_fx = np.full(n, -1.0, dtype=np.float64)
    top_fx_age = np.full(n, -1.0, dtype=np.float64)
    bot_fx_age = np.full(n, -1.0, dtype=np.float64)
    top_fx_dist = np.zeros(n, dtype=np.float64)
    bot_fx_dist = np.zeros(n, dtype=np.float64)

    has_bi = np.zeros(n, dtype=np.float64)
    bi_dir = np.zeros(n, dtype=np.float64)
    bi_amp = np.zeros(n, dtype=np.float64)
    bi_signed_amp = np.zeros(n, dtype=np.float64)
    bi_extend = np.zeros(n, dtype=np.float64)

    has_zs = np.zeros(n, dtype=np.float64)
    zs_pos = np.zeros(n, dtype=np.float64)
    zs_zg_dist = np.zeros(n, dtype=np.float64)
    zs_zd_dist = np.zeros(n, dtype=np.float64)
    zs_width = np.zeros(n, dtype=np.float64)
    zs_zg_arr = np.full(n, np.nan, dtype=np.float64)
    zs_zd_arr = np.full(n, np.nan, dtype=np.float64)

    if not offset:
        analyzer = CZSC(bars[:1], max_bi_num=max_bi_num, min_bi_len=min_bi_len)
        fx_confirm_idx: dict[tuple[str, Any], int] = {}
        last_bi_sig: tuple[Any, ...] | None = None
        cached_zs: tuple[float, float] | None = None

    for i in range(n):
        if i + offset > 0:
            analyzer.update(bars[i])

        close_i = float(closes[i])
        fxs = analyzer.fx_list
        if fxs:
            active_keys: set[tuple[str, Any]] = set()
            last_top = None
            last_bot = None
            for fx in fxs:
                fx_key = (fx.mark.name, fx.dt)
                active_keys.add(fx_key)
                if fx_key not in fx_confirm_idx:
                    fx_confirm_idx[fx_key] = i + offset
                if fx.mark == Mark.G:
                    last_top = fx
                elif fx.mark == Mark.D:
                    last_bot = fx

            if len(fx_confirm_idx) > len(active_keys):
                for stale_key in list(fx_confirm_idx):
                    if stale_key not in active_keys:
                        del fx_confirm_idx[stale_key]

            last_fx = fxs[-1]
            last_key = (last_fx.mark.name, last_fx.dt)
            has_fx[i] = 1.0
            fx_mark[i] = 1.0 if last_fx.mark == Mark.G else -1.0
            bars_since_fx[i] = float(i + offset - fx_confirm_idx[last_key])

            if last_top is not None:
                top_key = (last_top.mark.name, last_top.dt)
                top_fx_age[i] = float(i + offset - fx_confirm_idx[top_key])
                if close_i != 0.0:
                    top_fx_dist[i] = (close_i - float(last_top.fx)) / close_i

            if last_bot is not None:
                bot_key = (last_bot.mark.name, last_bot.dt)
                bot_fx_age[i] = float(i + offset - fx_confirm_idx[bot_key])
                if close_i != 0.0:
                    bot_fx_dist[i] = (close_i - float(last_bot.fx)) / close_i
        else:
            fx_confirm_idx.clear()

        bis = analyzer.bi_list
        if bis:
            last_bi = bis[-1]
            dir_sign = 1.0 if last_bi.direction == Direction.Up else -1.0
            bi_lo = float(last_bi.low)
            bi_hi = float(last_bi.high)
            amp = (bi_hi - bi_lo) / bi_lo if bi_lo > 0.0 else 0.0
            has_bi[i] = 1.0
            bi_dir[i] = dir_sign
            bi_amp[i] = amp
            bi_signed_amp[i] = dir_sign * amp
            bi_extend[i] = 1.0 if analyzer.last_bi_extend else 0.0

            bi_sig = (
                len(bis),
                bis[0].sdt,
                last_bi.sdt,
                last_bi.edt,
                bi_hi,
                bi_lo,
                last_bi.direction.name,
            )
            if bi_sig != last_bi_sig:
                last_bi_sig = bi_sig
                valid_zss = [zs for zs in analyzer.zs_list if zs.is_valid()]
                if valid_zss:
                    latest_zs = valid_zss[-1]
                    cached_zs = (float(latest_zs.zg), float(latest_zs.zd))
                else:
                    cached_zs = None

            if cached_zs is not None:
                zg, zd = cached_zs
                width = zg - zd
                mid = 0.5 * (zg + zd)
                has_zs[i] = 1.0
                zs_zg_arr[i] = zg
                zs_zd_arr[i] = zd
                zs_pos[i] = (close_i - zd) / width if width > 0.0 else 0.5
                if close_i != 0.0:
                    zs_zg_dist[i] = (close_i - zg) / close_i
                    zs_zd_dist[i] = (close_i - zd) / close_i
                zs_width[i] = width / mid if mid > 0.0 else 0.0
        else:
            last_bi_sig = None
            cached_zs = None

    data: dict[str, np.ndarray] = {
        f"%-czsc_{tf}_has_fx": has_fx,
        f"%-czsc_{tf}_fx_mark": fx_mark,
        f"%-czsc_{tf}_bars_since_fx": bars_since_fx,
        f"%-czsc_{tf}_top_fx_age": top_fx_age,
        f"%-czsc_{tf}_bot_fx_age": bot_fx_age,
        f"%-czsc_{tf}_top_fx_dist": top_fx_dist,
        f"%-czsc_{tf}_bot_fx_dist": bot_fx_dist,
        f"%-czsc_{tf}_has_bi": has_bi,
        f"%-czsc_{tf}_bi_dir": bi_dir,
        f"%-czsc_{tf}_bi_amp": bi_amp,
        f"%-czsc_{tf}_bi_signed_amp": bi_signed_amp,
        f"%-czsc_{tf}_bi_extend": bi_extend,
        f"%-czsc_{tf}_has_zs": has_zs,
        f"%-czsc_{tf}_zs_pos": zs_pos,
        f"%-czsc_{tf}_zs_zg_dist": zs_zg_dist,
        f"%-czsc_{tf}_zs_zd_dist": zs_zd_dist,
        f"%-czsc_{tf}_zs_width": zs_width,
    }
    if tf in ("4h", "1d"):
        data[f"_czsc_{tf}_zs_zg"] = zs_zg_arr
        data[f"_czsc_{tf}_zs_zd"] = zs_zd_arr

    result = pd.DataFrame(data)
    if offset:
        result = pd.concat([previous, result], ignore_index=True)
    with _snapshot_lock:
        _snapshots[snap_key] = (source, result, analyzer, fx_confirm_idx, last_bi_sig, cached_zs)
        while len(_snapshots) > 36:
            _snapshots.popitem(last=False)
    return result.copy(deep=False)


def _merge_htf_by_available_time(
    base_decision_times: pd.Series,
    htf_features: pd.DataFrame,
    htf_open_dates: pd.Series,
    period_delta: pd.Timedelta,
) -> pd.DataFrame:
    """Causally align higher-timeframe features onto 15m decision times without lookahead or bfill."""
    n_base = len(base_decision_times)
    if htf_features.empty:
        empty_cols: dict[str, pd.Series] = {}
        for col in htf_features.columns:
            empty_cols[col] = pd.Series(
                pd.NaT if pd.api.types.is_datetime64_any_dtype(htf_features[col]) else np.nan,
                index=range(n_base),
                dtype=htf_features[col].dtype,
            )
        return pd.DataFrame(empty_cols)

    left = pd.DataFrame({"_decision_time": base_decision_times.dt.as_unit("ns").reset_index(drop=True)})
    right = htf_features.reset_index(drop=True).copy()
    right["_avail_time"] = (
        pd.to_datetime(htf_open_dates, utc=True).dt.as_unit("ns").reset_index(drop=True) + period_delta
    )
    merged = pd.merge_asof(
        left,
        right,
        left_on="_decision_time",
        right_on="_avail_time",
        direction="backward",
        allow_exact_matches=True,
    )
    return merged.drop(columns=["_decision_time", "_avail_time"])


def _compute_htf_staleness(
    decision_times: pd.Series,
    first_15m_date: pd.Timestamp,
    merged_open_times: pd.Series,
    period_freq: str,
    period_delta: pd.Timedelta,
) -> np.ndarray:
    """Detect whether an expected closed HTF bar is missing at each 15m decision timestamp."""
    n = len(decision_times)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    period_freq_norm = "1D" if period_freq == "1d" else period_freq
    first_possible_open = first_15m_date.ceil(period_freq_norm)
    expected_open = decision_times.dt.floor(period_freq_norm) - period_delta
    should_exist = expected_open >= first_possible_open
    missing = merged_open_times.isna() | (merged_open_times < expected_open)
    return (should_exist & missing).to_numpy(dtype=np.float64)


def feature_column_names(*, use_czsc: bool = True) -> list[str]:
    """Return ordered list of numeric %-prefixed feature names produced by the built-in pipeline."""
    cols = [
        "%-rsi_15m",
        "%-ema_fast_dist_15m",
        "%-ema_slow_dist_15m",
        "%-ema_spread_15m",
        "%-atr_pct_15m",
        "%-adx_15m",
        "%-di_diff_15m",
        "%-bb_pos_15m",
        "%-bb_width_15m",
        "%-macd_hist_pct_15m",
        "%-vol_ratio_15m",
        "%-ret_1_15m",
        "%-ret_4_15m",
        "%-body_pct_15m",
        "%-range_pct_15m",
        "%-upper_wick_pct_15m",
        "%-lower_wick_pct_15m",
        "%-gap_15m",
        "%-gap_bars_15m",
        "%-atr_pct_4h",
        "%-rsi_4h",
        "%-ema_fast_dist_4h",
        "%-ema_slow_dist_4h",
        "%-ema_spread_4h",
        "%-adx_4h",
        "%-di_diff_4h",
        "%-bb_pos_4h",
        "%-macd_hist_pct_4h",
        "%-ret_1_4h",
        "%-close_vs_4h_ema_fast",
        "%-stale_4h",
        "%-gap_4h",
        "%-atr_pct_1d",
        "%-rsi_1d",
        "%-ema_fast_dist_1d",
        "%-ema_slow_dist_1d",
        "%-ema_spread_1d",
        "%-adx_1d",
        "%-ret_1_1d",
        "%-close_vs_1d_ema_fast",
        "%-stale_1d",
        "%-gap_1d",
    ]
    if use_czsc:
        for tf in CZSC_TIMEFRAMES:
            cols.extend(c for c in _czsc_column_names(tf) if c.startswith("%"))
            if tf in ("4h", "1d"):
                cols.append(f"%-czsc_{tf}_close15_zs_pos")
    return cols


def build_multi_timeframe_features(
    frame: pd.DataFrame,
    symbol: str,
    *,
    use_czsc: bool = True,
    fast_period: int = 16,
    slow_period: int = 48,
    rsi_period: int = 14,
) -> pd.DataFrame:
    """Build causally aligned 15m/4h/1d TA-Lib + optional CZSC features for validated OHLCV input."""
    work = validate_ohlcv_frame(frame)
    if work.empty:
        cols: dict[str, pd.Series] = {"atr_4h": pd.Series(dtype=np.float64)}
        for col in feature_column_names(use_czsc=use_czsc):
            cols[col] = pd.Series(dtype=np.float64)
        for col in ("_ema_fast_15m", "_ema_slow_15m", "_rsi_15m", "_ema_fast_4h", "_ema_slow_4h"):
            cols[col] = pd.Series(dtype=np.float64)
        return pd.DataFrame(cols)

    df_4h = aggregate(work, "4h")
    df_1d = aggregate(work, "1d")

    ta_15m = compute_timeframe_ta(
        work,
        "15m",
        fast_period=fast_period,
        slow_period=slow_period,
        rsi_period=rsi_period,
    )
    ta_4h = compute_timeframe_ta(df_4h, "4h")
    ta_1d = compute_timeframe_ta(df_1d, "1d")

    if use_czsc:
        czsc_15m = compute_czsc_timeframe_features(work, symbol, "15m")
        czsc_4h = compute_czsc_timeframe_features(df_4h, symbol, "4h")
        czsc_1d = compute_czsc_timeframe_features(df_1d, symbol, "1d")
        htf_4h_all = pd.concat([ta_4h, czsc_4h], axis=1)
        htf_1d_all = pd.concat([ta_1d, czsc_1d], axis=1)
    else:
        czsc_15m = pd.DataFrame(index=work.index)
        htf_4h_all = ta_4h
        htf_1d_all = ta_1d

    decision_times = work["date"] + STEP_15M
    merged_4h = _merge_htf_by_available_time(
        decision_times,
        htf_4h_all,
        df_4h["date"] if not df_4h.empty else pd.Series(dtype="datetime64[ns, UTC]"),
        STEP_4H,
    )
    merged_1d = _merge_htf_by_available_time(
        decision_times,
        htf_1d_all,
        df_1d["date"] if not df_1d.empty else pd.Series(dtype="datetime64[ns, UTC]"),
        STEP_1D,
    )

    close_15m = work["close"].to_numpy(dtype=np.float64)
    first_15m_date = work["date"].iloc[0]

    stale_4h = _compute_htf_staleness(
        decision_times, first_15m_date, merged_4h["_open_time_4h"], "4h", STEP_4H
    )
    seq_gap_4h = merged_4h["_gap_seq_4h"].fillna(0.0).to_numpy(dtype=np.float64)
    gap_4h = np.where((stale_4h > 0.0) | (seq_gap_4h > 0.0), 1.0, 0.0)

    stale_1d = _compute_htf_staleness(
        decision_times, first_15m_date, merged_1d["_open_time_1d"], "1d", STEP_1D
    )
    seq_gap_1d = merged_1d["_gap_seq_1d"].fillna(0.0).to_numpy(dtype=np.float64)
    gap_1d = np.where((stale_1d > 0.0) | (seq_gap_1d > 0.0), 1.0, 0.0)

    ema_fast_4h = merged_4h["_ema_fast_4h"].to_numpy(dtype=np.float64)
    ema_fast_1d = merged_1d["_ema_fast_1d"].to_numpy(dtype=np.float64)

    extra = pd.DataFrame(
        {
            "%-close_vs_4h_ema_fast": _safe_div(close_15m - ema_fast_4h, ema_fast_4h),
            "%-stale_4h": stale_4h,
            "%-gap_4h": gap_4h,
            "%-close_vs_1d_ema_fast": _safe_div(close_15m - ema_fast_1d, ema_fast_1d),
            "%-stale_1d": stale_1d,
            "%-gap_1d": gap_1d,
        }
    )

    if use_czsc:
        for tf, merged_htf in (("4h", merged_4h), ("1d", merged_1d)):
            zg = merged_htf[f"_czsc_{tf}_zs_zg"].to_numpy(dtype=np.float64)
            zd = merged_htf[f"_czsc_{tf}_zs_zd"].to_numpy(dtype=np.float64)
            has_zs_col = merged_htf[f"%-czsc_{tf}_has_zs"].to_numpy(dtype=np.float64)
            pos = np.full(len(work), np.nan, dtype=np.float64)
            has_htf = np.isfinite(has_zs_col)
            pos[has_htf] = 0.0
            formed = has_htf & (has_zs_col > 0.5) & np.isfinite(zg) & np.isfinite(zd)
            width = zg - zd
            wide = formed & (width > 0.0)
            flat_zone = formed & (width <= 0.0)
            pos[wide] = (close_15m[wide] - zd[wide]) / width[wide]
            pos[flat_zone] = 0.5
            extra[f"%-czsc_{tf}_close15_zs_pos"] = pos

    parts = [ta_15m, merged_4h, merged_1d, extra]
    if use_czsc:
        parts.append(czsc_15m)
    combined = pd.concat(parts, axis=1)

    keep_internal = {"_ema_fast_15m", "_ema_slow_15m", "_rsi_15m", "_ema_fast_4h", "_ema_slow_4h"}
    drop_cols = [c for c in combined.columns if c.startswith("_") and c not in keep_internal]
    if drop_cols:
        combined = combined.drop(columns=drop_cols)

    return combined
