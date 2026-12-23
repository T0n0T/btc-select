"""Causal 4h close features. Future prices and labels never enter this table."""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib

from btc_select.ml.features import compute_timeframe_ta
from btc_select.runtime.candles import aggregate

from .data import BAR, validate_history

HORIZONS = (1, 4, 24, 48)
ATR_BAND = 0.5


def features(raw: pd.DataFrame, boundary: pd.Timestamp) -> pd.DataFrame:
    # Import the existing Freqtrade strategy only when computing indicators.
    from btc_select.strategies.ma_cross import ma_context

    raw = validate_history(raw, boundary)
    four = aggregate(raw, "4h")
    if len(four) < 206:
        raise ValueError("Need 206 complete 4h candles for the MA200 slope")
    decision = pd.DatetimeIndex(four.date + BAR, name="decision")
    context = ma_context(four)
    ta = compute_timeframe_ta(four, "4h")
    close, volume, atr = four.close, four.volume, ta.atr_4h
    out = context.filter(regex=r"^%-(slope|spread_ma|return|body|volume)").copy()
    for col in ("atr_pct", "rsi", "adx", "di_diff", "macd_hist_pct", "bb_pos", "ema_spread"):
        name = f"%-{col}_4h"
        out[name] = ta[name]
    ma = {n: close.rolling(n).mean() for n in (24, 48, 96, 144, 200)}
    for n, average in ma.items():
        out[f"%-ma{n}_atr"] = (close - average) / atr
    out["%-slope_ma24_4h"] = ma[24].pct_change(6)
    out["%-ma24_96_atr"] = (ma[24] - ma[96]) / atr
    ret = close.pct_change()
    for n in (12, 48):
        high, low = four.high.rolling(n).max(), four.low.rolling(n).min()
        out[f"%-position_{n}"] = (close - low) / (high - low)
        out[f"%-break_high_{n}"] = (close - high.shift()) / atr
        out[f"%-break_low_{n}"] = (close - low.shift()) / atr
        out[f"%-efficiency_{n}"] = close.diff(n).abs() / close.diff().abs().rolling(n).sum()
        out[f"%-volatility_{n}"] = ret.rolling(n).std()
    out["%-bb_width"] = 4 * close.rolling(20).std(ddof=0) / close.rolling(20).mean()
    out["%-volume_corr"] = ret.rolling(24).corr(np.log1p(volume))
    out["%-obv_flow"] = (np.sign(ret) * volume).rolling(24).sum() / volume.rolling(24).sum()
    out["close"], out["atr"] = close, atr
    out.index = decision

    hourly = aggregate(raw, "1h")
    h = hourly.close
    one = pd.DataFrame(
        {
            "%-ret_1h": h.pct_change(),
            "%-ret_6h": h.pct_change(6),
            "%-rsi_1h": talib.RSI(h.to_numpy(float), timeperiod=14),
            "%-volatility_1h": h.pct_change().rolling(24).std(),
        }
    )
    one.index = hourly.date + pd.Timedelta(hours=1)
    daily = aggregate(raw, "1d")
    day = compute_timeframe_ta(daily, "1d").filter(regex=r"^%-")
    day.index = daily.date + pd.Timedelta(days=1)
    out = pd.concat([out, one.reindex(decision), day.reindex(decision, method="ffill")], axis=1)
    out = out.iloc[205:].copy()
    if (out.atr <= 0).any() or not np.isfinite(out.to_numpy()).all():
        raise ValueError("Undefined feature after warm-up")
    return out


def labels(raw: pd.DataFrame, x: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Strict inequalities. An unavailable target is missing, never FLAT."""
    if hours not in HORIZONS:
        raise ValueError("Unsupported forecast horizon")
    end = x.index + pd.Timedelta(hours=hours)
    closed = raw.set_index("date").close
    future = closed.reindex(end - pd.Timedelta(minutes=15)).to_numpy()
    y = (future - x.close) / x.atr
    classes = np.where(y > ATR_BAND, 2, np.where(y < -ATR_BAND, 0, 1))
    return pd.DataFrame(
        {
            "end": end,
            "y": y,
            "return": future / x.close - 1,
            "class": np.where(y.isna(), np.nan, classes),
        },
        index=x.index,
    )
