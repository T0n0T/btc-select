"""Shared numerical and UTC aggregation helpers for causal strategy features."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def _safe_div(num: np.ndarray, den: np.ndarray, fill: float = np.nan) -> np.ndarray:
    """Elementwise division avoiding zero/non-finite denominator warnings."""
    out = np.full(num.shape, fill, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (den != 0.0)
    np.divide(num, den, out=out, where=valid)
    return out


def _talib_or_nan(
    length: int,
    min_bars: int,
    fn: Callable[..., Any],
    *args: np.ndarray,
    **kwargs: Any,
) -> np.ndarray:
    """Call a TA-Lib indicator safely when short inputs have fewer bars than required."""
    if length < min_bars:
        return np.full(length, np.nan, dtype=np.float64)
    return np.asarray(fn(*args, **kwargs), dtype=np.float64)


def _aggregate_complete_utc(frame: pd.DataFrame, freq: str, bars_per_bucket: int) -> pd.DataFrame:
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
