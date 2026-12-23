"""Closed-4h swing retests and volatility expansion with causal feature snapshots."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import talib
from freqtrade.strategy import IStrategy, IntParameter
from pandas import DataFrame

from ..runtime.candles import STEP, aggregate

FOUR_HOURS = pd.Timedelta(hours=4)


def _four_hour(frame: DataFrame) -> DataFrame:
    bars = aggregate(frame, "4h")
    bars["available"] = bars["date"] + FOUR_HOURS
    bars["segment"] = bars["date"].diff().ne(FOUR_HOURS).cumsum()
    return bars


def _map_completed_bars(frame: DataFrame, bars: DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Do not carry a stale 4h snapshot across a missing 15m or 4h candle."""
    dates = pd.to_datetime(frame["date"], utc=True)
    decision = pd.DatetimeIndex(dates + STEP)
    available = pd.DatetimeIndex(bars["available"])
    loc = available.searchsorted(decision, side="right") - 1
    valid = loc >= 0
    exact = np.zeros(len(frame), dtype=bool)
    if valid.any():
        positions = np.flatnonzero(valid)
        mapped = available.take(loc[valid])
        segment_start = dates.where(dates.diff().ne(STEP)).ffill() + STEP
        fresh = (decision[valid] - mapped < FOUR_HOURS) & (
            mapped.asi8 >= pd.DatetimeIndex(segment_start.iloc[positions]).asi8
        )
        valid[positions] = fresh
        exact[positions] = fresh & (mapped.asi8 == decision.asi8[positions])
    return loc, valid, exact


def _context(bars: DataFrame, fast_n: int, slow_n: int) -> DataFrame:
    out = bars.copy()
    close = bars["close"].to_numpy(dtype=float)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    out["ema_fast"] = talib.EMA(close, timeperiod=fast_n)
    out["ema_slow"] = talib.EMA(close, timeperiod=slow_n)
    out["atr"] = talib.ATR(high, low, close, timeperiod=14)
    out["%-context_ema_spread_4h"] = (out["ema_fast"] - out["ema_slow"]) / out["close"]
    out["%-context_slow_distance_4h"] = out["close"] / out["ema_slow"] - 1.0
    out["%-context_atr_pct_4h"] = out["atr"] / out["close"]
    out["%-context_rsi_4h"] = talib.RSI(close, timeperiod=14) / 100.0
    out["%-context_return_24h"] = out["close"].pct_change(6)
    out["%-context_body_atr_4h"] = (out["close"] - out["open"]) / out["atr"]
    out["%-context_close_position_4h"] = (out["close"] - out["low"]) / (out["high"] - out["low"]).replace(0.0, np.nan)
    prior_volume = out["volume"].shift(1).rolling(20, min_periods=20).mean()
    out["%-context_volume_ratio_4h"] = out["volume"] / prior_volume.replace(0.0, np.nan)
    return out


def _confirmed_swings(
    high: np.ndarray, low: np.ndarray, left: int, right: int, max_age: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Expose a local extreme only after all right-hand confirmation bars close."""
    upper = np.full(len(high), np.nan)
    lower = np.full(len(low), np.nan)
    high_i = low_i = -1
    for i in range(left + right, len(high)):
        center = i - right
        if high[center] > high[center - left:center].max() and high[center] >= high[center + 1:i + 1].max():
            high_i = center
        if low[center] < low[center - left:center].min() and low[center] <= low[center + 1:i + 1].min():
            low_i = center
        if high_i >= 0 and i - high_i <= max_age:
            upper[i] = high[high_i]
        if low_i >= 0 and i - low_i <= max_age:
            lower[i] = low[low_i]
    return upper, lower


def _retest_signals(
    close: np.ndarray, high: np.ndarray, low: np.ndarray,
    break_b: np.ndarray, break_s: np.ndarray,
    upper: np.ndarray, lower: np.ndarray, *, tolerance: float, ttl: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Wait at least one 4h candle, cancel failed/expired setups, emit once."""
    n = len(close)
    b, s = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    age, distance = np.full(n, np.nan), np.full(n, np.nan)
    pending_side, pending_level, pending_at = 0, np.nan, -1
    for i in range(n):
        if pending_side:
            elapsed = i - pending_at
            failed = (close[i] / pending_level - 1.0) * pending_side < -tolerance
            if elapsed > ttl or failed:
                pending_side = 0
            else:
                age[i] = elapsed
                distance[i] = (close[i] / pending_level - 1.0) * pending_side
                reclaimed = close[i] > pending_level if pending_side == 1 else close[i] < pending_level
                touched = low[i] <= pending_level * (1.0 + tolerance) if pending_side == 1 else high[i] >= pending_level * (1.0 - tolerance)
                if touched and reclaimed:
                    (b if pending_side == 1 else s)[i] = 1
                    pending_side = 0
        if not (b[i] or s[i]):
            if break_b[i]:
                pending_side, pending_level, pending_at = 1, upper[i], i
            elif break_s[i]:
                pending_side, pending_level, pending_at = -1, lower[i], i
    return b, s, age, distance


class _PriceActionBase(IStrategy):
    INTERFACE_VERSION: int = 3
    timeframe: str = "15m"
    can_short: bool = True
    minimal_roi: ClassVar[dict[str, float]] = {"0": 0.10}
    stoploss: float = -0.10
    use_exit_signal: bool = False
    startup_candle_count: int = 5000
    btc_select_label_mode: str = "six-4h-from-signal-v1"
    btc_select_alert_trends: ClassVar[dict[str, str]] = {"B": "up", "S": "down"}

    trend_ema_fast = IntParameter(8, 32, default=16, space="buy", optimize=True)
    trend_ema_slow = IntParameter(32, 120, default=64, space="sell", optimize=True)
    retest_bps = IntParameter(10, 100, default=40, space="buy", optimize=True)
    retest_bars = IntParameter(1, 12, default=6, space="buy", optimize=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        out = dataframe.copy()
        out["enter_long"], out["enter_short"], out["trend"] = 0, 0, "flat"
        bars = _four_hour(out)
        if bars.empty:
            return out
        pieces = []
        for _, segment in bars.groupby("segment", sort=False):
            part = _context(segment.reset_index(drop=True), int(self.trend_ema_fast.value), int(self.trend_ema_slow.value))
            pieces.append(self._signals(part))
        bars = pd.concat(pieces, ignore_index=True)
        loc, valid, exact = _map_completed_bars(out, bars)
        ema_valid = bars["ema_fast"].notna() & bars["ema_slow"].notna()
        trends = np.where(ema_valid, np.where(bars["ema_fast"] > bars["ema_slow"], "up", "down"), "flat")
        out.iloc[np.flatnonzero(valid), out.columns.get_loc("trend")] = trends[loc[valid]]
        for side, column in (("B", "enter_long"), ("S", "enter_short")):
            out.iloc[np.flatnonzero(exact), out.columns.get_loc(column)] = bars[f"sig_{side}"].to_numpy()[loc[exact]]
            expected = self.btc_select_alert_trends[side]
            out[column] = (out[column].eq(1) & out["trend"].eq(expected)).astype(np.int64)
        features = {}
        for column in bars.columns:
            if column.startswith("%-"):
                values = np.full(len(out), np.nan)
                values[valid] = bars[column].to_numpy(dtype=float)[loc[valid]]
                features[column] = values
        return pd.concat([out, pd.DataFrame(features, index=out.index)], axis=1)

    def _signals(self, bars: DataFrame) -> DataFrame:
        raise NotImplementedError

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe


class SwingBreakoutRetest(_PriceActionBase):
    """Delayed-confirmed swing high/low break followed by a successful retest."""

    swing_lookback = IntParameter(3, 24, default=6, space="buy", optimize=True)
    swing_confirm = IntParameter(1, 4, default=2, space="buy", optimize=True)
    swing_max_age = IntParameter(24, 120, default=72, space="buy", optimize=True)
    breakout_bps = IntParameter(5, 60, default=20, space="buy", optimize=True)

    def _signals(self, bars: DataFrame) -> DataFrame:
        close, high, low = (bars[c].to_numpy(dtype=float) for c in ("close", "high", "low"))
        upper, lower = _confirmed_swings(high, low, int(self.swing_lookback.value), int(self.swing_confirm.value), int(self.swing_max_age.value))
        previous_close = np.r_[np.nan, close[:-1]]
        pad = int(self.breakout_bps.value) / 10_000.0
        break_b = (close > upper * (1.0 + pad)) & (previous_close <= upper * (1.0 + pad))
        break_s = (close < lower * (1.0 - pad)) & (previous_close >= lower * (1.0 - pad))
        b, s, age, distance = _retest_signals(close, high, low, break_b, break_s, upper, lower, tolerance=int(self.retest_bps.value) / 10_000.0, ttl=int(self.retest_bars.value))
        bars["sig_B"], bars["sig_S"] = b, s
        bars["%-swing_retest_age_4h"] = age
        bars["%-swing_breakout_distance_4h"] = distance
        return bars


class SqueezeExpansion(_PriceActionBase):
    """Prior ATR compression followed by a volume-supported range breakout."""

    confirm_retest: bool = False
    range_lookback = IntParameter(12, 48, default=24, space="buy", optimize=True)
    squeeze_lookback = IntParameter(24, 120, default=48, space="buy", optimize=True)
    compression_bars = IntParameter(3, 12, default=6, space="buy", optimize=True)
    squeeze_pct = IntParameter(35, 85, default=60, space="buy", optimize=True)
    expansion_x10 = IntParameter(10, 25, default=12, space="buy", optimize=True)
    volume_ratio_x10 = IntParameter(10, 30, default=15, space="buy", optimize=True)
    breakout_bps = IntParameter(0, 40, default=10, space="buy", optimize=True)

    def _signals(self, bars: DataFrame) -> DataFrame:
        close, high, low = (bars[c].to_numpy(dtype=float) for c in ("close", "high", "low"))
        vol_pct = bars["atr"] / bars["close"]
        squeeze_n = int(self.squeeze_lookback.value)
        squeeze_ref = vol_pct.shift(1).rolling(squeeze_n, min_periods=squeeze_n).quantile(int(self.squeeze_pct.value) / 100.0)
        low_vol = vol_pct.le(squeeze_ref).astype(float).where(squeeze_ref.notna())
        compression_n = int(self.compression_bars.value)
        compression_fraction = low_vol.shift(1).rolling(compression_n, min_periods=compression_n).mean()
        lookback = int(self.range_lookback.value)
        upper = bars["high"].shift(1).rolling(lookback, min_periods=lookback).max().to_numpy()
        lower = bars["low"].shift(1).rolling(lookback, min_periods=lookback).min().to_numpy()
        expansion = vol_pct / vol_pct.shift(1).replace(0.0, np.nan)
        volume_ratio = bars["%-context_volume_ratio_4h"]
        pad = int(self.breakout_bps.value) / 10_000.0
        ready = compression_fraction.ge(0.6) & expansion.ge(int(self.expansion_x10.value) / 10.0) & volume_ratio.ge(int(self.volume_ratio_x10.value) / 10.0)
        break_b = ready.to_numpy() & (close > upper * (1.0 + pad))
        break_s = ready.to_numpy() & (close < lower * (1.0 - pad))
        if self.confirm_retest:
            b, s, age, distance = _retest_signals(close, high, low, break_b, break_s, upper, lower, tolerance=int(self.retest_bps.value) / 10_000.0, ttl=int(self.retest_bars.value))
            bars["%-squeeze_retest_age_4h"] = age
            bars["%-squeeze_retest_distance_4h"] = distance
        else:
            b, s = break_b.astype(np.int64), break_s.astype(np.int64)
        bars["sig_B"], bars["sig_S"] = b, s
        bars["%-squeeze_ratio_4h"] = vol_pct / squeeze_ref.replace(0.0, np.nan)
        bars["%-compression_fraction_4h"] = compression_fraction
        bars["%-atr_expansion_ratio_4h"] = expansion
        bars["%-breakout_range_4h"] = (upper - lower) / np.maximum(close, 1e-12)
        return bars


class SqueezeExpansionRetest(SqueezeExpansion):
    """Use the same compression breakout, waiting for a later reclaim of its level."""

    confirm_retest: bool = True


class SqueezeTrend4h(SqueezeExpansion):
    """4h breakout with separate, closed hourly confirmation and daily regime features."""

    range_lookback = IntParameter(12, 48, default=12, space="buy", optimize=True)
    squeeze_lookback = IntParameter(24, 120, default=24, space="buy", optimize=True)
    compression_bars = IntParameter(3, 12, default=3, space="buy", optimize=True)
    squeeze_pct = IntParameter(35, 85, default=85, space="buy", optimize=True)
    expansion_x10 = IntParameter(10, 25, default=10, space="buy", optimize=True)
    volume_ratio_x10 = IntParameter(10, 30, default=10, space="buy", optimize=True)
    breakout_bps = IntParameter(0, 40, default=0, space="buy", optimize=True)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        out = super().populate_indicators(dataframe, metadata)
        decision = out.date + STEP
        segments = out.date.diff().ne(STEP).cumsum()
        start = out.date.groupby(segments).transform("first").dt.ceil(FOUR_HOURS)
        aligned = dataframe.loc[out.date >= start]
        for period, duration in (("1h", pd.Timedelta(hours=1)), ("1d", pd.Timedelta(days=1))):
            bars = aggregate(aligned, period)
            # Reindexing leaves an explicit gap so rolling statistics must warm up again.
            bars = bars.set_index(bars.date + duration).asfreq(duration)
            close = bars.close
            if period == "1h":
                volume = bars.volume.shift().rolling(24).mean()
                context = {
                    "%-impulse_1h": close / bars.open - 1,
                    "%-range_1h": (bars.high - bars.low) / close,
                    "%-volume_1h": bars.volume / volume.replace(0, np.nan),
                }
            else:
                average = close.rolling(60).mean()
                context = {
                    "%-distance_ma60_1d": close / average - 1,
                    "%-slope_ma60_1d": average / average.shift(10) - 1,
                    "%-volatility_1d": np.log(close).diff().rolling(20).std(),
                }
            available = decision.dt.floor(duration)
            for name, values in context.items():
                out[name] = available.map(values).where(available >= start + duration)
        return out
