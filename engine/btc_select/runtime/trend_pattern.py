"""Causal MACD + bullish-engulfing display trend state machine for closed UTC candles."""

from collections.abc import Mapping

import numpy as np

from .candles import PERIOD_MS
from .market_direction import ClosedBars

# Fixed defaults mirrored from examples/indicators/crypto-adapted-b2-signals.json.
ATR_LENGTH = 14
VOLUME_AVG_LENGTH = 20
VOLUME_BASELINE_RATIO = 0.9
SELL_TREND_LENGTH = 21
SELL_MOMENTUM_AVG_LENGTH = 3
SELL_KDJ_LENGTH = 5
SELL_K_SMOOTH = 3
SELL_D_SMOOTH = 5
SELL_D_MIN = 65.0
SELL_MOMENTUM_ATR_MULT = 0.1
SELL_LOOKBACK = 3
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
MIN_BARS = 35


def _shift(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    if values.size > 1:
        out[1:] = values[:-1]
    return out


def _ema(values: np.ndarray, period: int) -> np.ndarray:
    """EMA seeded with the first full SMA window, matching the chart indicator runtime."""
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    if period <= 0 or values.size < period:
        return out
    finite = np.isfinite(values)
    if not finite.any():
        return out
    start = int(np.argmax(finite))
    if start + period > values.size or not np.all(finite[start : start + period]):
        return out
    out[start + period - 1] = float(values[start : start + period].mean())
    alpha = 2.0 / (period + 1.0)
    for i in range(start + period, values.size):
        out[i] = values[i] * alpha + out[i - 1] * (1.0 - alpha)
    return out


def _sma(values: np.ndarray, period: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    if period <= 0 or values.size < period:
        return out
    for i in range(period - 1, values.size):
        window = values[i - period + 1 : i + 1]
        if np.all(np.isfinite(window)):
            out[i] = float(window.mean())
    return out


def _rolling_extreme(values: np.ndarray, period: int, *, maximum: bool) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    if period <= 0 or values.size < period:
        return out
    for i in range(period - 1, values.size):
        window = values[i - period + 1 : i + 1]
        if np.all(np.isfinite(window)):
            out[i] = float(window.max() if maximum else window.min())
    return out


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    n = close.size
    out = np.full(n, np.nan, dtype=float)
    if period <= 0 or n < period:
        return out
    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )
    if not np.all(np.isfinite(tr[:period])):
        return out
    out[period - 1] = float(tr[:period].mean())
    for i in range(period, n):
        out[i] = (tr[i] + (period - 1) * out[i - 1]) / period
    return out


def _macd_hist(close: np.ndarray) -> np.ndarray:
    dif = _ema(close, MACD_FAST) - _ema(close, MACD_SLOW)
    return dif - _ema(dif, MACD_SIGNAL)


def yang_engulf_flags(bars: ClosedBars) -> np.ndarray:
    """Chart indicator 阳包阴: prior bearish, close above prior open, expanded volume."""
    open_ = np.asarray(bars.open, dtype=float)
    close = np.asarray(bars.close, dtype=float)
    volume = np.asarray(bars.volume, dtype=float)
    vol_avg = _sma(volume, VOLUME_AVG_LENGTH)
    prev_open = _shift(open_)
    prev_close = _shift(close)
    prev_volume = _shift(volume)
    with np.errstate(invalid="ignore"):
        return (
            np.isfinite(vol_avg)
            & np.isfinite(open_)
            & np.isfinite(close)
            & np.isfinite(volume)
            & np.isfinite(prev_open)
            & np.isfinite(prev_close)
            & np.isfinite(prev_volume)
            & (close > prev_open)
            & (prev_close < prev_open)
            & (volume > vol_avg * VOLUME_BASELINE_RATIO)
            & (volume > prev_volume)
        )


def macd_expanding_flags(bars: ClosedBars) -> np.ndarray:
    """MACD red histogram is positive and larger than the previous bar."""
    close = np.asarray(bars.close, dtype=float)
    hist = _macd_hist(close)
    prev = _shift(hist)
    with np.errstate(invalid="ignore"):
        return np.isfinite(hist) & np.isfinite(prev) & (hist > 0.0) & (hist > prev)


def sell_flags(bars: ClosedBars) -> np.ndarray:
    """Chart indicator 卖出: KDJ(5,2,3)-style D/K cross, high D, softening, recent momentum."""
    high = np.asarray(bars.high, dtype=float)
    low = np.asarray(bars.low, dtype=float)
    close = np.asarray(bars.close, dtype=float)
    n = close.size
    atr = _atr(high, low, close, ATR_LENGTH)
    sell_trend = _ema(close, SELL_TREND_LENGTH)
    prev_trend = _shift(sell_trend)
    with np.errstate(invalid="ignore", divide="ignore"):
        atr_pct = atr / _shift(close) * 100.0
        momentum = (sell_trend - prev_trend) / prev_trend * 100.0
        momentum_avg = _sma(momentum, SELL_MOMENTUM_AVG_LENGTH)
        low_kdj = _rolling_extreme(low, SELL_KDJ_LENGTH, maximum=False)
        high_kdj = _rolling_extreme(high, SELL_KDJ_LENGTH, maximum=True)
        kdj_range = np.maximum(high_kdj - low_kdj, 1e-12)
        rsv = (close - low_kdj) / kdj_range * 100.0
        k_value = _ema(rsv, SELL_K_SMOOTH)
        d_value = _ema(k_value, SELL_D_SMOOTH)
        prev_d = _shift(d_value)
        prev_k = _shift(k_value)
        hot_condition = (
            np.isfinite(momentum)
            & np.isfinite(atr_pct)
            & (momentum > atr_pct * SELL_MOMENTUM_ATR_MULT)
        )
        hot = np.zeros(n, dtype=bool)
        for i in range(SELL_LOOKBACK - 1, n):
            hot[i] = bool(hot_condition[i - SELL_LOOKBACK + 1 : i + 1].any())
        crossover = (
            np.isfinite(d_value)
            & np.isfinite(k_value)
            & np.isfinite(prev_d)
            & np.isfinite(prev_k)
            & (d_value > k_value)
            & (prev_d <= prev_k)
        )
        return (
            crossover
            & np.isfinite(d_value)
            & np.isfinite(momentum)
            & np.isfinite(momentum_avg)
            & (d_value > SELL_D_MIN)
            & (momentum < momentum_avg)
            & hot
        )


def _engulfs_bearish(open_: float, close: float, body: tuple[float, float]) -> bool:
    if not (np.isfinite(open_) and np.isfinite(close)) or close >= open_:
        return False
    body_low, body_high = min(body), max(body)
    return bool(open_ >= body_high and close <= body_low)


def state_series(
    open_: np.ndarray,
    close: np.ndarray,
    yang: np.ndarray,
    macd_up: np.ndarray,
    sell: np.ndarray,
) -> np.ndarray:
    """Replay the three-state display rule: +1 up, 0 flat, -1 down."""
    n = close.size
    states = np.zeros(n, dtype=np.int8)
    state = 0
    tracked: tuple[float, float] | None = None
    for i in range(n):
        if state == 1:
            if sell[i]:
                state = -1
                tracked = None
            elif tracked is not None and _engulfs_bearish(open_[i], close[i], tracked):
                state = 0
                tracked = None
            elif yang[i]:
                tracked = (float(open_[i]), float(close[i]))
        elif state == -1:
            if yang[i]:
                state = 0
                tracked = None
        elif macd_up[i] and yang[i]:
            state = 1
            tracked = (float(open_[i]), float(close[i]))
        states[i] = state
    return states


def direction_from_bars(bars: ClosedBars) -> str | None:
    arrays = (
        np.asarray(bars.open, dtype=float),
        np.asarray(bars.high, dtype=float),
        np.asarray(bars.low, dtype=float),
        np.asarray(bars.close, dtype=float),
        np.asarray(bars.volume, dtype=float),
    )
    open_, high, low, close, volume = arrays
    if close.size < MIN_BARS or any(a.size != close.size or not np.all(np.isfinite(a)) for a in arrays):
        return None
    yang = yang_engulf_flags(bars)
    macd_up = macd_expanding_flags(bars)
    sell = sell_flags(bars)
    states = state_series(open_, close, yang, macd_up, sell)
    return {-1: "down", 0: "flat", 1: "up"}[int(states[-1])]


def pattern_direction(windows: Mapping[str, ClosedBars], rule: dict, now: int) -> str | None:
    """Require the latest complete UTC period. Missing or short data has no direction."""
    period = rule["period"]
    bars = windows.get(period)
    if bars is None or bars.end != now // PERIOD_MS[period] * PERIOD_MS[period]:
        return None
    return direction_from_bars(bars)
