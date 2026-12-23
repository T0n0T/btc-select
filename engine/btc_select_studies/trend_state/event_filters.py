"""Causal event filters adapted from existing BTC Select strategies and JSON indicators.

The events are screening conditions. They do not define a new model, alter the
sealed data boundary, or turn a long-only event into a short signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib

from btc_select.ml.validation import normalize_ohlcv_frame
from btc_select.runtime.candles import aggregate
from btc_select.strategies.loader import analyze

from .data import BAR


def _segments(frame: pd.DataFrame) -> list[pd.DataFrame]:
    if frame.empty:
        return []
    work = frame.reset_index(drop=True)
    segment = work.date.diff().ne(BAR).cumsum()
    return [part.reset_index(drop=True) for _, part in work.groupby(segment, sort=False)]


def _b2_segment(bars: pd.DataFrame) -> pd.DataFrame:
    """Evaluate the JSON B2 formula on one complete, contiguous 4h segment."""
    n = len(bars)
    if not n:
        return pd.DataFrame(index=bars.index)
    o, h, low, c, v = (bars[col].to_numpy(dtype=float) for col in ("open", "high", "low", "close", "volume"))
    close = pd.Series(c)
    volume = pd.Series(v)
    atr = pd.Series(talib.ATR(h, low, c, timeperiod=14))
    atr_pct = atr / close.shift(1) * 100.0
    pct = close.pct_change() * 100.0
    volume_avg = volume.rolling(20, min_periods=20).mean()

    kdj_range = (pd.Series(h).rolling(9).max() - pd.Series(low).rolling(9).min()).clip(lower=1e-12)
    rsv = (close - pd.Series(low).rolling(9).min()) / kdj_range * 100.0
    k_value = rsv.ewm(span=5, adjust=False).mean()
    d_value = k_value.ewm(span=5, adjust=False).mean()
    j_value = 3.0 * k_value - 2.0 * d_value

    trend_fast = close.ewm(span=8, adjust=False).mean().ewm(span=8, adjust=False).mean()
    trend_slow = close.ewm(span=34, adjust=False).mean()
    trend_up = trend_fast > trend_slow
    trend_flip = trend_up.ne(trend_up.shift()).fillna(False)
    trend_stable = trend_flip.rolling(20, min_periods=20).sum().le(2)
    cross_up = trend_fast.gt(trend_slow) & trend_fast.shift().le(trend_slow.shift())
    trend_fresh = trend_up & cross_up.rolling(20, min_periods=20).sum().gt(0)
    trend_breakaway = trend_fast - trend_slow > atr * 1.0
    trend_ok = trend_fresh | trend_breakaway | (trend_up & close.gt(trend_slow) & trend_stable)

    up_shadow = pd.Series(h - np.maximum(o, c))
    body = close - pd.Series(o).combine(close.shift(), np.minimum)
    move_threshold = atr_pct * 0.6
    raw_b2 = (
        pct.ge(move_threshold)
        & volume.gt(volume.shift())
        & up_shadow.le(body)
        & close.gt(close.shift())
        & pct.shift().lt(move_threshold.shift())
        & j_value.shift().lt(39.0)
        & j_value.gt(j_value.shift())
        & trend_ok
        & close.gt(trend_slow)
    )
    b2 = raw_b2 & raw_b2.rolling(10, min_periods=1).sum().eq(1)
    yang_engulf = (
        close.gt(pd.Series(o).shift())
        & close.shift().lt(pd.Series(o).shift())
        & volume.gt(volume_avg * 0.9)
        & volume.gt(volume.shift())
    )

    sell_trend = close.ewm(span=21, adjust=False).mean()
    sell_momentum = sell_trend.pct_change() * 100.0
    sell_momentum_avg = sell_momentum.rolling(3, min_periods=3).mean()
    sell_range = (pd.Series(h).rolling(5).max() - pd.Series(low).rolling(5).min()).clip(lower=1e-12)
    sell_rsv = (close - pd.Series(low).rolling(5).min()) / sell_range * 100.0
    sell_k = sell_rsv.ewm(span=3, adjust=False).mean()
    sell_d = sell_k.ewm(span=5, adjust=False).mean()
    sell_cross = sell_d.gt(sell_k) & sell_d.shift().le(sell_k.shift())
    sell_hot = sell_momentum.gt(atr_pct * 0.1).rolling(3, min_periods=3).sum().ge(1)
    sell = sell_cross & sell_d.gt(65.0) & sell_momentum.lt(sell_momentum_avg) & sell_hot

    return pd.DataFrame(
        {
            "b2": b2.to_numpy(bool),
            "raw_b2": raw_b2.to_numpy(bool),
            "yang_engulf": yang_engulf.to_numpy(bool),
            "b2_trend_ok": trend_ok.to_numpy(bool),
            "b2_sell": sell.to_numpy(bool),
        },
        index=bars.index,
    )


def b2_events(raw: pd.DataFrame, index: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Return B2 and sell flags indexed by the 4h decision timestamp."""
    clean = normalize_ohlcv_frame(raw)
    bars = aggregate(clean, "4h")
    parts = [_b2_segment(segment) for segment in _segments(bars)]
    if parts:
        flags = pd.concat(parts, ignore_index=True)
        flags.index = pd.DatetimeIndex(bars.date + BAR)
    else:
        flags = pd.DataFrame(index=pd.DatetimeIndex([], name="decision"))
    flags.index.name = "decision"
    if index is not None:
        flags = flags.reindex(index, fill_value=False)
    return flags.fillna(False).astype(bool)


def macd_events(
    raw: pd.DataFrame,
    symbol: str,
    index: pd.DatetimeIndex | None = None,
    params: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Reuse the tested causal Macd4hDeepReversal implementation as an event source."""
    clean = normalize_ohlcv_frame(raw)
    analyzed = analyze(clean, symbol, "Macd4hDeepReversal", use_czsc=False, params=params)
    decision = pd.to_datetime(analyzed.date, utc=True) + pd.Timedelta(minutes=15)
    exact = decision.dt.floor("4h").eq(decision)
    selected = analyzed.loc[exact].copy()
    selected.index = pd.DatetimeIndex(decision.loc[exact], name="decision")
    flags = pd.DataFrame(
        {
            "macd_reversal_long": selected.enter_long.astype(bool),
            "macd_down_context": selected.alert_eligible_B.astype(bool),
            "macd_hist_down_context": selected["%-macd_hist_pct_4h"].lt(0),
        },
        index=selected.index,
    )
    if index is not None:
        flags = flags.reindex(index, fill_value=False)
    return flags.fillna(False).astype(bool)


def directional_events(
    raw: pd.DataFrame, symbol: str, index: pd.DatetimeIndex | None = None
) -> pd.DataFrame:
    """Combine causal MACD context with the JSON candle events by direction.

    The long candidate requires the MACD deep-reversal trigger and a same-bar
    bullish engulfing event. The short candidate requires a negative MACD
    histogram and the JSON sell event. Neither condition is a model prediction
    or a trading recommendation.
    """
    macd = macd_events(raw, symbol, index)
    b2 = b2_events(raw, index)
    combined = pd.DataFrame(index=macd.index.union(b2.index)).sort_index()
    combined["macd_yang_long"] = macd["macd_reversal_long"].reindex(combined.index, fill_value=False) & b2[
        "yang_engulf"
    ].reindex(combined.index, fill_value=False)
    combined["macd_sell_short"] = macd["macd_hist_down_context"].reindex(combined.index, fill_value=False) & b2[
        "b2_sell"
    ].reindex(combined.index, fill_value=False)
    if index is not None:
        combined = combined.reindex(index, fill_value=False)
    return combined.astype(bool)


def gate_long_entries(base: pd.Series, event: pd.Series) -> pd.Series:
    """Gate only transitions into UP while still closing a blocked opposing leg.

    An event is required for a new transition from FLAT or DOWN into UP. An
    existing UP leg is retained even when the event is false. If the base path
    asks to reverse from DOWN into UP without an event, the short leg is closed
    and the gated path becomes FLAT. Keeping the old DOWN state would silently
    alter the base path's exit decision and would make this filter more than an
    UP-entry gate.
    """
    if not base.index.equals(event.index) or not base.isin([-1, 0, 1]).all() or event.isna().any():
        raise ValueError("Misaligned base state or event flags")
    out = np.empty(len(base), dtype=np.int8)
    previous = 0
    for i, desired in enumerate(base.to_numpy(dtype=np.int8)):
        current = int(desired)
        if current == 1 and not bool(event.iloc[i]):
            current = previous if previous == 1 else 0
        out[i] = current
        previous = current
    return pd.Series(out, index=base.index, name=base.name)


def gate_short_entries(base: pd.Series, event: pd.Series) -> pd.Series:
    """Gate new DOWN entries while retaining existing DOWN legs."""
    if not base.index.equals(event.index) or not base.isin([-1, 0, 1]).all() or event.isna().any():
        raise ValueError("Misaligned base state or event flags")
    out = np.empty(len(base), dtype=np.int8)
    previous = 0
    for i, desired in enumerate(base.to_numpy(dtype=np.int8)):
        current = int(desired)
        if current == -1 and not bool(event.iloc[i]):
            current = previous if previous == -1 else 0
        out[i] = current
        previous = current
    return pd.Series(out, index=base.index, name=base.name)


def gate_long_exits(base: pd.Series, event: pd.Series) -> pd.Series:
    """Force an UP leg to FLAT on a causal sell event.

    This is a diagnostic for the JSON strategy's sell condition. It does not
    open a short leg or alter an existing DOWN state.
    """
    if not base.index.equals(event.index) or not base.isin([-1, 0, 1]).all() or event.isna().any():
        raise ValueError("Misaligned base state or event flags")
    out = base.astype("int8").copy()
    out.loc[out.eq(1) & event.astype(bool)] = 0
    return out
