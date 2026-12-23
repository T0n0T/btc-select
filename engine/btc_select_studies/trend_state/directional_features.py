"""Causal B/S direction-event features for TrendState ablations.

The event source can run on the existing 15m archive or aggregate it to 1h/4h.
A lower-timeframe event is mapped to a 4h decision by
looking only at event closes in ``(decision - 4h, decision]``.  No event after
the decision timestamp can enter the feature row.

The 4h path backed by the normal 15m research archive reuses the already tested
``Macd4hDeepReversal`` and B2 implementations.  The 15m and 1h paths
use a small causal MACD histogram-shrink proxy because the built-in strategy is
explicitly a 4h strategy.  The proxy is kept fixed for the whole ablation and
is reported in the experiment manifest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import talib

from btc_select.ml.validation import normalize_ohlcv_frame
from btc_select.runtime.candles import aggregate

from .data import BAR
from .event_filters import _b2_segment, directional_events

TIMEFRAME_DELTAS = {
    "15m": pd.Timedelta(minutes=15),
    "1m": pd.Timedelta(minutes=1),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
}
EVENT_COLUMNS = {
    "15m": ("%-direction_event_B_15m", "%-direction_event_S_15m"),
    "1m": ("%-direction_event_B_1m", "%-direction_event_S_1m"),
    "1h": ("%-direction_event_B_1h", "%-direction_event_S_1h"),
    "4h": ("%-direction_event_B_4h", "%-direction_event_S_4h"),
}


def _infer_step(frame: pd.DataFrame) -> pd.Timedelta:
    if frame.empty or len(frame) < 2:
        raise ValueError("An event source needs at least two OHLCV rows")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["date"], utc=True)).sort_values()
    if dates.has_duplicates:
        raise ValueError("Event source contains duplicate timestamps")
    steps = dates.to_series().diff().dropna()
    if steps.empty or not steps.eq(steps.iloc[0]).all():
        raise ValueError("Event source must be a regular, gap-free interval")
    return steps.iloc[0]


def _normalize_source(frame: pd.DataFrame, expected_step: pd.Timedelta | None = None) -> pd.DataFrame:
    """Normalize an OHLCV source without silently bridging gaps."""
    if frame is None or frame.empty:
        raise ValueError("Event source is empty")
    if expected_step == pd.Timedelta(minutes=15):
        out = normalize_ohlcv_frame(frame)
    else:
        cols = ["date", "open", "high", "low", "close", "volume"]
        out = frame[cols].copy()
        out["date"] = pd.to_datetime(out["date"], utc=True).dt.as_unit("ns")
        for col in cols[1:]:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
        out = out.dropna(subset=cols).sort_values("date").reset_index(drop=True)
        out = out.drop_duplicates("date", keep=False)
    if out.empty:
        raise ValueError("Event source has no valid OHLCV rows")
    step = _infer_step(out)
    if expected_step is not None and step != expected_step:
        raise ValueError(f"Expected {expected_step}, got {step}")
    if (out["low"] <= 0).any() or (out["high"] < out[["open", "close"]].max(axis=1)).any():
        raise ValueError("Event source contains inconsistent OHLC prices")
    if (out["low"] > out[["open", "close"]].min(axis=1)).any():
        raise ValueError("Event source contains inconsistent OHLC prices")
    return out


def _aggregate_regular(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Aggregate a regular 1m/15m source to a complete UTC target bar."""
    delta = TIMEFRAME_DELTAS[target]
    source_step = _infer_step(frame)
    if target == "4h" and source_step == pd.Timedelta(minutes=15):
        return aggregate(frame, "4h")
    if target == "1h" and source_step == pd.Timedelta(minutes=15):
        return aggregate(frame, "1h")
    if source_step > delta or delta % source_step != pd.Timedelta(0):
        raise ValueError(f"Cannot aggregate {source_step} source to {target}")
    expected = int(delta / source_step)
    buckets = frame["date"].dt.floor(delta)
    grouped = frame.groupby(buckets, sort=True)
    counts = grouped.size()
    values = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    values = values.loc[counts.eq(expected)]
    values.index.name = "date"
    return values.reset_index()


def _segments_for_step(frame: pd.DataFrame, step: pd.Timedelta) -> list[pd.DataFrame]:
    if frame.empty:
        return []
    segment = frame["date"].diff().ne(step).cumsum()
    return [part.reset_index(drop=True) for _, part in frame.groupby(segment, sort=False)]


def _macd_proxy_segment(bars: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Return a causal MACD reversal context on non-4h bars."""
    close = bars["close"].to_numpy(float)
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    series = pd.Series(close)
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = 2.0 * (dif - dea)
    atr = pd.Series(talib.ATR(high, low, close, timeperiod=14))
    delta = TIMEFRAME_DELTAS[timeframe]
    rank_window = max(120, int(pd.Timedelta(days=180) / delta))
    rank_min = min(120, rank_window)
    dif_pct = dif / series
    dea_pct = dea / series
    dif_rank = dif_pct.rolling(rank_window, min_periods=rank_min).rank(pct=True)
    dea_rank = dea_pct.rolling(rank_window, min_periods=rank_min).rank(pct=True)
    underwater = dif.lt(0) & dea.lt(0) & hist.lt(0)
    shrink = hist.gt(hist.shift(1))
    local_turn = hist.shift(1).le(hist.shift(2))
    trough_ok = hist.abs().div(series).ge(30.0 / 10_000.0)
    raw_reversal = (
        underwater
        & shrink
        & local_turn
        & trough_ok
        & dif_rank.le(0.35)
        & dea_rank.le(0.35)
        & atr.gt(0)
    )
    reversal = raw_reversal & raw_reversal.rolling(10, min_periods=1).sum().eq(1)
    return pd.DataFrame(
        {
            "macd_reversal_long": reversal.to_numpy(bool),
            "macd_hist_down_context": hist.lt(0).to_numpy(bool),
        },
        index=bars.index,
    )


def _json_event_flags(bars: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    pieces = [_b2_segment(segment) for segment in _segments_for_step(bars, TIMEFRAME_DELTAS[timeframe])]
    if not pieces:
        return pd.DataFrame(index=bars.index, columns=["yang_engulf", "b2_sell"], dtype=bool)
    flags = pd.concat(pieces, ignore_index=True)
    flags.index = bars.index
    return flags[["yang_engulf", "b2_sell"]].astype(bool)


def _bars_and_flags(
    raw: pd.DataFrame, timeframe: str, symbol: str, *, exact_4h: bool
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if timeframe not in TIMEFRAME_DELTAS:
        raise ValueError(f"Unsupported event timeframe: {timeframe}")
    source_step = _infer_step(raw)
    source = _normalize_source(raw, source_step)
    bars = _aggregate_regular(source, timeframe)
    if bars.empty:
        raise ValueError(f"No complete {timeframe} bars in event source")
    if timeframe == "4h" and exact_4h and source_step == pd.Timedelta(minutes=15):
        exact = directional_events(source, symbol)
        flags = exact.rename(
            columns={"macd_yang_long": "B", "macd_sell_short": "S"}
        )[["B", "S"]]
        return bars, flags, "Macd4hDeepReversal + B2 exact 4h"
    macd_pieces = [
        _macd_proxy_segment(segment, timeframe)
        for segment in _segments_for_step(bars, TIMEFRAME_DELTAS[timeframe])
    ]
    macd = pd.concat(macd_pieces, ignore_index=True)
    macd.index = bars.index
    json_flags = _json_event_flags(bars, timeframe)
    flags = pd.DataFrame(
        {
            "B": macd["macd_reversal_long"] & json_flags["yang_engulf"],
            "S": macd["macd_hist_down_context"] & json_flags["b2_sell"],
        },
        index=bars.index,
    )
    return bars, flags, "causal MACD histogram-shrink proxy + B2 JSON"


def _map_recent_events(
    flags: pd.DataFrame, bars: pd.DataFrame, decision_index: pd.DatetimeIndex, timeframe: str
) -> pd.DataFrame:
    """Map events in the latest 4h interval to each 4h decision."""
    closes = pd.DatetimeIndex(pd.to_datetime(bars.date, utc=True) + TIMEFRAME_DELTAS[timeframe])
    flags = flags.copy()
    flags.index = closes
    flags = flags[~flags.index.duplicated(keep="last")].sort_index()
    close_ns = flags.index.asi8
    b = flags["B"].to_numpy(bool)
    s = flags["S"].to_numpy(bool)
    decisions = pd.DatetimeIndex(pd.to_datetime(decision_index, utc=True))
    out_b = np.zeros(len(decisions), dtype=np.float64)
    out_s = np.zeros(len(decisions), dtype=np.float64)
    for i, decision in enumerate(decisions):
        left = np.searchsorted(close_ns, (decision - BAR).value, side="right")
        right = np.searchsorted(close_ns, decision.value, side="right")
        if right > left:
            out_b[i] = float(b[left:right].any())
            out_s[i] = float(s[left:right].any())
    return pd.DataFrame(
        {
            EVENT_COLUMNS[timeframe][0]: out_b,
            EVENT_COLUMNS[timeframe][1]: out_s,
        },
        index=decisions,
    )


def directional_event_features(
    raw: pd.DataFrame,
    symbol: str,
    decision_index: pd.DatetimeIndex,
    timeframes: Sequence[str] = ("1h", "4h"),
    raw_by_timeframe: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Build independent B/S event columns for the requested source timeframes.

    ``raw`` is the existing 15m research archive.  A separate source can be
    supplied through ``raw_by_timeframe`` when a timeframe needs it.
    """
    requested = tuple(dict.fromkeys(timeframes))
    unknown = set(requested) - set(TIMEFRAME_DELTAS)
    if unknown:
        raise ValueError(f"Unsupported event timeframe(s): {sorted(unknown)}")
    sources = dict(raw_by_timeframe or {})
    output = pd.DataFrame(index=pd.DatetimeIndex(decision_index))
    diagnostics: dict[str, dict[str, object]] = {}
    for timeframe in requested:
        source = sources.get(timeframe, raw)
        source_step = _infer_step(source)
        if timeframe == "1m" and source_step != pd.Timedelta(minutes=1):
            raise ValueError("1m event features require a genuine 1m OHLCV source")
        bars, flags, definition = _bars_and_flags(
            source,
            timeframe,
            symbol,
            exact_4h=True,
        )
        mapped = _map_recent_events(flags, bars, output.index, timeframe)
        output = output.join(mapped, how="left")
        diagnostics[timeframe] = {
            "source_step": str(source_step),
            "bars": len(bars),
            "event_B_bars": int(flags["B"].sum()),
            "event_S_bars": int(flags["S"].sum()),
            "decision_B_rows": int(mapped.iloc[:, 0].sum()),
            "decision_S_rows": int(mapped.iloc[:, 1].sum()),
            "definition": definition,
        }
    return output.fillna(0.0), diagnostics


def append_directional_event_features(
    x: pd.DataFrame,
    raw: pd.DataFrame,
    symbol: str,
    timeframes: Sequence[str] = ("1h", "4h"),
    raw_by_timeframe: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Append event columns to a precomputed causal TrendState feature table."""
    events, diagnostics = directional_event_features(
        raw,
        symbol,
        x.index,
        timeframes=timeframes,
        raw_by_timeframe=raw_by_timeframe,
    )
    if not events.index.equals(x.index):
        raise ValueError("Event features and base features have different decision indexes")
    return pd.concat([x, events], axis=1), diagnostics
