"""Closed UTC candles, canonical symbol/Feather naming, and 15m OHLCV normalization."""

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=15)
STEP_MS = 900_000
PERIOD_MS = {"15m": STEP_MS, "1h": STEP_MS * 4, "4h": STEP_MS * 16, "1d": STEP_MS * 96}
COLUMNS = ["date", "open", "high", "low", "close", "volume"]
FEATHER_SUFFIX = "_USDT_USDT-15m-futures.feather"


def normalize_symbol(symbol: str) -> str:
    """Normalize plain ('btc'), unified ('BTC/USDT:USDT'), or OKX ('BTC-USDT-SWAP') symbols."""
    raw = (symbol or "").strip().upper()
    if not raw:
        raise ValueError("Symbol must be a non-empty string")
    if "/" in raw:
        base = raw.split("/", 1)[0].strip()
    elif raw.endswith("_USDT_USDT"):
        base = raw[: -len("_USDT_USDT")].strip()
    elif raw.endswith("-USDT-SWAP"):
        base = raw[: -len("-USDT-SWAP")].strip()
    elif "-" in raw:
        base = raw.split("-", 1)[0].strip()
    else:
        base = raw
    if not base:
        raise ValueError("Symbol must be a non-empty string")
    return base


def to_freqai_pair(symbol: str) -> str:
    """Normalize symbol into FreqAI's expected 'BASE/QUOTE' format."""
    if "/" in symbol:
        parts = symbol.split("/", 1)
        return f"{parts[0]}/{parts[1]}"
    for sep in ("-", "_"):
        if sep in symbol:
            parts = symbol.split(sep, 1)
            return f"{parts[0]}/{parts[1]}"
    if symbol.endswith("USDT") and len(symbol) > 4:
        return f"{symbol[:-4]}/USDT"
    return f"{symbol}/USDT"


def feather_filename(symbol: str) -> str:
    """Canonical 15m futures Feather filename for a contract symbol."""
    return f"{normalize_symbol(symbol)}{FEATHER_SUFFIX}"


def empty_ohlcv_frame() -> pd.DataFrame:
    """Return an empty UTC-ns float64 OHLCV DataFrame."""
    return pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns, UTC]"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        }
    )


def normalize_ohlcv_frame(frame: pd.DataFrame, *, max_open_ms: int | None = None) -> pd.DataFrame:
    """Return a sorted, 15m-aligned UTC-ns OHLCV copy deduplicated with keep='last'."""
    if frame is None or frame.empty or not set(COLUMNS).issubset(frame.columns):
        return empty_ohlcv_frame()
    df = frame.loc[:, COLUMNS].copy()
    dates = pd.to_datetime(df["date"], utc=True, errors="coerce")
    valid = dates.notna()
    for col in COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        valid &= df[col].notna()
    df = df.loc[valid].copy()
    if df.empty:
        return empty_ohlcv_frame()

    df["date"] = dates.loc[df.index].dt.as_unit("ns")
    ts_ms = df["date"].astype("int64") // 1_000_000
    aligned = (ts_ms >= 0) & ((ts_ms % STEP_MS) == 0)
    if max_open_ms is not None:
        aligned &= ts_ms <= max_open_ms
    df = df.loc[aligned].copy()
    if df.empty:
        return empty_ohlcv_frame()

    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    for col in COLUMNS[1:]:
        df[col] = df[col].astype(np.float64)
    return df


def aggregate(frame: pd.DataFrame, period: str) -> pd.DataFrame:
    size = {"15m": 1, "1h": 4, "4h": 16, "1d": 96}[period]
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS).astype({"date": "datetime64[ns, UTC]"})
    rows = frame[COLUMNS].drop_duplicates("date", keep="last").sort_values("date")
    rows = rows[rows.date.dt.floor("15min") == rows.date].dropna()
    if size == 1:
        return rows.reset_index(drop=True)
    groups = rows.groupby(rows.date.dt.floor(STEP * size))
    values = groups.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return values[groups.size() == size].reset_index()


def to_chart(frame, period, *, before: int | None = None, limit: int | None = 1500):
    bars = aggregate(frame, period).copy()
    bars["time"] = bars.pop("date").astype("datetime64[ns, UTC]").astype("int64") // 1_000_000_000
    if before is not None:
        bars = bars[bars["time"] < int(before)]
    if limit is not None:
        bars = bars.tail(max(0, int(limit)))
    return bars.to_dict("records")
