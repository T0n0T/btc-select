"""Closed UTC candles, indexed by the open time of each period."""

import pandas as pd

STEP = pd.Timedelta(minutes=15)
STEP_MS = 900_000
PERIOD_MS = {"15m": STEP_MS, "1h": STEP_MS * 4, "4h": STEP_MS * 16, "1d": STEP_MS * 96}
COLUMNS = ["date", "open", "high", "low", "close", "volume"]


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
