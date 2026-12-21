"""Offline factors aligned by observation close and first availability.

Retrospective downloads have no implied historical publication timestamp.
Callers must choose and document an availability assumption or use recorded
first ingestion. No desktop label, frozen strategy or model state is modified.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import talib

from .candles import COLUMNS, STEP, aggregate


@dataclass
class _Source:
    rows: pd.DataFrame
    cadence: pd.Timedelta

    def __post_init__(self):
        self.times = pd.DatetimeIndex(self.rows.observation_time).asi8
        self.available = pd.DatetimeIndex(self.rows.available_time).asi8
        self.quality = self.rows.quality_status.to_numpy()

    def latest(self, instant, max_age):
        usable = np.flatnonzero((self.times <= instant.value) & (self.available <= instant.value))
        if not len(usable):
            return None, "not_yet_available" if len(self.rows) else "missing"
        index = int(usable[-1])
        if instant.value - self.times[index] > max_age.value:
            return index, "stale"
        return index, str(self.quality[index])

    def window(self, index, instant, horizon):
        """Require every expected source bucket and every publication by now."""
        if index is None or horizon.value % self.cadence.value:
            return None
        count = horizon.value // self.cadence.value
        start = index + 1 - count
        if count < 1 or start < 0:
            return None
        selection = slice(start, index + 1)
        if (self.available[selection] > instant.value).any():
            return None
        if (self.quality[selection] != "ok").any():
            return None
        if count > 1 and (np.diff(self.times[selection]) != self.cadence.value).any():
            return None
        return self.rows.iloc[selection]

    def change(self, index, instant, horizon):
        if index is None or horizon.value % self.cadence.value:
            return np.nan
        anchor_time = self.times[index] - horizon.value
        anchor = int(np.searchsorted(self.times, anchor_time))
        if anchor >= len(self.times) or self.times[anchor] != anchor_time:
            return np.nan
        if self.available[anchor] > instant.value or self.quality[anchor] != "ok":
            return np.nan
        if self.quality[index] != "ok" or self.rows.oi_btc.iloc[anchor] <= 0:
            return np.nan
        return float(self.rows.oi_btc.iloc[index] / self.rows.oi_btc.iloc[anchor] - 1)

    def percentile(self, index, instant, lookback, min_observations):
        if index is None:
            return np.nan
        lo = np.searchsorted(self.times, self.times[index] - lookback.value, side="right")
        valid = (self.available[lo:index + 1] <= instant.value) & (self.quality[lo:index + 1] == "ok")
        values = self.rows.oi_btc.iloc[lo:index + 1].to_numpy()[valid]
        if len(values) < min_observations or self.quality[index] != "ok":
            return np.nan
        value = self.rows.oi_btc.iloc[index]
        return float(((values < value).sum() + 0.5 * (values == value).sum()) / len(values))


def _observations(frame, values, label, cadence):
    cadence = pd.Timedelta(cadence)
    if pd.isna(cadence) or cadence <= pd.Timedelta(0):
        raise ValueError("source cadence must be positive")
    if frame is None:
        return None
    required = {"observation_time", "available_time", *values}
    if not required.issubset(frame):
        raise ValueError(f"{label} observations are missing columns {sorted(required - set(frame))}")
    out = frame.copy()
    for col in ("observation_time", "available_time"):
        out[col] = pd.to_datetime(out[col], utc=True, errors="raise").dt.as_unit("ns")
        if out[col].isna().any():
            raise ValueError(f"{label}.{col} contains a missing timestamp")
    if (out.available_time < out.observation_time).any():
        raise ValueError(f"{label} cannot be available before its observation interval ends")
    if out.observation_time.duplicated().any():
        raise ValueError(f"{label} has duplicate observation times or unresolved revisions")
    out = out.sort_values("observation_time", kind="stable").reset_index(drop=True)
    # Backward archive pagination naturally produces nonmonotone ingestion
    # timestamps. Each observation's own availability is checked independently.
    if "quality_status" not in out:
        out["quality_status"] = "ok"
    if out.quality_status.isna().any():
        raise ValueError(f"{label} contains a missing quality status")
    for column in values:
        out[column] = pd.to_numeric(out[column], errors="raise").astype(float)
        if not np.isfinite(out[column]).all() or (out[column] < 0).any():
            raise ValueError(f"{label}.{column} must be finite and nonnegative")
    if values == ("oi_btc",):
        out.loc[out.oi_btc.eq(0), "quality_status"] = "zero_padded"
    else:
        out.loc[out[list(values)].sum(axis=1).eq(0), "quality_status"] = "zero_padded"
    return _Source(out, cadence)


def _ohlcv_features(frame):
    rows = frame[COLUMNS].copy().reset_index(drop=True)
    rows["date"] = pd.to_datetime(rows.date, utc=True).dt.as_unit("ns")
    values = rows[COLUMNS[1:]].to_numpy(float)
    invalid = (
        not np.isfinite(values).all()
        or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any()
        or (rows.high < rows[["open", "close", "low"]].max(axis=1)).any()
        or (rows.low > rows[["open", "close", "high"]].min(axis=1)).any()
    )
    continuous = rows.date.diff().iloc[1:].eq(STEP).all()
    if invalid or rows.date.isna().any():
        raise ValueError("OHLCV input contains invalid prices or timestamps")
    if len(rows) % 16 or not continuous or len(rows) and rows.date.iloc[0] != rows.date.iloc[0].floor("4h"):
        raise ValueError("OHLCV input must contain only complete uninterrupted 4h buckets")
    bars = aggregate(rows, "4h")
    close, high, low, volume = (bars[c].astype(float) for c in ("close", "high", "low", "volume"))
    atr = talib.ATR(high.to_numpy(), low.to_numpy(), close.to_numpy(), timeperiod=14) if len(bars) else []
    returns = close.pct_change(fill_method=None)
    rv24 = returns.rolling(6, min_periods=6).std(ddof=0)
    rv30d = returns.rolling(180, min_periods=180).std(ddof=0)
    clv = (2 * close - high - low) / (high - low).replace(0, np.nan)
    result = pd.DataFrame({
        "decision_time": bars.date + pd.Timedelta("4h"),
        "ohlcv_atr_pct_4h": atr / close if len(bars) else close,
        "ohlcv_return_4h": returns,
        "ohlcv_return_24h": close.pct_change(6, fill_method=None),
        "ohlcv_return_7d": close.pct_change(42, fill_method=None),
        "ohlcv_realized_vol_24h": rv24,
        "ohlcv_vol_compression_24h_vs_30d": rv24 / rv30d.replace(0, np.nan),
        "ohlcv_efficiency_24h": close.diff(6).abs() / close.diff().abs().rolling(6).sum().replace(0, np.nan),
        "ohlcv_efficiency_7d": close.diff(42).abs() / close.diff().abs().rolling(42).sum().replace(0, np.nan),
        "ohlcv_close_location_4h": clv,
        "ohlcv_signed_volume_proxy_24h": (clv * volume).rolling(6).sum() / volume.rolling(6).sum().replace(0, np.nan),
        "ohlcv_volume_ratio_30d": volume / volume.rolling(180).median().replace(0, np.nan),
        "ohlcv_distance_ma144_atr": (close - close.rolling(144).mean()) / np.asarray(atr),
    })
    return result


def build_factor_table(
    frame: pd.DataFrame, *, oi: pd.DataFrame | None = None, taker: pd.DataFrame | None = None,
    oi_interval="4h", taker_interval="4h", oi_max_age="4h", taker_max_age="4h",
    percentile_lookback="30D", percentile_min_observations=180,
) -> pd.DataFrame:
    """Compute factors only from already observable closed source buckets.

    OI horizons and flow windows end at the newest usable observation, whose
    timestamp and age are exported. Daily OI never supplies a 4h change. Flow
    sums require every expected bucket and all quality flags to be good.
    """
    if isinstance(percentile_min_observations, bool) or not isinstance(percentile_min_observations, int) or percentile_min_observations < 2:
        raise ValueError("percentile_min_observations must be an integer of at least 2")
    sources = {
        "oi": _observations(oi, ("oi_btc",), "oi", oi_interval),
        "taker": _observations(taker, ("taker_buy_btc", "taker_sell_btc"), "taker", taker_interval),
    }
    ages = {"oi": pd.Timedelta(oi_max_age), "taker": pd.Timedelta(taker_max_age)}
    lookback = pd.Timedelta(percentile_lookback)
    if any(pd.isna(v) or v <= pd.Timedelta(0) for v in [*ages.values(), lookback]):
        raise ValueError("max ages and percentile lookback must be positive")
    out = _ohlcv_features(frame)
    prices = out.set_index("decision_time").ohlcv_return_24h
    records = []
    for instant in pd.DatetimeIndex(out.decision_time):
        record = {}
        for name, source in sources.items():
            idx, status = source.latest(instant, ages[name]) if source else (None, "absent")
            row = source.rows.iloc[idx] if idx is not None else None
            usable = status == "ok"
            record.update({
                f"{name}_status": status,
                f"{name}_observation_time": row.observation_time if row is not None else pd.NaT,
                f"{name}_available_time": row.available_time if row is not None else pd.NaT,
                f"{name}_age_hours": (instant - row.observation_time).total_seconds() / 3600 if row is not None else np.nan,
            })
            if name == "oi":
                record["oi_btc"] = row.oi_btc if usable else np.nan
                for horizon in ("4h", "24h"):
                    record[f"oi_change_{horizon}"] = source.change(idx, instant, pd.Timedelta(horizon)) if usable else np.nan
                record["oi_percentile_30d"] = source.percentile(idx, instant, lookback, percentile_min_observations) if usable else np.nan
            else:
                for horizon in ("4h", "24h"):
                    window = source.window(idx, instant, pd.Timedelta(horizon)) if usable else None
                    net = float((window.taker_buy_btc - window.taker_sell_btc).sum()) if window is not None else np.nan
                    total = float((window.taker_buy_btc + window.taker_sell_btc).sum()) if window is not None else np.nan
                    record[f"taker_imbalance_{horizon}"] = net / total if total > 0 else np.nan
                    record[f"taker_cvd_change_btc_{horizon}"] = net
                    record[f"taker_{horizon}_status"] = "ok" if window is not None else (status if not usable else "insufficient_or_invalid_window")
                price = prices.get(row.observation_time, np.nan) if usable else np.nan
                flow = record["taker_imbalance_24h"]
                # A fixed-window price/flow sign disagreement is exported.
                # No swing-based CVD divergence is claimed.
                record["price_taker_disagreement_24h"] = float(price * flow < 0) if np.isfinite(price) and np.isfinite(flow) else np.nan
        records.append(record)
    return pd.concat([out, pd.DataFrame(records)], axis=1)


def source_summary(frame: pd.DataFrame | None, *, name: str, values: tuple[str, ...], cadence="4h") -> Mapping[str, object]:
    normalized = _observations(frame, values, name, cadence)
    if normalized is None:
        return {"status": "not_supplied", "rows": 0}
    rows = normalized.rows
    return {
        "status": "provided", "rows": len(rows), "cadence": str(normalized.cadence),
        "observation_start": rows.observation_time.min(), "observation_end": rows.observation_time.max(),
        "availability_start": rows.available_time.min(), "availability_end": rows.available_time.max(),
        "quality_counts": rows.quality_status.value_counts().to_dict(),
    }
