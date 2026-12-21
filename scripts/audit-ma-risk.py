#!/usr/bin/env python3
"""Independent chronological replay auditor for the nominal MA144 MA-risk study.

This script intentionally does not import btc_select.nominal_exit or any engine
module. It recomputes 4h bars, SMA/ATR(14)/RSI features, exact MA144 crossings
and every 15-minute exit path directly from the cropped raw OHLCV file, then
compares the runner's trades, opportunities, controls, features and model folds
against the independent replay.

Usage:
    python scripts/audit-ma-risk.py STUDY_FOLDER [--data RAW_OHLCV]

It writes STUDY_FOLDER/audit.json and exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=15)
FOUR_HOURS = pd.Timedelta(hours=4)
STEP_NS = int(STEP.value)
FOUR_NS = int(FOUR_HOURS.value)
HOUR_NS = 3_600_000_000_000
DAY_NS = 86_400_000_000_000

PERIODS = (48, 96, 144, 200)
CROSSINGS = tuple((f"price_ma{n}", 0, n) for n in PERIODS) + tuple(
    (f"ma{fast}_ma{slow}", fast, slow) for fast, slow in itertools.combinations(PERIODS, 2)
)

POLICY_DEFAULTS: dict[str, Any] = {
    "ma": 48,
    "hard_stop": False,
    "atr_multiple": 1.5,
    "stop_cap": 0.025,
    "breakeven_r": None,
    "stagnation_bars": None,
    "min_move_pct": None,
    "max_holding_bars": None,
    "close_execution": False,
}

EXPECTED_COSTS = (0.0005, 0.0002)
MAX_STORED_ERRORS = 250


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _norm(name: Any) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _is_nan(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def _ns_to_ts(ns: Any) -> pd.Timestamp:
    if ns is None or _is_nan(ns):
        return pd.NaT
    return pd.Timestamp(pd.to_datetime(int(ns), unit="ns", utc=True))


def _ts_to_ns(value: Any) -> int | None:
    if value is None or _is_nan(value):
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return int(stamp.as_unit("ns").value)


def _to_utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp


def _parse_time_scalar(value: Any, column_name: str = "") -> pd.Timestamp:
    if value is None or _is_nan(value):
        return pd.NaT
    norm = _norm(column_name)
    if isinstance(value, (int, np.integer)) or (
        isinstance(value, (float, np.floating)) and not math.isnan(float(value))
        and abs(float(value)) > 1e11
    ):
        number = int(value)
        if norm.endswith("ns") or abs(number) >= 10 ** 14:
            return pd.Timestamp(pd.to_datetime(number, unit="ns", utc=True))
        if abs(number) >= 10 ** 11:
            return pd.Timestamp(pd.to_datetime(number, unit="ms", utc=True))
        return pd.Timestamp(pd.to_datetime(number, unit="s", utc=True))
    stamp = pd.Timestamp(value)
    if stamp is pd.NaT:
        return pd.NaT
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.as_unit("ns")


def _parse_time_series(series: pd.Series, column_name: str = "") -> pd.Series:
    norm = _norm(column_name)
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True).dt.as_unit("ns")
    if pd.api.types.is_numeric_dtype(series) and (norm.endswith("ns") or series.abs().max(skipna=True) >= 10 ** 14):
        values = pd.to_numeric(series, errors="coerce")
        return pd.to_datetime(values, unit="ns", utc=True).dt.as_unit("ns")
    values = series.map(lambda value: _parse_time_scalar(value, column_name))
    return pd.Series(pd.to_datetime(values, utc=True), index=series.index).dt.as_unit("ns")


def _colmap(df: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for column in df.columns:
        mapping.setdefault(_norm(column), str(column))
    return mapping


def _find_col(mapping: dict[str, str], aliases: tuple[str, ...] | list[str]) -> str | None:
    for alias in aliases:
        key = _norm(alias)
        if key in mapping:
            return mapping[key]
    return None


def _as_mapping(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    try:
        from dataclasses import fields, is_dataclass

        if is_dataclass(raw):
            return {field.name: getattr(raw, field.name) for field in fields(raw)}
    except Exception:
        pass
    if hasattr(raw, "__dict__"):
        return {key: value for key, value in vars(raw).items() if not key.startswith("_")}
    out: dict[str, Any] = {}
    for key in POLICY_DEFAULTS:
        if hasattr(raw, key):
            out[key] = getattr(raw, key)
    for key in ("taker_fee", "slippage", "slippage_bps"):
        if hasattr(raw, key):
            out[key] = getattr(raw, key)
    return out


def _normalize_side(side: Any) -> str:
    if side in ("B", "b", "long", "L", 1):
        return "B"
    if side in ("S", "s", "short", -1):
        return "S"
    raise ValueError(f"Expected B or S, got {side!r}")


def _normalize_policy(raw: Any, effective: Any = None, name: str | None = None) -> dict[str, Any]:
    source = _as_mapping(raw)
    if effective is not None:
        source = {**source, **_as_mapping(effective)}
    # Legacy translation support; the stable contract already uses nominal keys.
    if "hard_stop_atr" in source:
        if source.get("atr_multiple") in (None, POLICY_DEFAULTS["atr_multiple"]) and "hard_stop" not in _as_mapping(raw):
            source["atr_multiple"] = source["hard_stop_atr"]
        source.setdefault("hard_stop", True)
    if "breakeven_trigger_r" in source and "breakeven_r" not in _as_mapping(raw):
        source["breakeven_r"] = source["breakeven_trigger_r"]
    if "max_holding_hours" in source and "max_holding_bars" not in _as_mapping(raw):
        hours = source["max_holding_hours"]
        if hours is not None:
            source["max_holding_bars"] = int(round(float(hours) / 4.0))
    if "kind" in source:
        kind = source.get("kind")
        if kind == "structure" and "lookback_bars" in source:
            source.setdefault("_unsupported_structure_lookback", True)
        if kind == "ma_cross" and "hard_stop_atr" not in source and "hard_stop" not in _as_mapping(raw):
            source.setdefault("hard_stop", False)
    out = dict(POLICY_DEFAULTS)
    for key in POLICY_DEFAULTS:
        if key in source:
            out[key] = source[key]
    out["ma"] = int(out["ma"])
    out["hard_stop"] = bool(out["hard_stop"])
    out["atr_multiple"] = float(out["atr_multiple"])
    out["stop_cap"] = float(out["stop_cap"])
    for key in ("breakeven_r", "min_move_pct"):
        value = out[key]
        out[key] = None if value is None or _is_nan(value) else float(value)
    for key in ("stagnation_bars", "max_holding_bars"):
        value = out[key]
        out[key] = None if value is None or _is_nan(value) else int(value)
    out["close_execution"] = bool(out["close_execution"])
    if name is not None:
        out["_name"] = name
    if source.get("_unsupported_structure_lookback"):
        out["_unsupported_structure_lookback"] = True
    return out


def _normalize_costs(raw: Any) -> dict[str, float]:
    source = _as_mapping(raw)
    fee = source.get("taker_fee", source.get("fee", EXPECTED_COSTS[0]))
    if "slippage" in source and source["slippage"] is not None:
        slip = source["slippage"]
    elif "slippage_bps" in source and source["slippage_bps"] is not None:
        slip = float(source["slippage_bps"]) / 10_000.0
    else:
        slip = EXPECTED_COSTS[1]
    fee, slip = float(fee), float(slip)
    if not math.isfinite(fee) or not math.isfinite(slip) or fee < 0 or slip < 0:
        raise ValueError(f"Invalid nominal costs: fee={fee}, slippage={slip}")
    return {"taker_fee": fee, "slippage": slip}


def _pct_change(series: pd.Series, periods: int = 1) -> pd.Series:
    try:
        return series.pct_change(periods, fill_method=None)
    except TypeError:
        return series.pct_change(periods)


# ---------------------------------------------------------------------------
# Independent market, indicators and chronological nominal replay
# ---------------------------------------------------------------------------

class MarketData:
    """Independent 4h indicators, features, crossings and 15m nominal exit replay."""

    def __init__(self, frame: pd.DataFrame, start: Any = None, end: Any = None):
        data = frame.copy()
        if "date" not in data.columns:
            if isinstance(data.index, pd.DatetimeIndex):
                data = data.reset_index()
                data = data.rename(columns={data.columns[0]: "date"})
            else:
                raise ValueError("Raw frame requires a date column")
        needed = {"date", "open", "high", "low", "close"}
        missing = sorted(needed - set(data.columns))
        if missing:
            raise ValueError(f"Raw frame missing columns: {missing}")
        if "volume" not in data.columns:
            data["volume"] = 0.0
        data["date"] = pd.to_datetime(data["date"], utc=True, errors="raise").dt.as_unit("ns")
        if start is not None:
            data = data.loc[data["date"].ge(_to_utc(start))]
        if end is not None:
            data = data.loc[data["date"].lt(_to_utc(end))]
        if data.empty:
            raise ValueError("Raw frame is empty after date cropping")
        if data["date"].duplicated().any():
            raise ValueError("Raw frame has duplicate timestamps")
        data = data.sort_values("date").reset_index(drop=True)
        self.dates = pd.DatetimeIndex(data["date"]).as_unit("ns")
        self.dates_ns = self.dates.asi8.astype(np.int64)
        if len(self.dates_ns) > 1 and not np.all(np.diff(self.dates_ns) == STEP_NS):
            raise ValueError("Raw frame is not continuous 15m UTC candles")
        self.frame = data
        self.opens = data["open"].to_numpy(dtype=float)
        self.highs = data["high"].to_numpy(dtype=float)
        self.lows = data["low"].to_numpy(dtype=float)
        self.closes = data["close"].to_numpy(dtype=float)
        self.volumes = data["volume"].to_numpy(dtype=float)
        self.n = len(data)
        for name, arr in (("open", self.opens), ("high", self.highs), ("low", self.lows), ("close", self.closes)):
            if not np.isfinite(arr).all() or (arr <= 0).any():
                raise ValueError(f"Invalid {name} prices in raw frame")
        if not np.isfinite(self.volumes).all() or (self.volumes < 0).any():
            raise ValueError("Invalid volume in raw frame")
        self.cutoff_ns = int(self.dates_ns[-1]) + STEP_NS

        # Complete UTC 4h bars only; bar open is floor(date, 4h) and must start at open.
        bar_open = self.dates.floor("4h")
        grouped = data.groupby(bar_open, sort=True)
        counts = grouped.size()
        first_dates = grouped["date"].first()
        bars = grouped.agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        valid = counts.eq(16) & first_dates.eq(bars.index)
        if not valid.any():
            raise ValueError("No complete 4h bars in raw frame")
        bars = bars.loc[valid]
        self.bar_open = pd.DatetimeIndex(bars.index).as_unit("ns")
        self.bar_open_ns = self.bar_open.asi8.astype(np.int64)
        self.bar_close_ns = self.bar_open_ns + FOUR_NS
        self.bar_close_map = {int(ns): i for i, ns in enumerate(self.bar_close_ns)}
        self.m = len(bars)
        self.bar_open_price = bars["open"].to_numpy(dtype=float)
        self.bar_high = bars["high"].to_numpy(dtype=float)
        self.bar_low = bars["low"].to_numpy(dtype=float)
        self.bar_close = bars["close"].to_numpy(dtype=float)
        self.bar_volume = bars["volume"].to_numpy(dtype=float)
        self.decision_ns = self.bar_close_ns.copy()

        self._sma_cache: dict[int, np.ndarray] = {}
        self._compute_features()
        self._compute_crossings_and_sides()

    def get_sma(self, period: int) -> np.ndarray:
        period = int(period)
        if period not in self._sma_cache:
            values = pd.Series(self.bar_close).rolling(period, min_periods=period).mean().to_numpy(dtype=float)
            self._sma_cache[period] = values
        return self._sma_cache[period]

    @staticmethod
    def _wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
        n = len(close)
        atr = np.full(n, np.nan, dtype=float)
        if n <= period:
            return atr
        prev = np.r_[close[0], close[:-1]]
        tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
        tr[0] = high[0] - low[0]
        atr[period] = tr[1 : period + 1].mean()
        for i in range(period + 1, n):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
        return atr

    @staticmethod
    def _wilder_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
        n = len(close)
        rsi = np.full(n, np.nan, dtype=float)
        if n <= period:
            return rsi
        delta = np.diff(close, prepend=np.nan)
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        avg_gain = gain[1 : period + 1].mean()
        avg_loss = loss[1 : period + 1].mean()
        rsi[period] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
        for i in range(period + 1, n):
            avg_gain = (avg_gain * (period - 1) + gain[i]) / period
            avg_loss = (avg_loss * (period - 1) + loss[i]) / period
            rsi[i] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
        return rsi

    def _compute_features(self) -> None:
        close_s = pd.Series(self.bar_close)
        pd.Series(self.bar_open_price)
        vol_s = pd.Series(self.bar_volume)
        ma = {n: close_s.rolling(n, min_periods=n).mean() for n in PERIODS}
        for n, values in ma.items():
            self._sma_cache[n] = values.to_numpy(dtype=float)
        self.atr14 = self._wilder_atr(self.bar_high, self.bar_low, self.bar_close, 14)
        rsi = self._wilder_rsi(self.bar_close, 14)
        features: dict[str, np.ndarray] = {}
        for n in PERIODS:
            average = ma[n]
            features[f"%-distance_ma{n}_4h"] = (close_s / average - 1.0).to_numpy(dtype=float)
            features[f"%-slope_ma{n}_4h"] = (average / average.shift(6) - 1.0).to_numpy(dtype=float)
        for name, fast, slow in CROSSINGS:
            left = close_s if fast == 0 else ma[fast]
            with np.errstate(divide="ignore", invalid="ignore"):
                spread = ((left - ma[slow]) / close_s).to_numpy(dtype=float)
            features[f"%-spread_{name}_4h"] = spread
        with np.errstate(divide="ignore", invalid="ignore"):
            features["%-atr_pct_4h"] = self.atr14 / self.bar_close
            features["%-body_atr_4h"] = np.where(
                self.atr14 != 0, (self.bar_close - self.bar_open_price) / self.atr14, np.nan
            )
        features["%-return_4h"] = _pct_change(close_s, 1).to_numpy(dtype=float)
        features["%-return_24h"] = _pct_change(close_s, 6).to_numpy(dtype=float)
        features["%-return_7d_4h"] = _pct_change(close_s, 42).to_numpy(dtype=float)
        features["%-rsi_4h"] = rsi / 100.0
        with np.errstate(divide="ignore", invalid="ignore"):
            volume_mean = vol_s.shift().rolling(20).mean().replace(0, np.nan)
            features["%-volume_ratio_4h"] = (vol_s / volume_mean).to_numpy(dtype=float)
        self.features = features
        self.feature_cols = list(features)
        self.feature_matrix = np.column_stack([features[name] for name in self.feature_cols])
        self.finite = np.isfinite(self.feature_matrix).all(axis=1)
        distance = features["%-distance_ma200_4h"]
        slope = features["%-slope_ma200_4h"]
        self.phase = np.select(
            [(distance > 0) & (slope > 0), (distance < 0) & (slope < 0)],
            ["up", "down"],
            default="mixed",
        ).astype(str)
        self.atr_price = self.atr14

    def _compute_crossings_and_sides(self) -> None:
        spread = self.features["%-spread_price_ma144_4h"]
        previous = np.r_[np.nan, spread[:-1]] if len(spread) else np.array([], dtype=float)
        with np.errstate(invalid="ignore"):
            up = (spread > 0) & (previous <= 0)
            down = (spread < 0) & (previous >= 0)
        self.up = up
        self.down = down
        j = np.arange(self.m)
        # Last complete 4h decision at the cutoff is kept for unfilled inventory.
        tradable = self.finite & (j <= self.m - 1) & (self.decision_ns <= self.cutoff_ns)
        self.tradable = tradable
        self.rule_masks = {"B": up & tradable, "S": down & tradable}
        self.sides: dict[str, dict[str, Any]] = {}
        for side in ("B", "S"):
            eligible = (spread > 0) if side == "B" else (spread < 0)
            eligible_series = pd.Series(eligible)
            leg = (~eligible_series).cumsum().to_numpy(dtype=np.int64)
            age_bars = (eligible_series.groupby(leg).cumsum() - 1).to_numpy(dtype=np.int64)
            age_hours_all = (age_bars * 4).astype(float)
            age_hours = np.where(eligible, age_hours_all, np.nan)
            age_bucket = np.where(age_hours < 24, "0-24", np.where(age_hours < 72, "24-72", "72+"))
            self.sides[side] = {
                "eligible": eligible,
                "leg": leg,
                "age_hours": age_hours,
                "age_bucket": age_bucket,
            }

    def atr_at(self, decision_ns: int) -> float:
        j = self.bar_close_map.get(int(decision_ns))
        if j is None:
            return float("nan")
        return float(self.atr14[j])

    def _resolve_atr(self, atr: Any, entry_ns_values: np.ndarray) -> np.ndarray:
        count = len(entry_ns_values)
        if atr is None:
            return np.array([self.atr_at(int(ns)) for ns in entry_ns_values], dtype=float)
        if isinstance(atr, pd.Series):
            values = pd.to_numeric(atr, errors="coerce").to_numpy(dtype=float)
            if isinstance(atr.index, pd.DatetimeIndex):
                index_ns = atr.index.as_unit("ns").asi8.astype(np.int64)
                lookup = {int(ns): float(value) for ns, value in zip(index_ns, values)}
                if all(int(ns) in lookup for ns in entry_ns_values):
                    return np.array([lookup[int(ns)] for ns in entry_ns_values], dtype=float)
                # ATR series indexed by 4h bar close/open may be passed through.
            if len(values) == count:
                return values
            if len(values) == self.m:
                mapped = []
                for ns in entry_ns_values:
                    j = self.bar_close_map.get(int(ns))
                    mapped.append(float(values[j]) if j is not None else np.nan)
                return np.array(mapped, dtype=float)
            raise ValueError(f"atr Series length {len(values)} does not match decisions {count}")
        arr = np.asarray(atr, dtype=float)
        if arr.ndim == 0:
            return np.full(count, float(arr), dtype=float)
        arr = arr.reshape(-1)
        if len(arr) == count:
            return arr
        if len(arr) == self.m:
            return np.array(
                [float(arr[self.bar_close_map[int(ns)]]) if int(ns) in self.bar_close_map else np.nan for ns in entry_ns_values],
                dtype=float,
            )
        if len(arr) == self.n:
            mapped = []
            for ns in entry_ns_values:
                pos = int(np.searchsorted(self.dates_ns, int(ns), side="left"))
                mapped.append(float(arr[pos]) if pos < self.n and self.dates_ns[pos] == int(ns) else np.nan)
            return np.array(mapped, dtype=float)
        raise ValueError(f"atr length {len(arr)} does not match decisions {count}, 4h bars {self.m}, or 15m frame {self.n}")

    def _outcome_one(
        self,
        entry_ns: int,
        sign: int,
        atr_value: float,
        policy: dict[str, Any],
        costs: dict[str, float],
        sma_arr: np.ndarray,
    ) -> dict[str, Any]:
        fee = costs["taker_fee"]
        slip = costs["slippage"]
        int(policy["ma"])
        hard_stop = bool(policy["hard_stop"])
        atr_multiple = float(policy["atr_multiple"])
        stop_cap = float(policy["stop_cap"])
        breakeven_r = policy["breakeven_r"]
        stagnation_bars = policy["stagnation_bars"]
        min_move_pct = policy["min_move_pct"]
        max_holding_bars = policy["max_holding_bars"]
        close_execution = bool(policy["close_execution"])

        base: dict[str, Any] = {
            "decision_ns": int(entry_ns),
            "decision_time": _ns_to_ts(entry_ns),
            "entry_ns": None,
            "entry_time": pd.NaT,
            "entry_price": np.nan,
            "entry_fill_price": np.nan,
            "entry_raw_price": np.nan,
            "initial_risk_price": np.nan,
            "initial_risk_return": np.nan,
            "initial_risk_fraction": np.nan,
            "initial_risk_pct": np.nan,
            "initial_stop_price": np.nan,
            "initial_risk_reference_only": not hard_stop,
            "breakeven_price": np.nan,
            "hard_stop_price": np.nan,
            "exit_ns": None,
            "exit_time": pd.NaT,
            "exit_price": np.nan,
            "exit_fill_price": np.nan,
            "exit_raw_price": np.nan,
            "exit_reason": None,
            "exit_reasons": (),
            "status": "unfilled",
            "holding_hours": np.nan,
            "observed_holding_hours": np.nan,
            "net_return": np.nan,
            "exit_net_return": np.nan,
            "r_return": np.nan,
            "r_multiple": np.nan,
            "gross_return": np.nan,
            "raw_return": np.nan,
            "mae_return": np.nan,
            "mfe_return": np.nan,
            "mae_pct": np.nan,
            "mfe_pct": np.nan,
            "mae_r": np.nan,
            "mfe_r": np.nan,
            "label_available_time": pd.NaT,
            "gap_stop": False,
            "trigger_time": pd.NaT,
            "breakeven_armed": False,
            "breakeven_time": pd.NaT,
            "ambiguous_bars": 0,
            "ambiguous_intrabar": False,
            "ambiguous_trigger_stop": False,
            "mark_time": _ns_to_ts(self.cutoff_ns),
            "mark_price": float(self.closes[-1]),
            "mark_gross_return": np.nan,
            "_mae_raw_return": np.nan,
            "_mae_fill_return": np.nan,
            "_mfe_raw_return": np.nan,
            "_mfe_fill_return": np.nan,
            "_reason_families": (),
            "_exit_exc_bar": None,
        }
        pos = int(np.searchsorted(self.dates_ns, int(entry_ns), side="left"))
        if pos >= self.n or self.dates_ns[pos] != int(entry_ns):
            return base

        a = pos
        raw_entry = float(self.opens[a])
        entry_fill = raw_entry * (1.0 + sign * slip)
        if not math.isfinite(atr_value) or atr_value <= 0:
            r0 = float("nan")
        else:
            r0 = min(atr_multiple * float(atr_value), stop_cap * entry_fill)
        risk_return = r0 / entry_fill if math.isfinite(r0) and entry_fill > 0 else float("nan")
        initial_stop = entry_fill - sign * r0 if math.isfinite(r0) else float("nan")
        be_price = float("nan")
        if breakeven_r is not None and math.isfinite(r0) and entry_fill > 0:
            # Raw stop whose actual exit fill after fees and adverse exit slippage breaks even.
            be_exit_fill = entry_fill * (1.0 + sign * fee) / (1.0 - sign * fee)
            be_price = be_exit_fill / (1.0 - sign * slip)
        trigger_price = (
            entry_fill + sign * float(breakeven_r) * r0
            if breakeven_r is not None and math.isfinite(r0)
            else float("nan")
        )

        base.update(
            entry_ns=int(entry_ns),
            entry_time=_ns_to_ts(entry_ns),
            entry_price=float(entry_fill),
            entry_fill_price=float(entry_fill),
            entry_raw_price=float(raw_entry),
            initial_risk_price=float(r0),
            initial_risk_return=float(risk_return),
            initial_risk_fraction=float(risk_return),
            initial_risk_pct=float(risk_return * 100.0) if math.isfinite(risk_return) else float("nan"),
            initial_stop_price=float(initial_stop) if math.isfinite(initial_stop) else np.nan,
            hard_stop_price=float(initial_stop) if hard_stop and math.isfinite(initial_stop) else np.nan,
            breakeven_price=float(be_price),
            mark_gross_return=float(sign * (self.closes[-1] - raw_entry) / raw_entry),
        )

        be_active = False
        be_triggered_time_ns: int | None = None
        closes_seen = 0
        max_move = -float("inf")
        ambiguous_trigger_bars = 0

        status = "right_censored"
        exit_ns: int | None = None
        exit_raw = float("nan")
        exit_reason = None
        reason_families: tuple[str, ...] = ()
        gap_stop = False
        exit_exc_bar: int | None = None
        trigger_time_ns: int | None = None
        ambiguous_intrabar = False
        ambiguous_trigger_stop = False

        for i in range(a, self.n):
            stop_kind = None
            stop_price = None
            if hard_stop and math.isfinite(initial_stop):
                stop_kind = "hard_stop"
                stop_price = initial_stop
            if breakeven_r is not None and be_active and math.isfinite(be_price):
                if stop_price is None or sign * (be_price - stop_price) > 0:
                    stop_kind = "breakeven"
                    stop_price = be_price

            # Gap has priority over intrabar stop and any close-level exit.
            if stop_price is not None and math.isfinite(stop_price) and sign * (self.opens[i] - stop_price) < 0:
                status = "closed"
                exit_raw = float(self.opens[i])
                exit_ns = int(self.dates_ns[i])
                exit_reason = stop_kind
                reason_families = (stop_kind,)
                gap_stop = True
                exit_exc_bar = i - 1
                break

            # Intrabar stop on trade high/low.
            if stop_price is not None and math.isfinite(stop_price):
                hit = self.lows[i] <= stop_price if sign == 1 else self.highs[i] >= stop_price
                if hit:
                    status = "closed"
                    exit_raw = float(stop_price)
                    exit_ns = int(self.dates_ns[i]) + STEP_NS
                    exit_reason = stop_kind
                    reason_families = (stop_kind,)
                    exit_exc_bar = i
                    # Ambiguity information only (does not change priority).
                    if breakeven_r is not None and not be_active and math.isfinite(trigger_price):
                        fav = self.highs[i] if sign == 1 else self.lows[i]
                        if sign * (fav - trigger_price) >= 0:
                            ambiguous_trigger_stop = True
                            ambiguous_trigger_bars += 1
                    boundary_ns = int(self.dates_ns[i]) + STEP_NS
                    j4 = self.bar_close_map.get(boundary_ns)
                    if j4 is not None:
                        closes_here = closes_seen + 1
                        ma_value = sma_arr[j4]
                        ma_would = math.isfinite(ma_value) and sign * (self.closes[i] - ma_value) < 0
                        stag_would = False
                        if stagnation_bars is not None and closes_here == stagnation_bars and min_move_pct is not None:
                            local_max = max(max_move, sign * (self.closes[i] - entry_fill))
                            stag_would = local_max <= entry_fill * float(min_move_pct) / 100.0 + np.spacing(entry_fill)
                        cap_would = max_holding_bars is not None and closes_here == int(max_holding_bars)
                        if ma_would or stag_would or cap_would:
                            ambiguous_intrabar = True
                    break

            # BE is evaluated after the current bar's stop check and arms only the next bar.
            if breakeven_r is not None and not be_active and math.isfinite(trigger_price):
                favorable = self.highs[i] if sign == 1 else self.lows[i]
                if sign * (favorable - trigger_price) >= 0:
                    be_active = True
                    if trigger_time_ns is None:
                        trigger_time_ns = int(self.dates_ns[i]) + STEP_NS
                        be_triggered_time_ns = trigger_time_ns

            boundary_ns = int(self.dates_ns[i]) + STEP_NS
            j4 = self.bar_close_map.get(boundary_ns)
            if j4 is None:
                continue
            closes_seen += 1
            close_price = float(self.closes[i])
            if stagnation_bars is not None and min_move_pct is not None:
                max_move = max(max_move, sign * (close_price - entry_fill))
            reasons: list[str] = []
            ma_value = sma_arr[j4]
            if math.isfinite(ma_value) and sign * (close_price - ma_value) < 0:
                reasons.append("ma")
            if stagnation_bars is not None and min_move_pct is not None and closes_seen == int(stagnation_bars):
                threshold = entry_fill * float(min_move_pct) / 100.0
                if max_move <= threshold + np.spacing(entry_fill):
                    reasons.append("stagnation")
            if max_holding_bars is not None and closes_seen == int(max_holding_bars):
                reasons.append("max_holding_bars")
            if not reasons:
                continue
            if close_execution:
                status = "closed"
                exit_raw = close_price
                exit_ns = boundary_ns
                exit_reason = reasons[0]
                reason_families = tuple(reasons)
                exit_exc_bar = i
                break
            if i + 1 >= self.n:
                # Signal confirmed at cutoff with no next 15m open: unresolved.
                status = "right_censored"
                exit_ns = None
                exit_raw = float("nan")
                exit_reason = None
                reason_families = ()
                exit_exc_bar = None
                break
            status = "closed"
            exit_raw = float(self.opens[i + 1])
            exit_ns = int(self.dates_ns[i + 1])
            exit_reason = reasons[0]
            reason_families = tuple(reasons)
            exit_exc_bar = i
            break

        if status == "closed":
            exit_fill = exit_raw * (1.0 - sign * slip)
            net = (sign * (exit_fill - entry_fill) - fee * (entry_fill + exit_fill)) / entry_fill
            r_multiple = net / risk_return if math.isfinite(risk_return) and risk_return > 0 else float("nan")
            holding_hours = (exit_ns - entry_ns) / HOUR_NS
            observed_hours = holding_hours
            label_time = _ns_to_ts(exit_ns)
            raw_return = sign * (exit_raw - raw_entry) / raw_entry
            gross_return = sign * (exit_fill - entry_fill) / entry_fill
            exc_last = exit_exc_bar
        else:
            exit_raw = float("nan")
            exit_fill = float("nan")
            net = float("nan")
            r_multiple = float("nan")
            holding_hours = float("nan")
            observed_hours = (self.cutoff_ns - entry_ns) / HOUR_NS
            label_time = pd.NaT
            raw_return = float("nan")
            gross_return = float("nan")
            exc_last = self.n - 1

        # Full-bar excursions; for intrabar exits the entire exit 15m bar is an upper bound.
        # The actual exit fill (adverse slippage included) is also part of the executed path.
        if exc_last is not None and exc_last >= a:
            hi = float(np.max(self.highs[a : exc_last + 1]))
            lo = float(np.min(self.lows[a : exc_last + 1]))
        else:
            hi = lo = raw_entry
        if status == "closed" and math.isfinite(exit_fill):
            hi = max(hi, exit_fill)
            lo = min(lo, exit_fill)
        if sign == 1:
            mfe_fill = max(0.0, (hi - entry_fill) / entry_fill)
            mae_fill = max(0.0, (entry_fill - lo) / entry_fill)
        else:
            mfe_fill = max(0.0, (entry_fill - lo) / entry_fill)
            mae_fill = max(0.0, (hi - entry_fill) / entry_fill)
        # Nominal contract: excursions are relative to actual entry fill and include exit fill.
        mae_return, mfe_return = mae_fill, mfe_fill
        mae_r = mae_return / risk_return if math.isfinite(risk_return) and risk_return > 0 else float("nan")
        mfe_r = mfe_return / risk_return if math.isfinite(risk_return) and risk_return > 0 else float("nan")

        base.update(
            exit_ns=int(exit_ns) if exit_ns is not None else None,
            exit_time=_ns_to_ts(exit_ns),
            exit_price=float(exit_fill),
            exit_fill_price=float(exit_fill),
            exit_raw_price=float(exit_raw),
            exit_reason=exit_reason,
            exit_reasons=reason_families,
            status=status,
            holding_hours=float(holding_hours),
            observed_holding_hours=float(observed_hours),
            net_return=float(net),
            exit_net_return=float(net),
            r_return=float(r_multiple),
            r_multiple=float(r_multiple),
            gross_return=float(gross_return),
            raw_return=float(raw_return),
            mae_return=float(mae_return),
            mfe_return=float(mfe_return),
            mae_pct=float(mae_return * 100.0),
            mfe_pct=float(mfe_return * 100.0),
            mae_r=float(mae_r),
            mfe_r=float(mfe_r),
            label_available_time=label_time,
            gap_stop=bool(gap_stop),
            trigger_time=_ns_to_ts(trigger_time_ns),
            breakeven_armed=bool(be_triggered_time_ns is not None),
            breakeven_time=_ns_to_ts(be_triggered_time_ns),
            ambiguous_bars=int(ambiguous_trigger_bars),
            ambiguous_intrabar=bool(ambiguous_intrabar),
            ambiguous_trigger_stop=bool(ambiguous_trigger_stop),
            _mae_raw_return=float(mae_fill),
            _mae_fill_return=float(mae_fill),
            _mfe_raw_return=float(mfe_fill),
            _mfe_fill_return=float(mfe_fill),
            _reason_families=tuple(reason_families),
            _exit_exc_bar=exit_exc_bar,
        )
        return base

    def replay(self, decisions: Any, side: Any, atr: Any, policy: Any, costs: Any = None) -> pd.DataFrame:
        side_norm = _normalize_side(side)
        sign = 1 if side_norm == "B" else -1
        pol = _normalize_policy(policy)
        cost = _normalize_costs(costs)
        if isinstance(decisions, pd.Series):
            original_index = decisions.index
            raw_values = decisions.tolist()
        elif isinstance(decisions, pd.Index):
            original_index = decisions
            raw_values = list(decisions)
        elif isinstance(decisions, pd.DataFrame):
            column = decisions.columns[0]
            original_index = decisions.index
            raw_values = decisions[column].tolist()
        else:
            raw_values = list(decisions)
            original_index = pd.RangeIndex(len(raw_values))

        parsed = [_parse_time_scalar(value, "decision_time") for value in raw_values]
        entry_ns_list: list[int | None] = []
        for stamp in parsed:
            if stamp is pd.NaT:
                entry_ns_list.append(None)
                continue
            ns = int(stamp.as_unit("ns").value)
            if ns % FOUR_NS == 0:
                entry_ns_list.append(ns)
            elif (ns + STEP_NS) % FOUR_NS == 0:
                entry_ns_list.append(ns + STEP_NS)
            else:
                raise ValueError(f"Decision time {stamp} is neither a 4h boundary nor 15m before one")
        valid_positions = [i for i, ns in enumerate(entry_ns_list) if ns is not None]
        entry_arr = np.array([entry_ns_list[i] for i in valid_positions], dtype=np.int64)
        atr_values = self._resolve_atr(atr, entry_arr) if len(entry_arr) else np.array([], dtype=float)
        atr_map = {i: float(atr_values[k]) for k, i in enumerate(valid_positions)}
        sma_arr = self.get_sma(pol["ma"])
        rows = []
        for i, ns in enumerate(entry_ns_list):
            if ns is None:
                row = self._outcome_one(0, sign, float("nan"), pol, cost, sma_arr)
                row["decision_time"] = pd.NaT
                row["mark_time"] = _ns_to_ts(self.cutoff_ns)
            else:
                row = self._outcome_one(int(ns), sign, atr_map.get(i, float("nan")), pol, cost, sma_arr)
            rows.append(row)
        frame = pd.DataFrame(rows, index=original_index)
        return frame


def replay(frame: pd.DataFrame, decisions: Any, side: Any, atr: Any, policy: Any, costs: Any = None) -> pd.DataFrame:
    """Public independent replay API.

    decisions may be 4h decision/entry boundary times or signal candle open times
    (15m before the boundary). policy/costs accept either mappings or objects with
    the nominal contract attributes.
    """
    market = MarketData(frame)
    return market.replay(decisions, side, atr, policy, costs)


# ---------------------------------------------------------------------------
# Audit collection and comparison helpers
# ---------------------------------------------------------------------------

class Audit:
    def __init__(self) -> None:
        self.errors: list[dict[str, Any]] = []
        self.warnings: list[dict[str, Any]] = []
        self.error_count = 0
        self.warning_count = 0
        self.max_numeric_error = 0.0
        self.checks: dict[str, Any] = {}

    def error(self, category: str, message: str, **details: Any) -> None:
        self.error_count += 1
        if len(self.errors) < MAX_STORED_ERRORS:
            entry = {"category": category, "message": message}
            if details:
                entry["details"] = details
            self.errors.append(entry)

    def warning(self, category: str, message: str, **details: Any) -> None:
        self.warning_count += 1
        if len(self.warnings) < MAX_STORED_ERRORS:
            entry = {"category": category, "message": message}
            if details:
                entry["details"] = details
            self.warnings.append(entry)

    def check_registered(self, name: str, checked: int, categories: list[str] | None = None) -> None:
        self.checks[name] = {"checked": int(checked), "status": "recorded"}

    def compare_number(
        self,
        observed: Any,
        expected: Any,
        label: str,
        context: dict[str, Any] | None = None,
        *,
        rtol: float = 1e-7,
        atol: float = 1e-9,
        category: str = "numeric_mismatch",
        allow_expected_nan: bool = True,
    ) -> bool:
        obs_na = _is_nan(observed)
        exp_na = _is_nan(expected)
        if exp_na:
            if not obs_na and not allow_expected_nan:
                self.error(category, f"{label}: expected NaN, got {observed}", **(context or {}))
                return False
            if not obs_na:
                self.error(category, f"{label}: expected NaN, got {observed}", **(context or {}))
                return False
            return True
        if obs_na:
            self.error(category, f"{label}: expected {expected}, got NaN/null", **(context or {}))
            return False
        try:
            obs_f, exp_f = float(observed), float(expected)
        except (TypeError, ValueError):
            self.error(category, f"{label}: non-numeric observed {observed!r} expected {expected!r}", **(context or {}))
            return False
        if math.isnan(exp_f):
            if not math.isnan(obs_f):
                self.error(category, f"{label}: expected NaN, got {obs_f}", **(context or {}))
                return False
            return True
        if math.isnan(obs_f):
            self.error(category, f"{label}: expected {exp_f}, got NaN", **(context or {}))
            return False
        if not math.isfinite(obs_f) or not math.isfinite(exp_f):
            self.error(category, f"{label}: non-finite observed or expected value", **(context or {}))
            return False
        diff = abs(obs_f - exp_f)
        self.max_numeric_error = max(self.max_numeric_error, diff)
        tol = max(atol, rtol * max(abs(obs_f), abs(exp_f)))
        if diff > tol:
            self.error(
                category,
                f"{label}: observed {obs_f:.12g} differs from expected {exp_f:.12g} by {diff:.3g} > {tol:.3g}",
                **(context or {}),
            )
            return False
        return True

    def compare_time(
        self,
        observed: Any,
        expected: Any,
        label: str,
        context: dict[str, Any] | None = None,
        *,
        category: str = "time_mismatch",
    ) -> bool:
        obs = _parse_time_scalar(observed, label) if not isinstance(observed, pd.Timestamp) else observed
        exp = expected if isinstance(expected, pd.Timestamp) else _parse_time_scalar(expected, label)
        if obs is pd.NaT and exp is pd.NaT:
            return True
        if obs is pd.NaT or exp is pd.NaT:
            self.error(category, f"{label}: observed {obs} != expected {exp}", **(context or {}))
            return False
        if obs != exp:
            self.error(category, f"{label}: observed {obs} != expected {exp}", **(context or {}))
            return False
        return True

    def report(self, extra: dict[str, Any]) -> dict[str, Any]:
        status = "passed" if self.error_count == 0 else "failed"
        body: dict[str, Any] = {
            "status": status,
            "error_count": int(self.error_count),
            "warning_count": int(self.warning_count),
            "errors_suppressed": int(max(0, self.error_count - len(self.errors))),
            "errors": self.errors,
            "warnings": self.warnings,
            "max_numeric_error": float(self.max_numeric_error),
            "checks": self.checks,
        }
        body.update(extra)
        return body


def _truthy(value: Any) -> bool:
    if value is None or _is_nan(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, (float, np.floating)):
        return bool(float(value) != 0.0)
    text = str(value).strip().lower()
    return text in ("true", "1", "yes", "y", "t")


def _reason_family(value: Any) -> str | None:
    if value is None or _is_nan(value):
        return None
    text = _norm(value)
    if not text or text == "none":
        return None
    if text in {"hardstop", "stop", "initialstop", "hardstopatr"}:
        return "hard_stop"
    if text in {"breakeven", "be", "breakevenstop", "breakevenatr"}:
        return "breakeven"
    if text in {"ma", "maclose", "structure", "structureinvalidity", "ma48", "ma144", "smacross", "reverse"}:
        return "ma"
    if text in {"stagnation", "stagnate"}:
        return "stagnation"
    if text in {"maxholdingbars", "maxholding", "time", "timeexit", "timeout", "holdingcap", "cap", "maxbars"}:
        return "max_holding_bars"
    return text


def _reason_families(value: Any) -> set[str]:
    if value is None or _is_nan(value):
        return set()
    if isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        text = str(value)
        if text.strip() == "":
            return set()
        items = text.replace(",", "|").split("|")
    out = set()
    for item in items:
        family = _reason_family(item)
        if family:
            out.add(family)
    return out


def _canonical_status(value: Any) -> str | None:
    if value is None or _is_nan(value):
        return None
    text = _norm(value)
    if text == "closed":
        return "closed"
    if text in {"rightcensored", "censored", "open", "unresolved", "noexit", "rightcensor"}:
        return "right_censored"
    if text in {"unfilled", "noentry", "noentrysession", "missingentry"}:
        return "unfilled"
    return text


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".feather", ".arrow"):
        return pd.read_feather(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    try:
        return pd.read_feather(path)
    except Exception:
        return pd.read_csv(path)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _safe_json(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, pd.DatetimeIndex)):
        if pd.isna(value):
            return None
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if math.isnan(float(value)):
            return None
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _load_results(folder: Path, audit: Audit) -> dict[str, Any] | None:
    path = folder / "results.json"
    if not path.is_file():
        audit.error("missing_results", f"Missing {path}")
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        audit.error("invalid_results", f"Cannot parse results.json: {exc}")
        return None
    if not isinstance(result, dict):
        audit.error("invalid_results", "results.json root is not a JSON object")
        return None
    return result


def _resolve_data_path(
    folder: Path, result: dict[str, Any] | None, data_override: Path | None, audit: Audit
) -> Path | None:
    def candidate_from_value(value: Any) -> Path | None:
        if not isinstance(value, str) or not value:
            return None
        path = Path(value)
        if not path.is_absolute():
            for base in (folder, folder.parent, Path.cwd()):
                possible = (base / path).resolve()
                if possible.is_file():
                    return possible
        resolved = path.resolve()
        if resolved.is_file():
            return resolved
        return None

    if data_override is not None:
        path = data_override
        if path.is_dir():
            for name in ("trades.feather", "input.feather", "trades.csv", "input.csv"):
                if (path / name).is_file():
                    return (path / name).resolve()
        if path.is_file():
            return path.resolve()
        audit.error("missing_data", f"--data path does not exist: {path}")
        return None

    candidates: list[Path] = []
    if result is not None:
        data_meta = result.get("data")
        if isinstance(data_meta, dict):
            for key in ("path", "file", "data_path", "source"):
                found = candidate_from_value(data_meta.get(key))
                if found:
                    candidates.append(found)
        elif isinstance(data_meta, str):
            found = candidate_from_value(data_meta)
            if found:
                candidates.append(found)
        cfg = result.get("config") if isinstance(result.get("config"), dict) else {}
        for container in (cfg, result):
            for key in ("data", "data_path", "input", "input_path", "trades", "trades_file", "raw_input"):
                found = candidate_from_value(container.get(key))
                if found:
                    candidates.append(found)
        for key in ("input_sha256", "inputs", "input_files"):
            block = result.get(key)
            if isinstance(block, dict):
                for path_text in block:
                    found = candidate_from_value(path_text)
                    if found:
                        candidates.append(found)
            elif isinstance(block, list):
                for item in block:
                    found = candidate_from_value(item)
                    if found:
                        candidates.append(found)
    manifest = folder / "inputs" / "data-manifest.json"
    if manifest.is_file():
        try:
            manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
            trades_meta = manifest_data.get("files", {}).get("trades", {})
            file_name = trades_meta.get("file")
            if isinstance(file_name, str):
                p = folder / "inputs" / file_name
                if p.is_file():
                    candidates.append(p.resolve())
        except Exception:
            pass
    for p in (folder / "inputs" / "trades.feather", folder / "inputs" / "input.feather", folder / "trades.feather"):
        if p.is_file():
            candidates.append(p.resolve())
    if not candidates:
        inputs_dir = folder / "inputs"
        if inputs_dir.is_dir():
            for p in sorted(inputs_dir.glob("*.feather")):
                if "mark" not in p.name.lower() and "fund" not in p.name.lower():
                    candidates.append(p.resolve())
    if not candidates:
        audit.error("data_not_found", "Cannot locate raw 15m OHLCV input from results data metadata/config")
        return None
    # Prefer trade/input names over marks/funding.
    def rank(path: Path) -> tuple[int, int, str]:
        name = path.name.lower()
        score = 0
        if "trade" in name or "input" in name:
            score -= 10
        if "mark" in name or "fund" in name:
            score += 10
        return score, 0, str(path)
    candidates = sorted(set(candidates), key=rank)
    return candidates[0]


# ---------------------------------------------------------------------------
# Config, folds, metadata and schema loading
# ---------------------------------------------------------------------------

def _parse_folds(result: dict[str, Any], cfg: dict[str, Any], audit: Audit) -> list[dict[str, Any]]:
    raw = result.get("folds")
    folds: list[dict[str, Any]] = []
    if isinstance(raw, list) and raw:
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                audit.error("invalid_folds", f"Fold entry {idx} is not an object")
                continue
            try:
                folds.append(
                    {
                        "fold_index": int(item.get("fold_index", idx)),
                        "val_start": _to_utc(item["val_start"]),
                        "val_end": _to_utc(item["val_end"]),
                    }
                )
            except Exception as exc:
                audit.error("invalid_folds", f"Invalid fold {idx}: {exc}")
    if not folds:
        start = cfg.get("fit_start")
        validation_end = cfg.get("validation_end")
        if start is not None and validation_end is not None:
            start_ts, end_ts = _to_utc(start), _to_utc(validation_end)
            boundaries = pd.date_range(start_ts, end_ts, freq="QS").union(pd.DatetimeIndex([start_ts, end_ts])).sort_values()
            for idx, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                folds.append({"fold_index": idx, "val_start": a.tz_convert("UTC"), "val_end": b.tz_convert("UTC")})
        else:
            audit.error("missing_folds", "No folds found in results.json and config lacks fit_start/validation_end")
    folds.sort(key=lambda f: f["fold_index"])
    if folds:
        for idx, fold in enumerate(folds):
            if fold["fold_index"] != idx:
                audit.error("folds_index", f"Fold indices are not contiguous: expected {idx}, got {fold['fold_index']}")
            if fold["val_end"] <= fold["val_start"]:
                audit.error("folds_range", f"Fold {fold['fold_index']} has non-positive range")
            if idx > 0 and fold["val_start"] != folds[idx - 1]["val_end"]:
                audit.error("folds_gap", f"Fold {fold['fold_index']} val_start does not equal previous val_end")
    return folds


def _load_study_config(result: dict[str, Any], audit: Audit) -> dict[str, Any]:
    cfg_raw = result.get("config")
    if not isinstance(cfg_raw, dict):
        audit.error("missing_config", "results.json has no config object")
        cfg_raw = {}
    cfg: dict[str, Any] = dict(cfg_raw)
    # Timestamps
    data_meta = result.get("data") if isinstance(result.get("data"), dict) else {}
    start = cfg.get("start_inclusive") or result.get("data_start") or data_meta.get("start_inclusive")
    end = cfg.get("end_exclusive") or result.get("end_exclusive") or data_meta.get("end_exclusive")
    fit_start = cfg.get("fit_start")
    followup = cfg.get("followup_days", result.get("followup_days"))
    validation_end = result.get("validation_end")
    if validation_end is None and end is not None and followup is not None:
        validation_end = _to_utc(end) - pd.Timedelta(days=int(followup))
    for key, value in (("start_inclusive", start), ("end_exclusive", end), ("fit_start", fit_start), ("validation_end", validation_end)):
        if value is not None:
            cfg[key] = _to_utc(value)
    if followup is not None:
        cfg["followup_days"] = int(followup)
    costs = _normalize_costs(cfg.get("costs") if cfg.get("costs") is not None else result.get("costs"))
    cfg["normalized_costs"] = costs
    raw_policies = cfg.get("policies")
    if not isinstance(raw_policies, dict):
        raw_policies = {}
        if isinstance(result.get("policies_raw"), dict):
            raw_policies = result["policies_raw"]
    effective = result.get("effective_policies")
    if not isinstance(effective, dict):
        effective = {}
    names = list(dict.fromkeys([*raw_policies.keys(), *effective.keys()]))
    policies: dict[str, dict[str, Any]] = {}
    for name in names:
        policies[str(name)] = _normalize_policy(raw_policies.get(name), effective.get(name), str(name))
    cfg["normalized_policies"] = policies
    model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else (result.get("model") if isinstance(result.get("model"), dict) else {})
    cfg["model_cfg"] = model_cfg
    # Identify primary hard_stop_ma48 model policy by name or semantic signature.
    model_policy = model_cfg.get("policy") if isinstance(model_cfg, dict) else None
    if model_policy not in policies:
        for name, pol in policies.items():
            if (
                pol["ma"] == 48
                and pol["hard_stop"] is True
                and pol["breakeven_r"] is None
                and pol["stagnation_bars"] is None
                and pol["max_holding_bars"] is None
            ):
                model_policy = name
                break
    cfg["model_policy"] = model_policy
    cfg["model_enabled"] = bool(model_cfg.get("enabled", True)) if isinstance(model_cfg, dict) else True
    threshold = model_cfg.get("prediction_threshold", 0.0) if isinstance(model_cfg, dict) else 0.0
    try:
        cfg["prediction_threshold"] = float(threshold)
    except Exception:
        cfg["prediction_threshold"] = 0.0
    min_fit = model_cfg.get("min_fit_samples", 30) if isinstance(model_cfg, dict) else 30
    try:
        cfg["min_fit_samples"] = int(min_fit)
    except Exception:
        cfg["min_fit_samples"] = 30
    cfg["seed"] = int(cfg.get("seed", 20261220)) if isinstance(cfg.get("seed", 20261220), (int, float)) else 20261220
    cfg["folds"] = _parse_folds(result, cfg, audit)

    # Preregistration/config integrity checks.
    if "start_inclusive" in cfg and cfg["start_inclusive"] != _to_utc("2022-01-01T00:00:00Z"):
        audit.error("config_mismatch", f"start_inclusive {cfg['start_inclusive']} differs from preregistered 2022-01-01T00:00:00Z")
    if "end_exclusive" in cfg and cfg["end_exclusive"] != _to_utc("2026-12-20T16:00:00Z"):
        audit.error("config_mismatch", f"end_exclusive {cfg['end_exclusive']} differs from preregistered 2026-12-20T16:00:00Z")
    if "fit_start" in cfg and cfg["fit_start"] != _to_utc("2023-01-01T00:00:00Z"):
        audit.error("config_mismatch", f"fit_start {cfg['fit_start']} differs from preregistered 2023-01-01T00:00:00Z")
    if "followup_days" in cfg and cfg["followup_days"] != 14:
        audit.error("config_mismatch", f"followup_days {cfg['followup_days']} differs from preregistered 14")
    if cfg_raw.get("crossing") not in (None, "price_ma144"):
        audit.error("config_mismatch", f"crossing {cfg_raw.get('crossing')!r} is not price_ma144")
    if abs(costs["taker_fee"] - EXPECTED_COSTS[0]) > 1e-12:
        audit.error("config_mismatch", f"taker_fee {costs['taker_fee']} differs from {EXPECTED_COSTS[0]}")
    if abs(costs["slippage"] - EXPECTED_COSTS[1]) > 1e-12:
        audit.error("config_mismatch", f"slippage {costs['slippage']} differs from {EXPECTED_COSTS[1]}")
    if cfg["model_policy"] is None:
        audit.error("config_mismatch", "No hard_stop_ma48 model policy could be identified")
    elif model_cfg.get("policy") not in (None, cfg["model_policy"]):
        audit.error("config_mismatch", f"model.policy {model_cfg.get('policy')!r} not found in policies")
    if cfg.get("min_fit_samples", 30) < 30:
        audit.error("config_mismatch", f"min_fit_samples {cfg['min_fit_samples']} < preregistered 30")
    if abs(cfg.get("prediction_threshold", 0.0)) > 1e-15:
        audit.error("config_mismatch", f"prediction_threshold {cfg['prediction_threshold']} is not 0.0")
    if isinstance(model_cfg, dict) and model_cfg.get("fit_window") not in (None, "full"):
        audit.error("config_mismatch", f"fit_window {model_cfg.get('fit_window')!r} is not full")
    if cfg.get("seed") != 20261220:
        audit.error("config_mismatch", f"seed {cfg.get('seed')} differs from preregistered 20261220")
    resources = cfg.get("resources") or result.get("config", {}).get("resources")
    if isinstance(resources, dict) and resources.get("threads") not in (None, 2):
        audit.error("config_mismatch", f"resources.threads {resources.get('threads')} is not 2")
    xgb = model_cfg.get("xgb") if isinstance(model_cfg, dict) else None
    if isinstance(xgb, dict):
        expected_xgb = {
            "n_estimators": 90,
            "max_depth": 2,
            "learning_rate": 0.05,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 5,
        }
        for key, value in expected_xgb.items():
            if key in xgb and not math.isclose(float(xgb[key]), float(value), rel_tol=1e-12, abs_tol=1e-12):
                audit.error("config_mismatch", f"model.xgb.{key}={xgb[key]} differs from preregistered {value}")
    # Six preregistered arm signatures (atr/cap defaults included).
    expected_signatures = {
        (48, False, 1.5, 0.025, None, None, None, None),
        (48, True, 1.5, 0.025, None, None, None, None),
        (48, True, 1.5, 0.025, 1.5, None, None, None),
        (48, True, 1.5, 0.025, None, 6, 1.0, None),
        (144, True, 1.5, 0.025, None, None, None, None),
        (48, True, 1.5, 0.025, None, None, None, 18),
    }
    actual_signatures = set()
    for _, pol in policies.items():
        if pol.get("_unsupported_structure_lookback"):
            audit.error("policy_mismatch", "Policy uses lookback structure exit instead of preregistered MA144 opposite-side exit")
        actual_signatures.add(
            (
                int(pol["ma"]),
                bool(pol["hard_stop"]),
                float(pol["atr_multiple"]),
                float(pol["stop_cap"]),
                None if pol["breakeven_r"] is None else float(pol["breakeven_r"]),
                None if pol["stagnation_bars"] is None else int(pol["stagnation_bars"]),
                None if pol["min_move_pct"] is None else float(pol["min_move_pct"]),
                None if pol["max_holding_bars"] is None else int(pol["max_holding_bars"]),
            )
        )
    missing_signatures = expected_signatures - actual_signatures
    extra_signatures = actual_signatures - expected_signatures
    if missing_signatures:
        audit.error("policy_mismatch", f"Missing preregistered rule arms: {sorted(missing_signatures, key=str)}")
    if extra_signatures:
        audit.error("policy_mismatch", f"Unexpected policy configurations: {sorted(extra_signatures, key=str)}")
    if len(policies) != 6:
        audit.error("policy_mismatch", f"Expected 6 rule policies, found {len(policies)}")
    return cfg


def _fold_array(market: MarketData, folds: list[dict[str, Any]]) -> np.ndarray:
    out = np.full(market.m, -1, dtype=np.int64)
    decision_ns = market.decision_ns
    for fold in folds:
        lo = int(fold["val_start"].as_unit("ns").value)
        hi = int(fold["val_end"].as_unit("ns").value)
        mask = (decision_ns >= lo) & (decision_ns < hi)
        out[mask] = int(fold["fold_index"])
    return out


def _period_array(market: MarketData, cfg: dict[str, Any]) -> np.ndarray:
    decision_ns = market.decision_ns
    fit_start_ns = int(cfg["fit_start"].as_unit("ns").value) if "fit_start" in cfg else None
    validation_end_ns = int(cfg["validation_end"].as_unit("ns").value) if "validation_end" in cfg else None
    end_ns = int(cfg["end_exclusive"].as_unit("ns").value) if "end_exclusive" in cfg else int(decision_ns[-1])
    period = np.full(market.m, "outside", dtype=object)
    if fit_start_ns is not None:
        period[decision_ns < fit_start_ns] = "warmup"
    if validation_end_ns is not None:
        lo = fit_start_ns if fit_start_ns is not None else -10 ** 18
        period[(decision_ns >= lo) & (decision_ns < validation_end_ns)] = "validation"
        period[(decision_ns >= validation_end_ns) & (decision_ns < end_ns)] = "followup"
    period[decision_ns == end_ns] = "cutoff"
    return period


def _expected_rule_table(
    market: MarketData,
    side: str,
    folds: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    fold_arr = _fold_array(market, folds)
    period_arr = _period_array(market, cfg)
    js = np.flatnonzero(market.rule_masks[side])
    decision_ns = market.decision_ns[js].astype(np.int64)
    feature_values = {
        name: market.features[name][js] for name in market.feature_cols
    }
    return {
        "js": js,
        "decision_ns": decision_ns,
        "key_set": {int(ns) for ns in decision_ns},
        "signal_index": js,
        "fold": fold_arr[js],
        "period": period_arr[js],
        "phase": market.phase[js],
        "age_hours": market.sides[side]["age_hours"][js],
        "age_bucket": market.sides[side]["age_bucket"][js],
        "leg": market.sides[side]["leg"][js],
        "atr_4h": market.atr14[js],
        "features": feature_values,
    }


def _expected_validation_candidates(
    market: MarketData,
    side: str,
    folds: list[dict[str, Any]],
) -> dict[str, Any]:
    fold_arr = _fold_array(market, folds)
    validation_mask = market.tradable & (fold_arr >= 0)
    cand_mask = validation_mask & market.sides[side]["eligible"]
    js = np.flatnonzero(cand_mask)
    return {
        "js": js,
        "decision_ns": market.decision_ns[js].astype(np.int64),
        "key_set": {int(ns) for ns in market.decision_ns[js].astype(np.int64)},
        "fold": fold_arr[js],
        "phase": market.phase[js],
        "age_bucket": market.sides[side]["age_bucket"][js],
        "age_hours": market.sides[side]["age_hours"][js],
        "leg": market.sides[side]["leg"][js],
    }


def _schema_check_outcome_df(
    df: pd.DataFrame,
    name: str,
    colmap: dict[str, str],
    audit: Audit,
    *,
    require_policy: bool = True,
    require_side: bool = True,
) -> None:
    def require(label: str, aliases: tuple[str, ...]) -> None:
        if _find_col(colmap, aliases) is None:
            audit.error("schema_missing", f"{name} missing column {label} (aliases {aliases})")

    if require_policy:
        require("policy", ("policy", "arm", "rule_policy"))
    if require_side:
        require("side", ("side", "direction"))
    require("status", ("status",))
    require("decision_time", ("decision_time", "decision_ns", "entry_time"))
    require("exit_time", ("exit_time", "exit_ns"))
    require("label_available_time", ("label_available_time", "label_time"))
    require("entry fill price", ("entry_fill_price", "entry_fill", "entry_price", "fill_entry_price"))
    require("entry raw price", ("entry_raw_price", "entry_raw", "raw_entry_price", "entry_signal_price"))
    require("exit fill price", ("exit_fill_price", "exit_fill", "exit_price", "fill_exit_price"))
    require("exit raw price", ("exit_raw_price", "exit_raw", "raw_exit_price", "exit_signal_price"))
    require("initial_risk_price", ("initial_risk_price", "risk_price", "initial_risk", "stop_distance_price"))
    require(
        "initial_risk_return/fraction",
        ("initial_risk_return", "initial_risk_fraction", "risk_return", "initial_risk_pct", "risk_pct"),
    )
    require("net return", ("exit_net_return", "net_return", "net_return_after_costs"))
    require("r_multiple/r_return", ("r_multiple", "r_return", "risk_multiple", "r_multiple_net", "r"))
    require("mae_return", ("mae_return", "mae_fraction", "adverse_excursion_return", "mae"))
    require("mfe_return", ("mfe_return", "mfe_fraction", "favorable_excursion_return", "mfe"))
    require("observed_holding_hours", ("observed_holding_hours", "holding_observed_hours"))
    require("gap_stop", ("gap_stop",))


def _price_columns(colmap: dict[str, str], base: str) -> tuple[str | None, str | None]:
    if base == "entry":
        raw_aliases = ("entry_raw_price", "entry_raw", "raw_entry_price", "entry_signal_price")
        fill_aliases = ("entry_fill_price", "entry_fill", "fill_entry_price")
        plain = ("entry_price",)
    else:
        raw_aliases = ("exit_raw_price", "exit_raw", "raw_exit_price", "exit_signal_price")
        fill_aliases = ("exit_fill_price", "exit_fill", "fill_exit_price")
        plain = ("exit_price",)
    raw_col = _find_col(colmap, raw_aliases)
    fill_col = _find_col(colmap, fill_aliases)
    plain_col = _find_col(colmap, plain)
    if raw_col is not None:
        if fill_col is None:
            fill_col = plain_col
    elif fill_col is not None:
        # Old-style layout: plain price is raw and explicit fill carries the fill.
        raw_col = plain_col
    else:
        fill_col = plain_col
    return raw_col, fill_col


def _column_values_for(df: pd.DataFrame, col: str | None) -> pd.Series | None:
    if col is None:
        return None
    return df[col]


# ---------------------------------------------------------------------------
# Outcome comparison and feature-table audit
# ---------------------------------------------------------------------------

def _actual_cols(colmap: dict[str, str], aliases: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for alias in aliases:
        key = _norm(alias)
        if key in colmap:
            col = colmap[key]
            if col not in out:
                out.append(col)
    return out


def _number_matches(observed: Any, expected: Any, rtol: float = 1e-7, atol: float = 1e-9) -> bool:
    if _is_nan(expected):
        return _is_nan(observed)
    if _is_nan(observed):
        return False
    try:
        observed, expected = float(observed), float(expected)
        if not math.isfinite(observed) or not math.isfinite(expected):
            return False
        diff = abs(observed - expected)
    except Exception:
        return False
    return diff <= max(atol, rtol * max(abs(float(observed)), abs(float(expected))))


def _compare_outcome(
    row: dict[str, Any],
    colmap: dict[str, str],
    exp: dict[str, Any],
    audit: Audit,
    context: dict[str, Any],
    policy: dict[str, Any],
) -> None:
    def cell(aliases: tuple[str, ...]) -> tuple[Any, str | None]:
        col = _find_col(colmap, aliases)
        if col is None:
            return None, None
        return row.get(col), col

    status_col = _find_col(colmap, ("status",))
    obs_status_raw = row.get(status_col) if status_col else None
    obs_status = _canonical_status(obs_status_raw)
    exp_status = exp["status"]
    if obs_status != exp_status:
        audit.error(
            "status_mismatch",
            f"status observed {obs_status_raw!r} != expected {exp_status!r}",
            **context,
        )

    for aliases, exp_key, label in (
        (("decision_time", "decision_ns"), "decision_time", "decision_time"),
        (("label_available_time", "label_time"), "label_available_time", "label_available_time"),
        (("exit_time", "exit_ns"), "exit_time", "exit_time"),
    ):
        col = _find_col(colmap, aliases)
        if col is not None:
            observed_ts = _parse_time_scalar(row.get(col), col)
            audit.compare_time(observed_ts, exp[exp_key], label, context)

    entry_time_col = _find_col(colmap, ("entry_time", "entry_ns"))
    if entry_time_col is not None:
        observed_entry = _parse_time_scalar(row.get(entry_time_col), entry_time_col)
        if exp_status == "unfilled":
            # Unfilled rows may leave entry_time null or echo the decision time.
            if observed_entry is not pd.NaT and observed_entry != exp["decision_time"]:
                audit.error(
                    "unfilled_mismatch",
                    f"unfilled entry_time {observed_entry} is neither NaT nor decision_time {exp['decision_time']}",
                    **context,
                )
        else:
            audit.compare_time(observed_entry, exp["entry_time"], "entry_time", context)

    entry_raw_col, entry_fill_col = _price_columns(colmap, "entry")
    exit_raw_col, exit_fill_col = _price_columns(colmap, "exit")

    def compare_price_columns() -> None:
        if entry_raw_col is not None:
            audit.compare_number(row.get(entry_raw_col), exp["entry_raw_price"], f"entry_raw_price[{entry_raw_col}]", context)
        if entry_fill_col is not None and entry_fill_col != entry_raw_col:
            audit.compare_number(row.get(entry_fill_col), exp["entry_price"], f"entry_price(fill)[{entry_fill_col}]", context)
        if exit_raw_col is not None:
            audit.compare_number(row.get(exit_raw_col), exp["exit_raw_price"], f"exit_raw_price[{exit_raw_col}]", context)
        if exit_fill_col is not None and exit_fill_col != exit_raw_col:
            audit.compare_number(row.get(exit_fill_col), exp["exit_price"], f"exit_price(fill)[{exit_fill_col}]", context)

    # Entry and initial risk fields are present even for censored closed paths; unfilled are blank.
    risk_cols = _actual_cols(colmap, ("initial_risk_price", "risk_price", "initial_risk", "stop_distance_price"))
    risk_ret_cols = _actual_cols(
        colmap,
        ("initial_risk_return", "initial_risk_fraction", "risk_return", "initial_risk_pct", "risk_pct"),
    )
    net_cols = _actual_cols(colmap, ("exit_net_return", "net_return", "net_return_after_costs"))
    r_cols = _actual_cols(colmap, ("r_multiple", "r_return", "risk_multiple", "r_multiple_net", "r"))
    hold_cols = _actual_cols(colmap, ("holding_hours", "holding_time_hours", "hours"))
    observed_cols = _actual_cols(colmap, ("observed_holding_hours", "holding_observed_hours"))
    mae_cols = _actual_cols(colmap, ("mae_return", "mae_fraction", "adverse_excursion_return", "mae"))
    mfe_cols = _actual_cols(colmap, ("mfe_return", "mfe_fraction", "favorable_excursion_return", "mfe"))
    mae_pct_cols = _actual_cols(colmap, ("mae_pct",))
    mfe_pct_cols = _actual_cols(colmap, ("mfe_pct",))
    mae_r_cols = _actual_cols(colmap, ("mae_r",))
    mfe_r_cols = _actual_cols(colmap, ("mfe_r",))
    reason_col = _find_col(colmap, ("exit_reason", "primary_exit_reason", "reason"))
    reasons_col = _find_col(colmap, ("exit_reasons",))
    gap_col = _find_col(colmap, ("gap_stop",))
    armed_col = _find_col(colmap, ("breakeven_armed",))
    amb_col = _find_col(colmap, ("ambiguous_bars",))
    initial_stop_col = _find_col(colmap, ("initial_stop_price", "hard_stop_price"))

    compare_price_columns()

    if exp_status == "unfilled":
        for col in risk_cols:
            audit.compare_number(row.get(col), exp["initial_risk_price"], f"initial_risk_price[{col}]", context)
        for col in risk_ret_cols:
            audit.compare_number(row.get(col), exp["initial_risk_return"], f"initial_risk_return[{col}]", context)
        for col in net_cols:
            audit.compare_number(row.get(col), exp["net_return"], f"net_return[{col}]", context)
        for col in r_cols:
            audit.compare_number(row.get(col), exp["r_return"], f"r_return[{col}]", context)
        for col in hold_cols + observed_cols:
            audit.compare_number(row.get(col), np.nan, f"holding[{col}]", context)
        for col in mae_cols:
            audit.compare_number(row.get(col), np.nan, f"mae[{col}]", context)
        for col in mfe_cols:
            audit.compare_number(row.get(col), np.nan, f"mfe[{col}]", context)
        for col in mae_pct_cols + mae_r_cols + mfe_pct_cols + mfe_r_cols:
            audit.compare_number(row.get(col), np.nan, f"excursion_derived[{col}]", context)
        if reason_col is not None and _reason_families(row.get(reason_col)):
            audit.error("unfilled_mismatch", "unfilled row has non-empty exit_reason", **context)
        if reasons_col is not None and _reason_families(row.get(reasons_col)):
            audit.error("unfilled_mismatch", "unfilled row has non-empty exit_reasons", **context)
        if gap_col is not None and _truthy(row.get(gap_col)):
            audit.error("unfilled_mismatch", "unfilled row has gap_stop=True", **context)
        if armed_col is not None and _truthy(row.get(armed_col)):
            audit.error("unfilled_mismatch", "unfilled row has breakeven_armed=True", **context)
        return

    for col in risk_cols:
        audit.compare_number(row.get(col), exp["initial_risk_price"], f"initial_risk_price[{col}]", context)
    for col in risk_ret_cols:
        audit.compare_number(row.get(col), exp["initial_risk_return"], f"initial_risk_return[{col}]", context)
    for col in flatten_columns((net_cols,)):
        audit.compare_number(row.get(col), exp["net_return"], f"net_return[{col}]", context)
    for col in r_cols:
        audit.compare_number(row.get(col), exp["r_return"], f"r_return[{col}]", context)
    for col in observed_cols:
        audit.compare_number(row.get(col), exp["observed_holding_hours"], f"observed_holding_hours[{col}]", context)

    if exp_status == "closed":
        for col in hold_cols:
            audit.compare_number(row.get(col), exp["holding_hours"], f"holding_hours[{col}]", context)
        for col in mae_cols + mfe_cols:
            is_mae = col in mae_cols
            observed = row.get(col)
            raw_expected = exp["_mae_raw_return"] if is_mae else exp["_mfe_raw_return"]
            fill_expected = exp["_mae_fill_return"] if is_mae else exp["_mfe_fill_return"]
            label = ("mae" if is_mae else "mfe") + f"_return[{col}]"
            if _number_matches(observed, raw_expected):
                chosen = raw_expected
            elif _number_matches(observed, fill_expected):
                chosen = fill_expected
            else:
                audit.error(
                    "excursion_mismatch",
                    f"{label}: observed {observed} matches neither raw-anchor {raw_expected} nor fill-anchor {fill_expected}",
                    **context,
                )
                chosen = raw_expected
            # Record max numeric error against the chosen anchor.
            if not _is_nan(observed) and not _is_nan(chosen):
                audit.max_numeric_error = max(audit.max_numeric_error, abs(float(observed) - float(chosen)))
            if is_mae:
                mae_chosen = chosen
                mfe_chosen = None
            else:
                mfe_chosen = chosen
        # Derived excursion columns use the chosen anchor of their respective return.
        # Recompute chosen values cleanly (loop above only retained last mae/mfe).
        mae_chosen = exp["_mae_raw_return"]
        for col in mae_cols:
            observed = row.get(col)
            if _number_matches(observed, exp["_mae_fill_return"]) and not _number_matches(observed, exp["_mae_raw_return"]):
                mae_chosen = exp["_mae_fill_return"]
        mfe_chosen = exp["_mfe_raw_return"]
        for col in mfe_cols:
            observed = row.get(col)
            if _number_matches(observed, exp["_mfe_fill_return"]) and not _number_matches(observed, exp["_mfe_raw_return"]):
                mfe_chosen = exp["_mfe_fill_return"]
        risk_ret = exp["initial_risk_return"]
        for col in mae_pct_cols:
            audit.compare_number(row.get(col), mae_chosen * 100.0, f"mae_pct[{col}]", context)
        for col in mfe_pct_cols:
            audit.compare_number(row.get(col), mfe_chosen * 100.0, f"mfe_pct[{col}]", context)
        for col in mae_r_cols:
            expected_r = mae_chosen / risk_ret if math.isfinite(risk_ret) and risk_ret > 0 else np.nan
            audit.compare_number(row.get(col), expected_r, f"mae_r[{col}]", context)
        for col in mfe_r_cols:
            expected_r = mfe_chosen / risk_ret if math.isfinite(risk_ret) and risk_ret > 0 else np.nan
            audit.compare_number(row.get(col), expected_r, f"mfe_r[{col}]", context)
    else:
        # right_censored: unresolved exit, no invented exit fields.
        for col in hold_cols:
            observed = row.get(col)
            if not _is_nan(observed):
                allowed_obs = exp["observed_holding_hours"]
                if not _number_matches(observed, allowed_obs):
                    audit.error(
                        "censored_mismatch",
                        f"holding_hours[{col}]={observed} neither NaN nor observed {allowed_obs}",
                        **context,
                    )
        for col in mae_cols + mfe_cols:
            is_mae = col in mae_cols
            observed = row.get(col)
            raw_expected = exp["_mae_raw_return"] if is_mae else exp["_mfe_raw_return"]
            fill_expected = exp["_mae_fill_return"] if is_mae else exp["_mfe_fill_return"]
            if not (_number_matches(observed, raw_expected) or _number_matches(observed, fill_expected)):
                audit.error(
                    "excursion_mismatch",
                    (f"{'mae' if is_mae else 'mfe'}_return[{col}]={observed} matches neither "
                     f"raw {raw_expected} nor fill {fill_expected}"),
                    **context,
                )
        mae_chosen = exp["_mae_raw_return"]
        mfe_chosen = exp["_mfe_raw_return"]
        for col in mae_cols:
            obs = row.get(col)
            if _number_matches(obs, exp["_mae_fill_return"]) and not _number_matches(obs, exp["_mae_raw_return"]):
                mae_chosen = exp["_mae_fill_return"]
        for col in mfe_cols:
            obs = row.get(col)
            if _number_matches(obs, exp["_mfe_fill_return"]) and not _number_matches(obs, exp["_mfe_raw_return"]):
                mfe_chosen = exp["_mfe_fill_return"]
        risk_ret = exp["initial_risk_return"]
        for col in mae_pct_cols:
            audit.compare_number(row.get(col), mae_chosen * 100.0, f"mae_pct[{col}]", context)
        for col in mfe_pct_cols:
            audit.compare_number(row.get(col), mfe_chosen * 100.0, f"mfe_pct[{col}]", context)
        for col in mae_r_cols:
            expected_r = mae_chosen / risk_ret if math.isfinite(risk_ret) and risk_ret > 0 else np.nan
            audit.compare_number(row.get(col), expected_r, f"mae_r[{col}]", context)
        for col in mfe_r_cols:
            expected_r = mfe_chosen / risk_ret if math.isfinite(risk_ret) and risk_ret > 0 else np.nan
            audit.compare_number(row.get(col), expected_r, f"mfe_r[{col}]", context)
        # Censored rows must not claim an exit.
        for col in exit_raw_cols(colmap) + exit_fill_cols(colmap):
            audit.compare_number(row.get(col), np.nan, f"censored_exit_price[{col}]", context)
        if reason_col is not None and _reason_families(row.get(reason_col)):
            audit.error("censored_mismatch", "right_censored row has an invented exit_reason", **context)
        if reasons_col is not None and _reason_families(row.get(reasons_col)):
            audit.error("censored_mismatch", "right_censored row has invented exit_reasons", **context)
        if gap_col is not None and _truthy(row.get(gap_col)):
            audit.error("censored_mismatch", "right_censored row has gap_stop=True", **context)

    if exp_status == "closed":
        if reason_col is not None:
            observed_family = _reason_family(row.get(reason_col))
            expected_families = set(exp["_reason_families"])
            if observed_family not in expected_families:
                audit.error(
                    "exit_reason_mismatch",
                    f"exit_reason family {observed_family!r} not in expected {sorted(expected_families)}",
                    **context,
                )
        if reasons_col is not None:
            observed_families = _reason_families(row.get(reasons_col))
            expected_families = set(exp["_reason_families"])
            if not observed_families:
                audit.error("exit_reason_mismatch", "closed row has empty exit_reasons", **context)
            elif not observed_families.issubset(expected_families):
                audit.error(
                    "exit_reason_mismatch",
                    f"exit_reasons families {sorted(observed_families)} not subset of expected {sorted(expected_families)}",
                    **context,
                )

    if gap_col is not None:
        observed_gap = _truthy(row.get(gap_col))
        if observed_gap != bool(exp["gap_stop"]):
            audit.error("gap_flag_mismatch", f"gap_stop {observed_gap} != expected {exp['gap_stop']}", **context)
    if armed_col is not None:
        observed_armed = _truthy(row.get(armed_col))
        if observed_armed != bool(exp["breakeven_armed"]):
            audit.error(
                "breakeven_armed_mismatch",
                f"breakeven_armed {observed_armed} != expected {exp['breakeven_armed']}",
                **context,
            )
    if initial_stop_col is not None:
        audit.compare_number(row.get(initial_stop_col), exp["initial_stop_price"], f"initial_stop_price[{initial_stop_col}]", context)
    reference_col = _find_col(colmap, ("initial_risk_reference_only",))
    if reference_col is not None:
        observed_ref = _truthy(row.get(reference_col))
        expected_ref = bool(exp.get("initial_risk_reference_only", not bool(policy.get("hard_stop"))))
        if observed_ref != expected_ref:
            audit.error(
                "initial_risk_flag",
                f"initial_risk_reference_only {observed_ref} != expected {expected_ref}",
                **context,
            )
    if amb_col is not None:
        value = row.get(amb_col)
        if _is_nan(value):
            audit.error("ambiguity_schema", f"ambiguous_bars[{amb_col}] is NaN", **context)
        else:
            try:
                numeric = float(value)
                if not math.isfinite(numeric) or numeric < 0:
                    audit.error("ambiguity_schema", f"ambiguous_bars[{amb_col}]={value} invalid", **context)
            except Exception:
                audit.error("ambiguity_schema", f"ambiguous_bars[{amb_col}]={value} non-numeric", **context)


def flatten_columns(groups: tuple[list[str], ...]) -> list[str]:
    out: list[str] = []
    for group in groups:
        for col in group:
            if col not in out:
                out.append(col)
    return out


def exit_raw_cols(colmap: dict[str, str]) -> list[str]:
    return _actual_cols(colmap, ("exit_raw_price", "exit_raw", "raw_exit_price", "exit_signal_price"))


def exit_fill_cols(colmap: dict[str, str]) -> list[str]:
    return _actual_cols(colmap, ("exit_fill_price", "exit_fill", "exit_price", "fill_exit_price"))


def _audit_features(
    folder: Path,
    market: MarketData,
    expected_by_side: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    audit: Audit,
) -> None:
    path = folder / "features.csv"
    if not path.is_file():
        audit.error("missing_file", f"Missing {path}")
        return
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        audit.error("invalid_file", f"Cannot read features.csv: {exc}")
        return
    colmap = _colmap(df)
    for required, aliases in (
        ("side", ("side", "direction")),
        ("decision_time", ("decision_time", "decision_ns", "entry_time")),
        ("atr_4h", ("atr_4h", "atr", "atr_price")),
        ("phase", ("phase",)),
        ("age_bucket", ("age_bucket",)),
    ):
        if _find_col(colmap, aliases) is None:
            audit.error("schema_missing", f"features.csv missing column {required} (aliases {aliases})")
    side_col = _find_col(colmap, ("side", "direction"))
    decision_col = _find_col(colmap, ("decision_time", "decision_ns", "entry_time"))
    if side_col is None or decision_col is None:
        return
    time_cols = _parse_time_series(df[decision_col], decision_col)
    keys_per_side: dict[str, dict[int, int]] = {}
    duplicates: list[tuple[str, str]] = []
    for idx, (side_raw, stamp) in enumerate(zip(df[side_col], time_cols)):
        try:
            side = _normalize_side(side_raw)
        except Exception:
            audit.error("features_side", f"features.csv row {idx} has invalid side {side_raw!r}")
            continue
        if stamp is pd.NaT:
            audit.error("features_time", f"features.csv row {idx} has invalid decision_time")
            continue
        ns = int(stamp.as_unit("ns").value)
        bucket = keys_per_side.setdefault(side, {})
        if ns in bucket:
            duplicates.append((side, str(_ns_to_ts(ns))))
        else:
            bucket[ns] = idx
    for side, stamp in duplicates[:10]:
        audit.error("features_duplicate", f"Duplicate features row for side {side} at {stamp}")
    if duplicates:
        audit.error("features_duplicate", f"Total duplicate feature rows: {len(duplicates)}")

    # Common feature column mapping (exact names then normalized names).
    feature_col_for: dict[str, str | None] = {}
    for feature in market.feature_cols:
        if feature in df.columns:
            feature_col_for[feature] = feature
        else:
            feature_col_for[feature] = colmap.get(_norm(feature))
            if feature_col_for[feature] is None:
                audit.error("schema_missing", f"features.csv missing feature column {feature}")
    meta_cols = {
        "signal_index": _find_col(colmap, ("signal_index", "bar_index")),
        "entry_time": _find_col(colmap, ("entry_time", "entry_ns")),
        "fold": _find_col(colmap, ("fold", "fold_index")),
        "period": _find_col(colmap, ("period",)),
        "phase": _find_col(colmap, ("phase",)),
        "age_bucket": _find_col(colmap, ("age_bucket",)),
        "age_hours": _find_col(colmap, ("age_hours",)),
        "atr_4h": _find_col(colmap, ("atr_4h", "atr", "atr_price")),
    }
    total_checked = 0
    for side in ("B", "S"):
        exp = expected_by_side[side]
        expected_keys = exp["key_set"]
        observed = keys_per_side.get(side, {})
        missing = sorted(expected_keys - set(observed))
        extra = sorted(set(observed) - expected_keys)
        if missing:
            audit.error(
                "features_crossing_set",
                f"features.csv missing {len(missing)} expected {side} crossings, e.g. {[_ns_to_ts(x).isoformat() for x in missing[:5]]}",
            )
        if extra:
            audit.error(
                "features_crossing_set",
                f"features.csv has {len(extra)} unexpected {side} rows, e.g. {[_ns_to_ts(x).isoformat() for x in extra[:5]]}",
            )
        if not expected_keys:
            continue
        expected_list = exp["decision_ns"].tolist()
        row_positions = [observed.get(int(ns)) for ns in expected_list]
        present_mask = np.array([pos is not None for pos in row_positions])
        if not present_mask.any():
            continue
        exp_js = exp["js"][present_mask]
        aligned_df = df.iloc[[row_positions[i] for i in range(len(row_positions)) if present_mask[i]]].reset_index(drop=True)
        total_checked += len(aligned_df)
        # Metadata checks
        if meta_cols["signal_index"] is not None:
            observed_vals = pd.to_numeric(aligned_df[meta_cols["signal_index"]], errors="coerce").to_numpy(dtype=float)
            expected_vals = exp["signal_index"][present_mask].astype(float)
            bad = ~((np.isnan(observed_vals) & np.isnan(expected_vals)) | (observed_vals == expected_vals))
            if bad.any():
                audit.error("features_metadata", f"features.csv {side} signal_index mismatches: {int(bad.sum())}", example_indices=exp_js[bad][:5].tolist())
        if meta_cols["entry_time"] is not None:
            obs_time = _parse_time_series(aligned_df[meta_cols["entry_time"]], meta_cols["entry_time"])
            exp_times = pd.Series([_ns_to_ts(int(ns)) for ns in exp["decision_ns"][present_mask]])
            if not obs_time.reset_index(drop=True).equals(pd.to_datetime(exp_times, utc=True).dt.as_unit("ns").reset_index(drop=True)):
                bad_count = int((obs_time.reset_index(drop=True) != pd.to_datetime(exp_times, utc=True).dt.as_unit("ns").reset_index(drop=True)).sum())
                audit.error("features_metadata", f"features.csv {side} entry_time mismatches: {bad_count}")
        for key in ("fold", "period", "phase", "age_bucket"):
            col = meta_cols[key]
            if col is None:
                continue
            observed_series = aligned_df[col].astype(str).reset_index(drop=True)
            expected_series = pd.Series(exp[key][present_mask].astype(str))
            bad = observed_series.ne(expected_series)
            if bad.any():
                audit.error(
                    "features_metadata",
                    f"features.csv {side} {key} mismatches: {int(bad.sum())}, observed={observed_series[bad].iloc[0]!r} expected={expected_series[bad].iloc[0]!r}",
                )
        if meta_cols["age_hours"] is not None:
            obs = pd.to_numeric(aligned_df[meta_cols["age_hours"]], errors="coerce").to_numpy(dtype=float)
            exp_age = exp["age_hours"][present_mask]
            bad = ~((np.isnan(obs) & np.isnan(exp_age)) | (np.abs(obs - exp_age) <= 1e-9))
            if bad.any():
                audit.error("features_metadata", f"features.csv {side} age_hours mismatches: {int(bad.sum())}")
        if meta_cols["atr_4h"] is not None:
            obs = pd.to_numeric(aligned_df[meta_cols["atr_4h"]], errors="coerce").to_numpy(dtype=float)
            exp_atr = exp["atr_4h"][present_mask]
            diff = np.abs(obs - exp_atr)
            finite_bad = ~np.isfinite(obs) | ~np.isfinite(exp_atr)
            bad = finite_bad | (diff > np.maximum(1e-9, 1e-7 * np.maximum(np.abs(obs), np.abs(exp_atr))))
            if bad.any():
                audit.max_numeric_error = max(audit.max_numeric_error, float(np.nanmax(diff[~finite_bad])) if (~finite_bad).any() else 0.0)
                audit.error(
                    "features_metadata",
                    f"features.csv {side} atr_4h mismatches: {int(bad.sum())}, max diff {float(np.nanmax(diff)) if np.isfinite(diff).any() else float('nan')}",
                    example_indices=exp_js[bad][:5].tolist(),
                )
        # Feature value checks
        for feature in market.feature_cols:
            col = feature_col_for.get(feature)
            if col is None:
                continue
            observed_vals = pd.to_numeric(aligned_df[col], errors="coerce").to_numpy(dtype=float)
            expected_vals = exp["features"][feature][present_mask]
            both_nan = np.isnan(observed_vals) & np.isnan(expected_vals)
            either_nan = np.isnan(observed_vals) ^ np.isnan(expected_vals)
            diff = np.abs(observed_vals - expected_vals)
            tol = np.maximum(1e-9, 1e-7 * np.maximum(np.abs(observed_vals), np.abs(expected_vals)))
            bad = either_nan | ((~both_nan) & (diff > tol))
            finite_diff = np.where(np.isfinite(diff), diff, 0.0)
            if len(finite_diff):
                audit.max_numeric_error = max(audit.max_numeric_error, float(np.max(finite_diff)))
            if bad.any():
                audit.error(
                    "features_value_mismatch",
                    f"features.csv {side} {feature} mismatches: {int(bad.sum())}, max diff {float(np.nanmax(finite_diff)) if len(finite_diff) else 0.0:.3g}",
                    example_indices=exp_js[bad][:5].tolist(),
                )
    audit.checks["features"] = {
        "checked": int(total_checked),
        "expected_crossings": {side: len(expected_by_side[side]["key_set"]) for side in ("B", "S")},
        "feature_columns": len(market.feature_cols),
    }


# ---------------------------------------------------------------------------
# Independent replay cache and control bucket computations
# ---------------------------------------------------------------------------

def _expected_bucket_table(
    market: MarketData,
    side: str,
    cand_info: dict[str, Any],
    rec_map: dict[int, dict[str, Any]],
    policy_name: str,
    rule_table: dict[str, Any],
) -> dict[str, Any]:
    js = cand_info["js"]
    rows: list[dict[str, Any]] = []
    for pos, j in enumerate(js):
        ns = int(market.decision_ns[j])
        rec = rec_map.get(ns)
        if rec is None:
            continue
        status = rec["status"]
        net = rec["exit_net_return"]
        if status != "closed" or not math.isfinite(float(net)):
            net_value = np.nan
        else:
            net_value = float(net)
        rows.append(
            {
                "fold": int(cand_info["fold"][pos]),
                "phase": str(cand_info["phase"][pos]),
                "age_bucket": str(cand_info["age_bucket"][pos]),
                "leg": int(cand_info["leg"][pos]),
                "net": net_value,
            }
        )
    if not rows:
        return {"rows": [], "by_key": {}, "policy": policy_name, "side": side}
    df = pd.DataFrame(rows)
    leg_stats = df.groupby(["fold", "phase", "age_bucket", "leg"], observed=True, sort=False)["net"].agg(
        ["mean", "count", "size"]
    )
    leg_stats["value"] = leg_stats["mean"].where(leg_stats["count"].eq(leg_stats["size"]))
    grouped = leg_stats.groupby(level=[0, 1, 2], observed=True, sort=False)
    bucket_stats = grouped["value"].agg(["mean", "count", "size"])
    bucket_stats["value"] = bucket_stats["mean"].where(bucket_stats["count"].eq(bucket_stats["size"]))
    counts = grouped.agg(
        eligible_legs=("size", "size"),
        resolved_legs=("value", lambda s: int(np.isfinite(s.to_numpy(dtype=float)).sum())),
        eligible_times=("size", "sum"),
        resolved_times=("count", "sum"),
    )
    table = bucket_stats.join(counts).reset_index()
    table["matched_random_mean"] = table["value"]

    # Rule entries in the same validation bucket.
    rule_mask = rule_table["fold"] >= 0
    rule_keys = pd.DataFrame(
        {
            "fold": rule_table["fold"][rule_mask].astype(int),
            "phase": rule_table["phase"][rule_mask].astype(str),
            "age_bucket": rule_table["age_bucket"][rule_mask].astype(str),
        }
    )
    if len(rule_keys):
        rule_counts = rule_keys.groupby(["fold", "phase", "age_bucket"]).size().to_dict()
    else:
        rule_counts = {}
    out_rows: list[dict[str, Any]] = []
    by_key: dict[tuple[int, str, str], dict[str, Any]] = {}
    for row in table.itertuples(index=False):
        fold = int(row.fold)
        phase = str(row.phase)
        age_bucket = str(row.age_bucket)
        entry = {
            "policy": policy_name,
            "side": side,
            "fold": fold,
            "phase": phase,
            "age_bucket": age_bucket,
            "eligible_legs": int(row.eligible_legs),
            "resolved_legs": int(row.resolved_legs),
            "eligible_times": int(row.eligible_times),
            "resolved_times": int(row.resolved_times),
            "matched_random_mean": float(row.matched_random_mean) if pd.notna(row.matched_random_mean) else float("nan"),
            "rule_entries": int(rule_counts.get((fold, phase, age_bucket), 0)),
        }
        entry["zero_alert_bucket"] = bool(entry["rule_entries"] == 0)
        out_rows.append(entry)
        by_key[(fold, phase, age_bucket)] = entry
    return {"rows": out_rows, "by_key": by_key, "policy": policy_name, "side": side}


def _choose_control_samples(
    validation_candidates: dict[str, dict[str, Any]],
    policy_names: list[str],
    target_total: int = 1000,
) -> dict[tuple[str, str], list[int]]:
    slots = max(1, 2 * len(policy_names))
    per_slot = max(1, int(math.ceil(target_total / slots)))
    samples: dict[tuple[str, str], list[int]] = {}
    for policy in policy_names:
        for side in ("B", "S"):
            keys = sorted(validation_candidates[side]["key_set"])
            if not keys:
                samples[(policy, side)] = []
                continue
            if len(keys) <= per_slot:
                samples[(policy, side)] = keys
            else:
                positions = np.linspace(0, len(keys) - 1, per_slot).round().astype(int)
                unique_positions = sorted(set(int(p) for p in positions))
                samples[(policy, side)] = [keys[p] for p in unique_positions]
    return samples


def _build_replay_cache(
    market: MarketData,
    expected_rule: dict[str, dict[str, Any]],
    validation_candidates: dict[str, dict[str, Any]],
    policies: dict[str, dict[str, Any]],
    costs: dict[str, float],
    sample_controls: dict[tuple[str, str], list[int]],
    audit: Audit,
) -> tuple[
    dict[tuple[str, str], dict[int, dict[str, Any]]],
    dict[tuple[str, str], dict[int, dict[str, Any]]],
    dict[tuple[str, str], dict[str, Any]],
    int,
]:
    rule_outcomes: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    sample_outcomes: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    bucket_tables: dict[tuple[str, str], dict[str, Any]] = {}
    total_paths = 0
    for policy_name, policy in policies.items():
        for side in ("B", "S"):
            rule_keys = expected_rule[side]["key_set"]
            cand_keys = validation_candidates[side]["key_set"]
            sample_keys = set(sample_controls.get((policy_name, side), []))
            needed_set = rule_keys | cand_keys | sample_keys
            needed = np.array(sorted(needed_set), dtype=np.int64)
            if len(needed) == 0:
                rule_outcomes[(policy_name, side)] = {}
                sample_outcomes[(policy_name, side)] = {}
                bucket_tables[(policy_name, side)] = _expected_bucket_table(
                    market, side, validation_candidates[side], {}, policy_name, expected_rule[side]
                )
                continue
            atr_values = np.array([market.atr_at(int(ns)) for ns in needed], dtype=float)
            try:
                frame = market.replay(needed.tolist(), side, atr_values, policy, costs)
            except Exception as exc:
                audit.error("replay_error", f"Independent replay failed for {policy_name} {side}: {exc}")
                rule_outcomes[(policy_name, side)] = {}
                sample_outcomes[(policy_name, side)] = {}
                bucket_tables[(policy_name, side)] = {"rows": [], "by_key": {}, "policy": policy_name, "side": side}
                continue
            rec_map = {int(rec["decision_ns"]): rec for rec in frame.to_dict("records")}
            total_paths += len(needed)
            rule_outcomes[(policy_name, side)] = {int(ns): rec_map[int(ns)] for ns in rule_keys if int(ns) in rec_map}
            sample_outcomes[(policy_name, side)] = {int(ns): rec_map[int(ns)] for ns in sample_keys if int(ns) in rec_map}
            bucket_tables[(policy_name, side)] = _expected_bucket_table(
                market, side, validation_candidates[side], rec_map, policy_name, expected_rule[side]
            )
    return rule_outcomes, sample_outcomes, bucket_tables, total_paths


# ---------------------------------------------------------------------------
# Trades, opportunities and control CSV audits
# ---------------------------------------------------------------------------

def _metadata_lookup(table: dict[str, Any]) -> dict[int, dict[str, Any]]:
    lookup: dict[int, dict[str, Any]] = {}
    for pos, ns in enumerate(table["decision_ns"].tolist()):
        lookup[int(ns)] = {
            "signal_index": int(table["signal_index"][pos]),
            "fold": int(table["fold"][pos]),
            "period": str(table["period"][pos]),
            "phase": str(table["phase"][pos]),
            "age_bucket": str(table["age_bucket"][pos]),
            "age_hours": float(table["age_hours"][pos]),
            "leg": int(table["leg"][pos]),
            "in_validation": bool(table["fold"][pos] >= 0),
            "rule": True,
        }
    return lookup


def _compare_metadata_row(
    row: dict[str, Any],
    colmap: dict[str, str],
    meta: dict[str, Any],
    audit: Audit,
    context: dict[str, Any],
    *,
    require_rule_col: bool = False,
) -> None:
    checks = {
        "signal_index": ("signal_index", "bar_index"),
        "fold": ("fold", "fold_index"),
        "period": ("period",),
        "phase": ("phase",),
        "age_bucket": ("age_bucket",),
        "age_hours": ("age_hours",),
        "leg": ("leg",),
        "in_validation": ("in_validation", "is_validation"),
        "rule": ("rule", "is_rule"),
    }
    for key, aliases in checks.items():
        col = _find_col(colmap, aliases)
        if col is None:
            continue
        observed = row.get(col)
        expected = meta.get(key)
        if key in ("phase", "period", "age_bucket"):
            if str(observed) != str(expected):
                audit.error("metadata_mismatch", f"{key}: observed {observed!r} != expected {expected!r}", **context)
        elif key in ("in_validation", "rule"):
            if _truthy(observed) != bool(expected):
                audit.error("metadata_mismatch", f"{key}: observed {observed!r} != expected {expected!r}", **context)
        elif key == "age_hours":
            audit.compare_number(observed, expected, key, context)
        else:
            try:
                if int(float(observed)) != int(expected):
                    audit.error("metadata_mismatch", f"{key}: observed {observed!r} != expected {expected!r}", **context)
            except Exception:
                audit.error("metadata_mismatch", f"{key}: observed {observed!r} != expected {expected!r}", **context)


def _policy_name_map(policies: dict[str, dict[str, Any]]) -> dict[str, str]:
    mapping = {_norm(name): name for name in policies}
    return mapping


def _audit_trades(
    folder: Path,
    market: MarketData,
    expected_rule: dict[str, dict[str, Any]],
    rule_outcomes: dict[tuple[str, str], dict[int, dict[str, Any]]],
    bucket_tables: dict[tuple[str, str], dict[str, Any]],
    policies: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    audit: Audit,
) -> dict[str, Any]:
    path = folder / "trades.csv"
    if not path.is_file():
        audit.error("missing_file", f"Missing {path}")
        return {}
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        audit.error("invalid_file", f"Cannot read trades.csv: {exc}")
        return {}
    colmap = _colmap(df)
    _schema_check_outcome_df(df, "trades.csv", colmap, audit)
    policy_col = _find_col(colmap, ("policy", "arm", "rule_policy"))
    side_col = _find_col(colmap, ("side", "direction"))
    decision_col = _find_col(colmap, ("decision_time", "decision_ns", "entry_time"))
    if policy_col is None or side_col is None or decision_col is None:
        return {}
    decision_series = _parse_time_series(df[decision_col], decision_col)
    policy_map = _policy_name_map(policies)
    meta_lookups = {side: _metadata_lookup(expected_rule[side]) for side in ("B", "S")}
    seen: dict[tuple[str, str], set[int]] = {
        (policy, side): set() for policy in policies for side in ("B", "S")
    }
    seen_policies: set[str] = set()
    checked = 0
    matched_col = _find_col(colmap, ("matched_random_mean",))
    bucket_counts: dict[str, int] = {}
    for idx, row in enumerate(df.to_dict("records")):
        policy_raw = row.get(policy_col)
        policy = policy_map.get(_norm(policy_raw), str(policy_raw))
        seen_policies.add(policy)
        try:
            side = _normalize_side(row.get(side_col))
        except Exception:
            audit.error("trades_side", f"trades.csv row {idx} has invalid side {row.get(side_col)!r}")
            continue
        stamp = decision_series.iloc[idx]
        if stamp is pd.NaT:
            audit.error("trades_time", f"trades.csv row {idx} has invalid decision_time")
            continue
        decision_ns = int(stamp.as_unit("ns").value)
        context = {
            "file": "trades.csv",
            "row": int(idx),
            "policy": policy,
            "side": side,
            "decision_time": _ns_to_ts(decision_ns).isoformat(),
        }
        if policy not in policies:
            audit.error("trades_policy", f"Unexpected policy {policy!r} in trades.csv", **context)
            continue
        expected_keys = expected_rule[side]["key_set"]
        if decision_ns not in expected_keys:
            audit.error("trades_candidate_set", f"Unexpected {side} candidate crossing in trades.csv", **context)
            continue
        if decision_ns in seen[(policy, side)]:
            audit.error("trades_duplicate", "Duplicate (policy, side, decision_time) row", **context)
            continue
        seen[(policy, side)].add(decision_ns)
        meta = meta_lookups[side][decision_ns]
        _compare_metadata_row(row, colmap, meta, audit, context)
        exp = rule_outcomes[(policy, side)].get(decision_ns)
        if exp is None:
            audit.error("internal_replay_missing", "Missing independent outcome for trade row", **context)
            continue
        _compare_outcome(row, colmap, exp, audit, context, policies[policy])
        if matched_col is not None:
            fold_value = meta["fold"]
            if fold_value >= 0:
                bucket = bucket_tables[(policy, side)]["by_key"].get((fold_value, meta["phase"], meta["age_bucket"]), {})
                expected_matched = bucket.get("matched_random_mean", float("nan"))
            else:
                expected_matched = float("nan")
            audit.compare_number(row.get(matched_col), expected_matched, "matched_random_mean", context)
        bucket_counts[policy] = bucket_counts.get(policy, 0) + 1
        checked += 1

    for policy in policies:
        for side in ("B", "S"):
            expected_keys = expected_rule[side]["key_set"]
            missing = expected_keys - seen[(policy, side)]
            if missing:
                audit.error(
                    "trades_missing_rows",
                    f"trades.csv missing {len(missing)} {policy} {side} rule rows, e.g. {[_ns_to_ts(x).isoformat() for x in sorted(missing)[:5]]}",
                    policy=policy,
                    side=side,
                )
    missing_policies = set(policies) - seen_policies
    extra_policies = seen_policies - set(policies)
    if missing_policies:
        audit.error("trades_policy", f"trades.csv missing policies: {sorted(missing_policies)}")
    if extra_policies:
        audit.error("trades_policy", f"trades.csv has unexpected policies: {sorted(extra_policies)}")
    audit.checks["trades"] = {
        "rows_checked": int(checked),
        "expected_rows_per_policy_side": {side: len(expected_rule[side]["key_set"]) for side in ("B", "S")},
        "effective_policy_names": sorted(policies),
    }
    return {"frame": df, "colmap": colmap, "checked": checked}


def _audit_opportunities(
    folder: Path,
    result: dict[str, Any],
    market: MarketData,
    expected_rule: dict[str, dict[str, Any]],
    validation_candidates: dict[str, dict[str, Any]],
    rule_outcomes: dict[tuple[str, str], dict[int, dict[str, Any]]],
    sample_outcomes: dict[tuple[str, str], dict[int, dict[str, Any]]],
    sample_controls: dict[tuple[str, str], list[int]],
    policies: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    audit: Audit,
) -> dict[str, Any]:
    path = folder / "opportunities.csv"
    files_meta = result.get("files") if isinstance(result.get("files"), dict) else {}
    listed = "opportunities" in files_meta or "opportunity_rows" in result
    if not path.is_file():
        if listed:
            audit.error("missing_file", f"Missing {path}")
        else:
            audit.warning("missing_file", "opportunities.csv not present; control outcomes audited via random_controls buckets")
        return {"frame": None, "colmap": {}, "rule_rows_checked": 0, "control_rows_checked": 0}
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        audit.error("invalid_file", f"Cannot read opportunities.csv: {exc}")
        return {"frame": None, "colmap": {}, "rule_rows_checked": 0, "control_rows_checked": 0}
    colmap = _colmap(df)
    _schema_check_outcome_df(df, "opportunities.csv", colmap, audit)
    policy_col = _find_col(colmap, ("policy", "arm", "rule_policy"))
    side_col = _find_col(colmap, ("side", "direction"))
    decision_col = _find_col(colmap, ("decision_time", "decision_ns", "entry_time"))
    rule_col = _find_col(colmap, ("rule", "is_rule"))
    cand_col = _find_col(colmap, ("is_validation_candidate", "validation_candidate"))
    if policy_col is None or side_col is None or decision_col is None:
        return {"frame": df, "colmap": colmap, "rule_rows_checked": 0, "control_rows_checked": 0}
    decision_series = _parse_time_series(df[decision_col], decision_col)
    policy_map = _policy_name_map(policies)
    meta_lookups = {side: _metadata_lookup(expected_rule[side]) for side in ("B", "S")}
    period_arr = _period_array(market, cfg)
    candidate_meta_lookups: dict[str, dict[int, dict[str, Any]]] = {}
    for side in ("B", "S"):
        cand = validation_candidates[side]
        cmap: dict[int, dict[str, Any]] = {}
        for pos, j in enumerate(cand["js"]):
            ns = int(market.decision_ns[j])
            cmap[ns] = {
                "signal_index": int(j),
                "fold": int(cand["fold"][pos]),
                "period": str(period_arr[j]),
                "phase": str(cand["phase"][pos]),
                "age_bucket": str(cand["age_bucket"][pos]),
                "age_hours": float(cand["age_hours"][pos]),
                "leg": int(cand["leg"][pos]),
                "in_validation": True,
                "rule": False,
            }
        candidate_meta_lookups[side] = cmap
    expected_all_keys: dict[tuple[str, str], set[int]] = {}
    for policy in policies:
        for side in ("B", "S"):
            expected_all_keys[(policy, side)] = expected_rule[side]["key_set"] | validation_candidates[side]["key_set"]
    seen: dict[tuple[str, str], set[int]] = {key: set() for key in expected_all_keys}
    sample_sets = {key: set(value) for key, value in sample_controls.items()}
    rule_checked = 0
    controls_checked = 0
    controls_available = 0
    sample_seen: set[tuple[str, str, int]] = set()
    for idx, row in enumerate(df.to_dict("records")):
        policy_raw = row.get(policy_col)
        policy = policy_map.get(_norm(policy_raw), str(policy_raw))
        try:
            side = _normalize_side(row.get(side_col))
        except Exception:
            audit.error("opportunities_side", f"opportunities.csv row {idx} has invalid side {row.get(side_col)!r}")
            continue
        stamp = decision_series.iloc[idx]
        if stamp is pd.NaT:
            audit.error("opportunities_time", f"opportunities.csv row {idx} has invalid decision_time")
            continue
        decision_ns = int(stamp.as_unit("ns").value)
        context = {
            "file": "opportunities.csv",
            "row": int(idx),
            "policy": policy,
            "side": side,
            "decision_time": _ns_to_ts(decision_ns).isoformat(),
        }
        if policy not in policies:
            audit.error("opportunities_policy", f"Unexpected policy {policy!r}", **context)
            continue
        if decision_ns not in expected_all_keys[(policy, side)]:
            audit.error("opportunities_candidate_set", "Unexpected opportunity key", **context)
            continue
        if decision_ns in seen[(policy, side)]:
            audit.error("opportunities_duplicate", "Duplicate opportunity key", **context)
            continue
        seen[(policy, side)].add(decision_ns)
        is_rule_expected = decision_ns in expected_rule[side]["key_set"]
        is_cand_expected = decision_ns in validation_candidates[side]["key_set"]
        if rule_col is not None:
            if _truthy(row.get(rule_col)) != is_rule_expected:
                audit.error(
                    "opportunities_flag",
                    f"rule flag {row.get(rule_col)!r} != expected {is_rule_expected}",
                    **context,
                )
        if cand_col is not None:
            if _truthy(row.get(cand_col)) != is_cand_expected:
                audit.error(
                    "opportunities_flag",
                    f"is_validation_candidate {row.get(cand_col)!r} != expected {is_cand_expected}",
                    **context,
                )
        # Metadata for rule rows and validation candidates.
        if is_rule_expected:
            meta = meta_lookups[side].get(decision_ns)
        else:
            meta = candidate_meta_lookups[side].get(decision_ns)
        if meta is not None:
            _compare_metadata_row(row, colmap, meta, audit, context)
        if is_rule_expected:
            exp = rule_outcomes[(policy, side)].get(decision_ns)
            if exp is None:
                audit.error("internal_replay_missing", "Missing independent rule outcome for opportunity row", **context)
            else:
                _compare_outcome(row, colmap, exp, audit, context, policies[policy])
                rule_checked += 1
        else:
            controls_available += 1
            key_tuple = (policy, side, decision_ns)
            if decision_ns in sample_sets.get((policy, side), set()):
                exp = sample_outcomes[(policy, side)].get(decision_ns)
                if exp is None:
                    audit.error("internal_replay_missing", "Missing independent control outcome", **context)
                else:
                    _compare_outcome(row, colmap, exp, audit, context, policies[policy])
                    controls_checked += 1
                    sample_seen.add(key_tuple)
    for key, expected_keys in expected_all_keys.items():
        missing = expected_keys - seen[key]
        if missing:
            audit.error(
                "opportunities_missing_rows",
                f"opportunities.csv missing {len(missing)} {key[0]} {key[1]} rows, e.g. {[_ns_to_ts(x).isoformat() for x in sorted(missing)[:5]]}",
                policy=key[0],
                side=key[1],
            )
    sum(len(v) for v in sample_controls.values())
    if controls_available >= 500 and controls_checked < 500:
        audit.error(
            "controls_sample_size",
            f"Audited only {controls_checked} control paths (<500) although {controls_available} were available",
        )
    audit.checks["opportunities"] = {
        "rows": int(len(df)),
        "rule_rows_checked": int(rule_checked),
        "control_rows_available": int(controls_available),
        "control_rows_sampled_checked": int(controls_checked),
    }
    return {"frame": df, "colmap": colmap, "rule_rows_checked": rule_checked, "control_rows_checked": controls_checked}


def _audit_random_controls(
    folder: Path,
    bucket_tables: dict[tuple[str, str], dict[str, Any]],
    policies: dict[str, dict[str, Any]],
    audit: Audit,
) -> dict[str, Any]:
    path = folder / "random_controls.csv"
    if not path.is_file():
        audit.error("missing_file", f"Missing {path}")
        return {}
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        audit.error("invalid_file", f"Cannot read random_controls.csv: {exc}")
        return {}
    colmap = _colmap(df)
    required = {
        "policy": ("policy", "arm", "rule_policy"),
        "side": ("side", "direction"),
        "fold": ("fold", "fold_index"),
        "phase": ("phase",),
        "age_bucket": ("age_bucket",),
        "eligible_legs": ("eligible_legs",),
        "resolved_legs": ("resolved_legs",),
        "eligible_times": ("eligible_times",),
        "resolved_times": ("resolved_times",),
        "matched_random_mean": ("matched_random_mean", "random_mean", "value"),
    }
    cols: dict[str, str | None] = {}
    for label, aliases in required.items():
        cols[label] = _find_col(colmap, aliases)
        if cols[label] is None:
            audit.error("schema_missing", f"random_controls.csv missing column {label} (aliases {aliases})")
    if any(cols[label] is None for label in ("policy", "side", "fold", "phase", "age_bucket")):
        return {}
    policy_map = _policy_name_map(policies)
    expected_flat: dict[tuple[str, str, int, str, str], dict[str, Any]] = {}
    for (policy, side), table in bucket_tables.items():
        for entry in table["rows"]:
            key = (policy, side, int(entry["fold"]), str(entry["phase"]), str(entry["age_bucket"]))
            expected_flat[key] = entry
    observed_keys: set[tuple[str, str, int, str, str]] = set()
    checked = 0
    for idx, row in enumerate(df.to_dict("records")):
        policy = policy_map.get(_norm(row.get(cols["policy"])), str(row.get(cols["policy"])))
        try:
            side = _normalize_side(row.get(cols["side"]))
        except Exception:
            audit.error("controls_side", f"random_controls.csv row {idx} invalid side")
            continue
        try:
            fold = int(float(row.get(cols["fold"])))
        except Exception:
            audit.error("controls_fold", f"random_controls.csv row {idx} invalid fold")
            continue
        phase = str(row.get(cols["phase"]))
        age_bucket = str(row.get(cols["age_bucket"]))
        key = (policy, side, fold, phase, age_bucket)
        context = {
            "file": "random_controls.csv",
            "row": int(idx),
            "policy": policy,
            "side": side,
            "fold": fold,
            "phase": phase,
            "age_bucket": age_bucket,
        }
        if key in observed_keys:
            audit.error("controls_duplicate", "Duplicate random_controls bucket", **context)
            continue
        observed_keys.add(key)
        exp = expected_flat.get(key)
        if exp is None:
            audit.error("controls_extra_bucket", "Unexpected random_controls bucket", **context)
            continue
        for field in ("eligible_legs", "resolved_legs", "eligible_times", "resolved_times", "rule_entries"):
            col = cols.get(field) or _find_col(colmap, (field,))
            if col is not None and field in exp:
                try:
                    observed_int = int(float(row.get(col)))
                except Exception:
                    audit.error("controls_count", f"{field}: non-integer {row.get(col)!r}", **context)
                    continue
                if observed_int != int(exp[field]):
                    audit.error("controls_count", f"{field}: observed {observed_int} != expected {exp[field]}", **context)
        zero_col = _find_col(colmap, ("zero_alert_bucket",))
        if zero_col is not None:
            if _truthy(row.get(zero_col)) != bool(exp["zero_alert_bucket"]):
                audit.error(
                    "controls_count",
                    f"zero_alert_bucket {row.get(zero_col)!r} != expected {exp['zero_alert_bucket']}",
                    **context,
                )
        if cols["matched_random_mean"] is not None:
            audit.compare_number(
                row.get(cols["matched_random_mean"]),
                exp["matched_random_mean"],
                "matched_random_mean",
                context,
            )
        checked += 1
    missing_keys = set(expected_flat) - observed_keys
    if missing_keys:
        audit.error(
            "controls_missing_buckets",
            f"random_controls.csv missing {len(missing_keys)} expected buckets, e.g. {sorted(missing_keys)[:5]}",
        )
    total_control_paths = sum(
        sum(entry["eligible_times"] for entry in table["rows"]) for table in bucket_tables.values()
    )
    if total_control_paths < 500:
        audit.warning("controls_sample_size", f"Only {total_control_paths} control paths available across buckets")
    audit.checks["random_controls"] = {
        "buckets_checked": int(checked),
        "expected_buckets": len(expected_flat),
        "control_paths_replayed": int(total_control_paths),
    }
    return {"rows": checked, "control_paths_replayed": total_control_paths}


# ---------------------------------------------------------------------------
# Model-fold purge, prediction mask and result summary audits
# ---------------------------------------------------------------------------

def _observed_model_masks(
    df: pd.DataFrame,
    colmap: dict[str, str],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    pred_col = _find_col(colmap, ("predicted_net_return", "predicted_return", "prediction", "y_pred"))
    scorable_col = _find_col(colmap, ("model_scorable", "scorable"))
    selected_col = _find_col(colmap, ("model_selected", "regression", "model_arm", "selected"))
    if pred_col is None and scorable_col is None and selected_col is None:
        return None, None, None
    n = len(df)
    pred = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(dtype=float) if pred_col else np.full(n, np.nan)
    scorable = df[scorable_col].map(_truthy).to_numpy(dtype=bool) if scorable_col else np.isfinite(pred)
    selected = df[selected_col].map(_truthy).to_numpy(dtype=bool) if selected_col else np.zeros(n, dtype=bool)
    return pred, scorable, selected


def _expected_fit_records(
    expected_rule: dict[str, Any],
    rule_outcomes: dict[int, dict[str, Any]],
    folds: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], set[int]]:
    decision_ns = expected_rule["decision_ns"].astype(np.int64)
    recs = [rule_outcomes[int(ns)] for ns in decision_ns]
    np.array([float(rec["exit_net_return"]) if rec["status"] == "closed" else np.nan for rec in recs], dtype=float)
    closed = np.array([rec["status"] == "closed" and math.isfinite(float(rec["exit_net_return"])) for rec in recs], dtype=bool)
    label_ns_arr = np.array(
        [
            int(rec["exit_ns"])
            if rec["status"] == "closed" and rec.get("exit_ns") is not None
            else np.iinfo(np.int64).min
            for rec in recs
        ],
        dtype=np.int64,
    )
    min_samples = int(cfg["min_fit_samples"])
    enabled = bool(cfg.get("model_enabled", True))
    records: list[dict[str, Any]] = []
    scorable_keys: set[int] = set()
    if not enabled:
        return records, scorable_keys
    for fold in folds:
        origin = fold["val_start"]
        end = fold["val_end"]
        origin_ns = int(origin.as_unit("ns").value)
        end_ns = int(end.as_unit("ns").value)
        prior = decision_ns < origin_ns
        label_ok = closed & (label_ns_arr < origin_ns)
        train = prior & label_ok
        test = (decision_ns >= origin_ns) & (decision_ns < end_ns)
        purged_unclosed = prior & ~closed
        purged_closed = prior & closed & ~(label_ns_arr < origin_ns)
        boundary = prior & closed & (label_ns_arr == origin_ns)
        fit_rows = int(train.sum())
        candidates = int(test.sum())
        if fit_rows < min_samples:
            status = "insufficient_fit_rows"
        elif candidates == 0:
            status = "no_test_rows"
        else:
            status = "fitted"
            scorable_keys.update(int(ns) for ns in decision_ns[test])
        record = {
            "fold": int(fold["fold_index"]),
            "origin": origin,
            "val_end": end,
            "fit_rows": fit_rows,
            "fit_entries": int(np.unique(decision_ns[train]).size),
            "fit_days": int(np.unique(decision_ns[train] // DAY_NS).size),
            "train_start": _ns_to_ts(int(decision_ns[train].min())) if train.any() else None,
            "latest_label_available_time": _ns_to_ts(int(label_ns_arr[train].max())) if train.any() else None,
            "purged_unclosed": int(purged_unclosed.sum()),
            "purged_closed_not_yet_available": int(purged_closed.sum()),
            "purged_at_exact_origin_label_time": int(boundary.sum()),
            "candidates": candidates,
            "scorable_candidates": candidates if status == "fitted" else 0,
            "scored": candidates if status == "fitted" else 0,
            "min_fit_samples": min_samples,
            "status": status,
        }
        records.append(record)
    return records, scorable_keys


def _find_actual_fits(result: dict[str, Any], model_policy: str | None, audit: Audit) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {}
    if model_policy and isinstance(result.get("policies"), dict):
        policy_entry = result["policies"].get(model_policy)
        if isinstance(policy_entry, dict) and isinstance(policy_entry.get("sides"), dict):
            for side in ("B", "S"):
                side_entry = policy_entry["sides"].get(side, {})
                stage2 = side_entry.get("stage2", {}) if isinstance(side_entry, dict) else {}
                fits = stage2.get("fits") if isinstance(stage2, dict) else None
                if isinstance(fits, list):
                    found[side] = [item for item in fits if isinstance(item, dict)]
    if found:
        return found
    # Generic fallback: walk JSON looking for fit-record lists and carry side context.
    def walk(node: Any, side_ctx: str | None, path: tuple[str, ...]) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                child_side = key if key in ("B", "S") else side_ctx
                if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
                    sample = value[0]
                    if any(k in sample for k in ("origin", "val_start")) and any(
                        k in sample for k in ("fit_rows", "scored", "latest_label_available_time", "status")
                    ):
                        if child_side in ("B", "S"):
                            found[child_side] = value
                else:
                    walk(value, child_side, (*path, str(key)))
        elif isinstance(node, list):
            for item in node:
                walk(item, side_ctx, path)
    if not found:
        walk(result, None, ())
        if not found:
            audit.error("missing_fits", "No stage2 fit records found in results.json")
    return found


def _compare_time_or_none(
    observed: Any,
    expected: Any,
    label: str,
    context: dict[str, Any],
    audit: Audit,
    category: str = "fit_mismatch",
) -> None:
    obs = _parse_time_scalar(observed, label) if not isinstance(observed, pd.Timestamp) else observed
    exp = expected if isinstance(expected, pd.Timestamp) else _parse_time_scalar(expected, label)
    if obs is pd.NaT and exp is pd.NaT:
        return
    if obs is pd.NaT or exp is pd.NaT or obs != exp:
        audit.error(category, f"{label}: observed {obs} != expected {exp}", **context)


def _audit_fits_and_predictions(
    result: dict[str, Any],
    cfg: dict[str, Any],
    expected_rule: dict[str, dict[str, Any]],
    rule_outcomes: dict[tuple[str, str], dict[int, dict[str, Any]]],
    trades_info: dict[str, Any],
    opportunities_info: dict[str, Any],
    audit: Audit,
) -> dict[str, Any]:
    model_policy = cfg["model_policy"]
    folds = cfg["folds"]
    enabled = bool(cfg.get("model_enabled", True))
    expected_records_by_side: dict[str, list[dict[str, Any]]] = {}
    expected_scorable: dict[str, set[int]] = {}
    if model_policy is None:
        return {"expected_records": {}, "expected_scorable": {}}
    if enabled:
        for side in ("B", "S"):
            recs, scorable = _expected_fit_records(expected_rule[side], rule_outcomes[(model_policy, side)], folds, cfg)
            expected_records_by_side[side] = recs
            expected_scorable[side] = scorable
    else:
        expected_records_by_side = {"B": [], "S": []}
        expected_scorable = {"B": set(), "S": set()}

    actual_fits = _find_actual_fits(result, model_policy, audit)
    checked_fits = 0
    fitted_count = 0
    for side in ("B", "S"):
        expected_list = expected_records_by_side.get(side, [])
        actual_list = actual_fits.get(side, [])
        if enabled:
            if len(actual_list) != len(expected_list):
                audit.error(
                    "fit_mismatch",
                    f"{side} fit record count observed {len(actual_list)} != expected {len(expected_list)}",
                    side=side,
                )
            actual_by_fold = {}
            for rec in actual_list:
                try:
                    actual_by_fold[int(rec.get("fold"))] = rec
                except Exception:
                    audit.error("fit_mismatch", f"{side} fit record has invalid fold {rec.get('fold')!r}")
            for expected in expected_list:
                fold = expected["fold"]
                actual = actual_by_fold.get(fold)
                context = {"file": "results.json", "side": side, "fold": fold, "policy": model_policy}
                if actual is None:
                    audit.error("fit_mismatch", f"Missing fit record for fold {fold}", **context)
                    continue
                checked_fits += 1
                for key in ("origin", "val_end", "train_start", "latest_label_available_time"):
                    _compare_time_or_none(actual.get(key), expected.get(key), key, context, audit)
                for key in (
                    "fit_rows",
                    "fit_entries",
                    "fit_days",
                    "purged_unclosed",
                    "purged_closed_not_yet_available",
                    "purged_at_exact_origin_label_time",
                    "candidates",
                    "scorable_candidates",
                    "scored",
                    "min_fit_samples",
                ):
                    if key in actual:
                        try:
                            obs = int(actual[key])
                        except Exception:
                            audit.error("fit_mismatch", f"{key}: non-integer observed {actual[key]!r}", **context)
                            continue
                        if obs != int(expected[key]):
                            category = "purge_violation" if key.startswith("purged") or key in ("fit_rows", "latest_label_available_time") else "fit_mismatch"
                            audit.error(category, f"{key}: observed {obs} != expected {expected[key]}", **context)
                if actual.get("status") != expected["status"]:
                    audit.error(
                        "fit_mismatch",
                        f"status observed {actual.get('status')!r} != expected {expected['status']!r}",
                        **context,
                    )
                # Explicit strict purge checks independent of record arithmetic.
                status_val = actual.get("status")
                if status_val == "fitted":
                    fitted_count += 1
                    if expected["fit_rows"] < 30:
                        audit.error("fit_min_samples", f"Fitted model with {expected['fit_rows']} < 30 training rows", **context)
                    if int(actual.get("fit_rows", 0)) < 30:
                        audit.error("fit_min_samples", f"Reported fit_rows {actual.get('fit_rows')} < 30", **context)
                latest = _parse_time_scalar(actual.get("latest_label_available_time"), "latest_label_available_time")
                origin = _parse_time_scalar(actual.get("origin"), "origin")
                if int(actual.get("fit_rows", 0)) > 0 and latest is not pd.NaT and origin is not pd.NaT:
                    if latest >= origin:
                        audit.error(
                            "purge_violation",
                            f"latest_label_available_time {latest} >= origin {origin}; strict < required",
                            **context,
                        )
                if int(actual.get("purged_at_exact_origin_label_time", 0)) != int(expected["purged_at_exact_origin_label_time"]):
                    pass  # already compared above
        else:
            if actual_list:
                audit.error("fit_mismatch", f"Model disabled but {side} has {len(actual_list)} fit records")
    if fitted_count > 32:
        audit.error("fit_count", f"{fitted_count} continuous fits exceed preregistered limit 32")
    if enabled and checked_fits == 0:
        audit.warning("fit_mismatch", "No fit records compared")

    # Stage-2 policy gating and model masks.
    policies_result = result.get("policies") if isinstance(result.get("policies"), dict) else {}
    for policy_name in cfg["normalized_policies"]:
        policy_res = policies_result.get(policy_name)
        if not isinstance(policy_res, dict):
            audit.error("missing_results_stage", f"results.json missing policy {policy_name}")
            continue
        sides_res = policy_res.get("sides") if isinstance(policy_res.get("sides"), dict) else {}
        for side in ("B", "S"):
            stage2 = sides_res.get(side, {}).get("stage2") if isinstance(sides_res.get(side), dict) else None
            if not isinstance(stage2, dict):
                audit.error("missing_results_stage", f"results.json missing stage2 for {policy_name} {side}")
                continue
            if policy_name != model_policy:
                if stage2.get("status") not in ("not_preregistered", "disabled"):
                    audit.error(
                        "model_scope",
                        f"Non-primary policy {policy_name} has stage2 status {stage2.get('status')!r}",
                    )
                if stage2.get("fits"):
                    audit.error("model_scope", f"Non-primary policy {policy_name} {side} contains fit records")
                if int(stage2.get("model_entries", 0) or 0) != 0:
                    audit.error("model_scope", f"Non-primary policy {policy_name} {side} has model entries")
            else:
                if not enabled:
                    if stage2.get("status") != "disabled" and stage2.get("fits"):
                        audit.error("model_scope", "Model disabled but stage2 reports fitted records")
                elif stage2.get("policy") not in (None, model_policy):
                    audit.error("model_scope", f"stage2 policy {stage2.get('policy')!r} != {model_policy!r}")
                if abs(float(stage2.get("prediction_threshold", 0.0) or 0.0)) > 1e-15:
                    audit.error("model_scope", "stage2 prediction_threshold is not 0.0")

    # Trades model columns and mask.
    trades_info = trades_info or {}
    trades_df = trades_info.get("frame")
    trades_colmap = trades_info.get("colmap", {})
    predictions_checked = 0
    selected_by_side: dict[str, set[int]] = {"B": set(), "S": set()}
    scorable_observed_keys: dict[str, set[int]] = {"B": set(), "S": set()}
    if isinstance(trades_df, pd.DataFrame):
        pred_col = _find_col(trades_colmap, ("predicted_net_return", "predicted_return", "prediction", "y_pred"))
        scorable_col = _find_col(trades_colmap, ("model_scorable", "scorable"))
        selected_col = _find_col(trades_colmap, ("model_selected", "regression", "model_arm", "selected"))
        policy_col = _find_col(trades_colmap, ("policy", "arm", "rule_policy"))
        side_col = _find_col(trades_colmap, ("side", "direction"))
        decision_col = _find_col(trades_colmap, ("decision_time", "decision_ns", "entry_time"))
        if enabled and (pred_col is None or scorable_col is None or selected_col is None):
            audit.error("schema_missing", "trades.csv missing model prediction columns (predicted_net_return/model_scorable/model_selected)")
        if policy_col and side_col and decision_col:
            times = _parse_time_series(trades_df[decision_col], decision_col)
            policy_map = _policy_name_map(cfg["normalized_policies"])
            pred_arr = pd.to_numeric(trades_df[pred_col], errors="coerce").to_numpy(dtype=float) if pred_col else np.full(len(trades_df), np.nan)
            scorable_arr = trades_df[scorable_col].map(_truthy).to_numpy(dtype=bool) if scorable_col else np.zeros(len(trades_df), dtype=bool)
            selected_arr = trades_df[selected_col].map(_truthy).to_numpy(dtype=bool) if selected_col else np.zeros(len(trades_df), dtype=bool)
            threshold = float(cfg.get("prediction_threshold", 0.0))
            for idx, row in enumerate(trades_df.to_dict("records")):
                policy = policy_map.get(_norm(row.get(policy_col)), str(row.get(policy_col)))
                side_raw = row.get(side_col)
                try:
                    side = _normalize_side(side_raw)
                except Exception:
                    continue
                stamp = times.iloc[idx]
                if stamp is pd.NaT:
                    continue
                decision_ns = int(stamp.as_unit("ns").value)
                context = {
                    "file": "trades.csv",
                    "row": int(idx),
                    "policy": policy,
                    "side": side,
                    "decision_time": _ns_to_ts(decision_ns).isoformat(),
                }
                pred = pred_arr[idx]
                scorable = bool(scorable_arr[idx])
                selected = bool(selected_arr[idx])
                if policy != model_policy or not enabled:
                    if not _is_nan(pred) or scorable or selected:
                        audit.error("model_mask", "Non-model policy row has model prediction/selection", **context)
                    continue
                predictions_checked += 1
                pred_finite = math.isfinite(float(pred))
                if scorable != pred_finite:
                    audit.error("model_mask", f"model_scorable {scorable} != isfinite(prediction) {pred_finite}", **context)
                expected_selected = scorable and pred > threshold
                if selected != expected_selected:
                    audit.error(
                        "model_mask",
                        f"model_selected {selected} != (model_scorable and pred>{threshold}) = {expected_selected}",
                        **context,
                    )
                if selected:
                    selected_by_side[side].add(decision_ns)
                    if decision_ns not in expected_scorable[side]:
                        audit.error(
                            "model_mask",
                            "model_selected row is outside independently expected fitted-fold test windows",
                            **context,
                        )
                if scorable:
                    scorable_observed_keys[side].add(decision_ns)
            for side in ("B", "S"):
                observed_keys = scorable_observed_keys[side]
                expected_keys = expected_scorable[side]
                missing = expected_keys - observed_keys
                extra = observed_keys - expected_keys
                if missing:
                    audit.error(
                        "model_scorable_mask",
                        f"{side} predictions missing for {len(missing)} expected fitted-fold candidates, e.g. {[_ns_to_ts(x).isoformat() for x in sorted(missing)[:5]]}",
                    )
                if extra:
                    audit.error(
                        "model_scorable_mask",
                        f"{side} predictions present for {len(extra)} non-fitted/out-of-fold candidates, e.g. {[_ns_to_ts(x).isoformat() for x in sorted(extra)[:5]]}",
                    )

    # Opportunities model columns (rule rows inherit primary model flags; controls have none).
    opportunities_info = opportunities_info or {}
    opp_df = opportunities_info.get("frame")
    opp_colmap = opportunities_info.get("colmap", {})
    if isinstance(opp_df, pd.DataFrame) and enabled:
        pred_col = _find_col(opp_colmap, ("predicted_net_return", "predicted_return", "prediction", "y_pred"))
        scorable_col = _find_col(opp_colmap, ("model_scorable", "scorable"))
        selected_col = _find_col(opp_colmap, ("model_selected", "regression", "model_arm", "selected"))
        rule_col = _find_col(opp_colmap, ("rule", "is_rule"))
        policy_col = _find_col(opp_colmap, ("policy", "arm", "rule_policy"))
        side_col = _find_col(opp_colmap, ("side", "direction"))
        decision_col = _find_col(opp_colmap, ("decision_time", "decision_ns", "entry_time"))
        if pred_col and scorable_col and selected_col and rule_col and policy_col and side_col and decision_col:
            times = _parse_time_series(opp_df[decision_col], decision_col)
            policy_map = _policy_name_map(cfg["normalized_policies"])
            pred_arr = pd.to_numeric(opp_df[pred_col], errors="coerce").to_numpy(dtype=float)
            scorable_arr = opp_df[scorable_col].map(_truthy).to_numpy(dtype=bool)
            selected_arr = opp_df[selected_col].map(_truthy).to_numpy(dtype=bool)
            rule_arr = opp_df[rule_col].map(_truthy).to_numpy(dtype=bool)
            threshold = float(cfg.get("prediction_threshold", 0.0))
            for idx, row in enumerate(opp_df.to_dict("records")):
                policy = policy_map.get(_norm(row.get(policy_col)), str(row.get(policy_col)))
                try:
                    side = _normalize_side(row.get(side_col))
                except Exception:
                    continue
                stamp = times.iloc[idx]
                if stamp is pd.NaT:
                    continue
                key_ns = int(stamp.as_unit("ns").value)
                is_rule = bool(rule_arr[idx])
                pred = pred_arr[idx]
                scorable = bool(scorable_arr[idx])
                selected = bool(selected_arr[idx])
                context = {
                    "file": "opportunities.csv",
                    "row": int(idx),
                    "policy": policy,
                    "side": side,
                    "decision_time": _ns_to_ts(key_ns).isoformat(),
                }
                if policy != model_policy or not is_rule:
                    if not _is_nan(pred) or scorable or selected:
                        audit.error("model_mask", "Control/non-model opportunity row has model prediction/selection", **context)
                    continue
                if scorable != math.isfinite(float(pred)):
                    audit.error("model_mask", "opportunity model_scorable != isfinite(prediction)", **context)
                if selected != (scorable and pred > threshold):
                    audit.error("model_mask", "opportunity model_selected differs from strict >0 mask", **context)
                if selected and key_ns not in selected_by_side[side]:
                    audit.error("model_mask", "selected opportunity row not selected in trades", **context)

    audit.checks["model"] = {
        "fits_checked": int(checked_fits),
        "fitted_count": int(fitted_count),
        "trade_prediction_rows_checked": int(predictions_checked),
        "selected_validation_by_side": {side: len(keys) for side, keys in selected_by_side.items()},
        "expected_scorable_by_side": {side: len(keys) for side, keys in expected_scorable.items()},
    }
    return {
        "expected_records": expected_records_by_side,
        "expected_scorable": expected_scorable,
        "selected_by_side": selected_by_side,
        "scorable_observed_keys": scorable_observed_keys,
        "fitted_count": fitted_count,
        "fits_checked": checked_fits,
        "predictions_checked": predictions_checked,
    }


def _summary_from_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    closed = [r for r in records if r["status"] == "closed" and math.isfinite(float(r["exit_net_return"]))]
    net = np.array([r["exit_net_return"] for r in closed], dtype=float) if closed else np.array([], dtype=float)
    r_values = np.array([r["r_return"] for r in closed], dtype=float) if closed else np.array([], dtype=float)
    holding = np.array([r["holding_hours"] for r in closed], dtype=float) if closed else np.array([], dtype=float)
    observed_holding = np.array(
        [r["observed_holding_hours"] for r in records if not _is_nan(r["observed_holding_hours"])], dtype=float
    )
    mae = np.array([r["mae_return"] for r in closed], dtype=float) if closed else np.array([], dtype=float)
    mfe = np.array([r["mfe_return"] for r in closed], dtype=float) if closed else np.array([], dtype=float)
    mae_r = np.array([r["mae_r"] for r in closed], dtype=float) if closed else np.array([], dtype=float)
    mfe_r = np.array([r["mfe_r"] for r in closed], dtype=float) if closed else np.array([], dtype=float)
    complete = bool(len(records) > 0 and all(r["status"] == "closed" for r in records))
    near_zero = int((np.abs(net) <= 1e-12).sum()) if len(net) else 0
    strong_wins = int((net > 1e-12).sum()) if len(net) else 0
    strong_losses = int((net < -1e-12).sum()) if len(net) else 0
    return {
        "alerts": len(records),
        "closed": len(closed),
        "right_censored": sum(1 for r in records if r["status"] == "right_censored"),
        "unfilled": sum(1 for r in records if r["status"] == "unfilled"),
        "complete": complete,
        "wins": int((net > 0).sum()) if len(net) else 0,
        "losses": int((net < 0).sum()) if len(net) else 0,
        "wins_strong": strong_wins,
        "losses_strong": strong_losses,
        "near_zero": near_zero,
        "mean_net_return": float(net.mean()) if (len(net) and complete) else None,
        "observed_mean_net_return": float(net.mean()) if len(net) else None,
        "mean_net_return_complete_only": float(net.mean()) if (len(net) and complete) else None,
        "median_net_return": float(np.median(net)) if len(net) else None,
        "mean_r_multiple": float(r_values.mean()) if len(r_values) else None,
        "median_r_multiple": float(np.median(r_values)) if len(r_values) else None,
        "mean_holding_hours": float(holding.mean()) if len(holding) else None,
        "mean_observed_holding_hours": float(observed_holding.mean()) if len(observed_holding) else None,
        "mean_mae_return": float(mae.mean()) if len(mae) else None,
        "mean_mfe_return": float(mfe.mean()) if len(mfe) else None,
        "mean_mae_r": float(mae_r.mean()) if len(mae_r) else None,
        "mean_mfe_r": float(mfe_r.mean()) if len(mfe_r) else None,
    }


def _compare_summary_fields(
    actual: Any,
    expected: dict[str, Any],
    fields: tuple[str, ...],
    context: dict[str, Any],
    audit: Audit,
) -> None:
    if not isinstance(actual, dict):
        return
    for field in fields:
        if field not in actual:
            continue
        observed = actual[field]
        exp = expected.get(field)
        if exp is None:
            if observed is not None:
                audit.error("summary_mismatch", f"{field}: expected null, got {observed!r}", **context)
            continue
        if isinstance(exp, (int, np.integer)) and not isinstance(exp, bool):
            try:
                observed_int = int(observed)
            except Exception:
                audit.error("summary_mismatch", f"{field}: observed {observed!r} != expected {exp!r}", **context)
                continue
            if (
                field in ("wins", "losses")
                and "near_zero" in expected
                and "wins_strong" in expected
                and "losses_strong" in expected
            ):
                near_zero = int(expected["near_zero"])
                if field == "wins":
                    low, high = int(expected["wins_strong"]), int(expected["wins_strong"]) + near_zero
                else:
                    low, high = int(expected["losses_strong"]), int(expected["losses_strong"]) + near_zero
                if not (low <= observed_int <= high):
                    audit.error(
                        "summary_mismatch",
                        f"{field}: observed {observed_int} outside near-zero tolerance [{low}, {high}] (expected {exp})",
                        **context,
                    )
            elif observed_int != int(exp):
                audit.error("summary_mismatch", f"{field}: observed {observed!r} != expected {exp!r}", **context)
        else:
            audit.compare_number(observed, exp, field, context, category="summary_mismatch")


def _audit_result_summaries(
    result: dict[str, Any],
    cfg: dict[str, Any],
    expected_rule: dict[str, dict[str, Any]],
    rule_outcomes: dict[tuple[str, str], dict[int, dict[str, Any]]],
    bucket_tables: dict[tuple[str, str], dict[str, Any]],
    model_info: dict[str, Any],
    audit: Audit,
) -> None:
    policies_result = result.get("policies") if isinstance(result.get("policies"), dict) else {}
    if not isinstance(policies_result, dict):
        audit.error("missing_results_stage", "results.json missing policies object")
        return
    model_policy = cfg["model_policy"]
    checked = 0
    for policy_name, policy in cfg["normalized_policies"].items():
        policy_res = policies_result.get(policy_name)
        if not isinstance(policy_res, dict):
            continue
        sides_res = policy_res.get("sides") if isinstance(policy_res.get("sides"), dict) else {}
        for side in ("B", "S"):
            side_res = sides_res.get(side)
            if not isinstance(side_res, dict):
                continue
            table = expected_rule[side]
            fold_mask = table["fold"] >= 0
            validation_keys = [
                int(ns) for ns, keep in zip(table["decision_ns"].tolist(), fold_mask.tolist()) if keep
            ]
            validation_records = [rule_outcomes[(policy_name, side)][ns] for ns in validation_keys]
            expected_rule_summary = _summary_from_records(validation_records)
            stage1 = side_res.get("stage1") if isinstance(side_res.get("stage1"), dict) else {}
            rule_actual = stage1.get("rule")
            context = {"file": "results.json", "policy": policy_name, "side": side, "section": "stage1.rule"}
            _compare_summary_fields(
                rule_actual,
                expected_rule_summary,
                (
                    "alerts", "closed", "right_censored", "complete", "wins", "losses",
                    "mean_net_return", "observed_mean_net_return", "median_net_return",
                    "mean_r_multiple", "median_r_multiple",
                    "mean_holding_hours", "mean_observed_holding_hours",
                    "mean_mae_return", "mean_mfe_return", "mean_mae_r", "mean_mfe_r",
                ),
                context,
                audit,
            )
            if isinstance(rule_actual, dict):
                # Compare matched-random summary built from independent buckets.
                matched_values = []
                for pos, keep in enumerate(fold_mask.tolist()):
                    if not keep:
                        continue
                    fold = int(table["fold"][pos])
                    phase = str(table["phase"][pos])
                    age_bucket = str(table["age_bucket"][pos])
                    bucket = bucket_tables[(policy_name, side)]["by_key"].get((fold, phase, age_bucket), {})
                    matched_values.append(bucket.get("matched_random_mean", float("nan")))
                matched_arr = np.array(matched_values, dtype=float)
                statuses = [rec["status"] for rec in validation_records]
                np.array(
                    [rec["exit_net_return"] if rec["status"] == "closed" else np.nan for rec in validation_records],
                    dtype=float,
                )
                complete_all = bool(len(validation_records) > 0 and all(s == "closed" for s in statuses) and np.isfinite(matched_arr).all())
                expected_random = {
                    "matched_complete": complete_all,
                    "unresolved_random_alerts": int(
                        len(validation_records) - int(np.isfinite(matched_arr).sum())
                    ),
                    "matched_mean": float(matched_arr.mean()) if complete_all else None,
                    "rule_alert_count": len(validation_records),
                    "buckets": len(bucket_tables[(policy_name, side)]["rows"]),
                }
                random_actual = stage1.get("random_controls")
                _compare_summary_fields(
                    random_actual,
                    expected_random,
                    ("matched_complete", "unresolved_random_alerts", "matched_mean", "rule_alert_count", "buckets"),
                    {**context, "section": "stage1.random_controls"},
                    audit,
                )
                if isinstance(random_actual, dict):
                    # Verify summary random_mean/matched_mean mirror if present.
                    if "random_mean" in random_actual:
                        _compare_summary_fields(
                            random_actual,
                            {"random_mean": expected_random["matched_mean"]},
                            ("random_mean",),
                            {**context, "section": "stage1.random_controls"},
                            audit,
                        )
                # Follow-up and cutoff inventory counts.
                followup_recs = [
                    rule_outcomes[(policy_name, side)][int(ns)]
                    for ns, per in zip(table["decision_ns"].tolist(), table["period"].tolist())
                    if per == "followup"
                ]
                followup_actual = result.get("followup", {}).get(f"{policy_name}:{side}") if isinstance(result.get("followup"), dict) else None
                if isinstance(followup_actual, dict):
                    for field, expected_value in (
                        ("entries", len(followup_recs)),
                        ("closed", sum(1 for r in followup_recs if r["status"] == "closed")),
                        ("right_censored", sum(1 for r in followup_recs if r["status"] == "right_censored")),
                    ):
                        if field in followup_actual and int(followup_actual[field]) != int(expected_value):
                            audit.error(
                                "summary_mismatch",
                                f"followup.{field}: observed {followup_actual[field]} != expected {expected_value}",
                                policy=policy_name,
                                side=side,
                            )
                cutoff_recs = [
                    rule_outcomes[(policy_name, side)][int(ns)]
                    for ns, per in zip(table["decision_ns"].tolist(), table["period"].tolist())
                    if per == "cutoff"
                ]
                cutoff_actual = result.get("cutoff_signals", {}).get(f"{policy_name}:{side}") if isinstance(result.get("cutoff_signals"), dict) else None
                if isinstance(cutoff_actual, dict):
                    for field, expected_value in (
                        ("entries", len(cutoff_recs)),
                        ("unfilled", sum(1 for r in cutoff_recs if r["status"] == "unfilled")),
                    ):
                        if field in cutoff_actual and int(cutoff_actual[field]) != int(expected_value):
                            audit.error(
                                "summary_mismatch",
                                f"cutoff_signals.{field}: observed {cutoff_actual[field]} != expected {expected_value}",
                                policy=policy_name,
                                side=side,
                            )
            if policy_name == model_policy and cfg.get("model_enabled", True):
                stage2 = side_res.get("stage2") if isinstance(side_res.get("stage2"), dict) else {}
                selected_keys = sorted(model_info.get("selected_by_side", {}).get(side, set()) & set(validation_keys))
                selected_records = [
                    rule_outcomes[(policy_name, side)][ns]
                    for ns in selected_keys
                    if ns in rule_outcomes[(policy_name, side)]
                ]
                expected_model_summary = _summary_from_records(selected_records)
                model_actual = stage2.get("model")
                context2 = {"file": "results.json", "policy": policy_name, "side": side, "section": "stage2.model"}
                _compare_summary_fields(
                    model_actual,
                    expected_model_summary,
                    (
                        "alerts", "closed", "right_censored", "complete", "wins", "losses",
                        "mean_net_return", "observed_mean_net_return", "median_net_return",
                        "mean_r_multiple", "median_r_multiple",
                        "mean_holding_hours", "mean_observed_holding_hours",
                        "mean_mae_return", "mean_mfe_return", "mean_mae_r", "mean_mfe_r",
                    ),
                    context2,
                    audit,
                )
                if int(stage2.get("model_entries", 0) or 0) != len(selected_keys):
                    audit.error(
                        "summary_mismatch",
                        f"stage2.model_entries {stage2.get('model_entries')} != selected validation count {len(selected_keys)}",
                        **context2,
                    )
                scorable_validation = len(model_info.get("scorable_observed_keys", {}).get(side, set()) & set(validation_keys))
                if "scorable_candidates" in stage2 and int(stage2["scorable_candidates"]) != scorable_validation:
                    audit.error(
                        "summary_mismatch",
                        f"stage2.scorable_candidates {stage2['scorable_candidates']} != {scorable_validation}",
                        **context2,
                    )
                if "scored_candidates_in_folds" in stage2:
                    expected_scored = len(model_info.get("expected_scorable", {}).get(side, set()) & set(validation_keys))
                    if int(stage2["scored_candidates_in_folds"]) != expected_scored:
                        audit.error(
                            "summary_mismatch",
                            f"stage2.scored_candidates_in_folds {stage2['scored_candidates_in_folds']} != {expected_scored}",
                            **context2,
                        )
            checked += 1
    audit.checks["result_summaries"] = {"policy_sides_checked": checked}


# ---------------------------------------------------------------------------
# Top-level orchestration and CLI
# ---------------------------------------------------------------------------

def audit_study(folder: Path, data_override: Path | None = None) -> dict[str, Any]:
    audit = Audit()
    extra: dict[str, Any] = {
        "study_folder": str(folder.resolve()),
        "auditor": "scripts/audit-ma-risk.py independent chronological nominal replay",
    }
    try:
        result = _load_results(folder, audit)
        if result is None:
            return audit.report(extra)
        extra["results_status"] = result.get("status")
        cfg = _load_study_config(result, audit)
        extra["config"] = _safe_json(
            {
                "start_inclusive": cfg.get("start_inclusive"),
                "end_exclusive": cfg.get("end_exclusive"),
                "fit_start": cfg.get("fit_start"),
                "validation_end": cfg.get("validation_end"),
                "followup_days": cfg.get("followup_days"),
                "costs": cfg["normalized_costs"],
                "policies": {
                    name: {k: v for k, v in pol.items() if not k.startswith("_")}
                    for name, pol in cfg["normalized_policies"].items()
                },
                "model_policy": cfg.get("model_policy"),
                "folds": cfg["folds"],
            }
        )
        data_path = _resolve_data_path(folder, result, data_override, audit)
        if data_path is None:
            return audit.report(extra)
        extra["data_path"] = str(data_path)
        raw = _read_table(data_path)
        start = cfg.get("start_inclusive")
        end = cfg.get("end_exclusive")
        market = MarketData(raw, start=start, end=end)
        if start is not None and end is not None:
            expected_dates = pd.date_range(_to_utc(start), _to_utc(end), freq=STEP, inclusive="left").as_unit("ns")
            if not market.dates.equals(expected_dates):
                audit.error(
                    "data_coverage",
                    f"Raw input after crop does not exactly cover continuous 15m [{_to_utc(start)}, {_to_utc(end)}): rows={len(market.dates)}",
                )
        if isinstance(result.get("data"), dict) and result["data"].get("sha256"):
            actual_sha = _sha256(data_path)
            if str(result["data"]["sha256"]).lower() != actual_sha.lower():
                audit.error(
                    "input_sha256",
                    f"Raw input sha256 {actual_sha} differs from results.data.sha256 {result['data']['sha256']}",
                )
        expected_rule = {
            side: _expected_rule_table(market, side, cfg["folds"], cfg) for side in ("B", "S")
        }
        extra["counts"] = {
            "expected_rule_crossings": {side: len(expected_rule[side]["key_set"]) for side in ("B", "S")},
            "feature_columns": len(market.feature_cols),
            "4h_bars": int(market.m),
            "15m_rows": int(market.n),
        }

        _audit_features(folder, market, expected_rule, cfg, audit)

        validation_candidates = {
            side: _expected_validation_candidates(market, side, cfg["folds"]) for side in ("B", "S")
        }
        policy_names = list(cfg["normalized_policies"])
        control_candidates = {
            side: {
                **validation_candidates[side],
                "key_set": validation_candidates[side]["key_set"] - expected_rule[side]["key_set"],
            }
            for side in ("B", "S")
        }
        sample_controls = _choose_control_samples(control_candidates, policy_names, target_total=1000)
        rule_outcomes, sample_outcomes, bucket_tables, replay_paths = _build_replay_cache(
            market,
            expected_rule,
            validation_candidates,
            cfg["normalized_policies"],
            cfg["normalized_costs"],
            sample_controls,
            audit,
        )
        extra["counts"]["independent_replay_paths"] = int(replay_paths)

        trades_info = _audit_trades(
            folder,
            market,
            expected_rule,
            rule_outcomes,
            bucket_tables,
            cfg["normalized_policies"],
            cfg,
            audit,
        )
        opportunities_info = _audit_opportunities(
            folder,
            result,
            market,
            expected_rule,
            validation_candidates,
            rule_outcomes,
            sample_outcomes,
            sample_controls,
            cfg["normalized_policies"],
            cfg,
            audit,
        )
        controls_info = _audit_random_controls(
            folder,
            bucket_tables,
            cfg["normalized_policies"],
            audit,
        )
        model_info = _audit_fits_and_predictions(
            result,
            cfg,
            expected_rule,
            rule_outcomes,
            trades_info,
            opportunities_info,
            audit,
        )
        _audit_result_summaries(
            result,
            cfg,
            expected_rule,
            rule_outcomes,
            bucket_tables,
            model_info,
            audit,
        )
        # File metadata rows checks.
        for key, csv_name in (
            ("trade_rows", "trades.csv"),
            ("feature_rows", "features.csv"),
            ("random_control_rows", "random_controls.csv"),
            ("opportunity_rows", "opportunities.csv"),
        ):
            if key in result and (folder / csv_name).is_file():
                try:
                    rows = len(pd.read_csv(folder / csv_name, usecols=[0]))
                except Exception:
                    continue
                if int(result[key]) != rows:
                    audit.error("results_count", f"results.{key}={result[key]} != {csv_name} rows {rows}")
        extra["counts"]["rule_rows_checked"] = int((trades_info or {}).get("checked", 0))
        extra["counts"]["feature_rows_checked"] = int(audit.checks.get("features", {}).get("checked", 0))
        extra["counts"]["control_paths_replayed"] = int(
            (controls_info or {}).get("control_paths_replayed", 0)
        )
        extra["counts"]["control_buckets_checked"] = int(
            (controls_info or {}).get("rows", 0)
        )
        if opportunities_info:
            extra["counts"]["opportunity_rule_rows_checked"] = int(opportunities_info.get("rule_rows_checked", 0))
            extra["counts"]["opportunity_control_rows_sampled_checked"] = int(
                opportunities_info.get("control_rows_checked", 0)
            )
        extra["counts"]["fit_records_checked"] = int(model_info.get("fits_checked", 0))
        extra["counts"]["fitted_models"] = int(model_info.get("fitted_count", 0))
        extra["counts"]["trades_prediction_rows_checked"] = int(model_info.get("predictions_checked", 0))
        extra["expectations"] = {
            "decisions": "4h close boundaries; entry at next 15m open same timestamp",
            "costs": "taker_fee 0.0005 per side + adverse slippage 0.0002 per side; fills adjust raw prices; fees in numerator",
            "initial_risk": "R0=min(atr_multiple*ATR14, stop_cap*entry_fill); r_return=net_return/(R0/entry_fill)",
            "entry_price_fields": "canonical trades entry_price/exit_price are fills; entry_raw_price/exit_raw_price are raw",
            "stop_priority": "gap open beyond stop first (exit_time=bar open), then intrabar trade high/low stop (exit_time=bar end), then 4h-close exits",
            "breakeven": "1.5R trigger activates following bar only; stop raw level yields zero net after fees and exit slippage",
            "ma_exit": "strict wrong-side 4h close (MA48 or MA144); next 15m open execution unless close_execution=True",
            "mae_mfe": "full high/low of exit bar (upper bound for intrabar exits), measured from actual entry fill and including exit fill",
            "censored": "right_censored stays unresolved: exit fields null/NaN, label_available_time NaT, observed_holding_hours and excursions to cutoff retained",
            "purge": "training uses closed outcomes with decision_time < origin and label_available_time < origin (strict, equality excluded)",
            "model_mask": "model_selected == isfinite(predicted_net_return) and predicted_net_return > 0.0 on the same rule rows",
        }
    except Exception as exc:
        audit.error(
            "audit_exception",
            f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
    return audit.report(extra)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Study output folder containing results.json and CSVs")
    parser.add_argument("--data", type=Path, default=None, help="Optional raw continuous 15m OHLCV feather/csv path")
    args = parser.parse_args()
    folder = args.folder
    if not folder.is_dir():
        print(f"error: study folder does not exist: {folder}", file=sys.stderr)
        raise SystemExit(2)
    report = audit_study(folder, args.data)
    try:
        (folder / "audit.json").write_text(json.dumps(_safe_json(report), indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"error: could not write audit.json: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(_safe_json(report), indent=2))
    raise SystemExit(0 if report.get("status") == "passed" else 1)


if __name__ == "__main__":
    main()
