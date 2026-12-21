"""Nominal 15m/4h exit simulator with explicit costs, risks and conservative labels.

All returns are fractions of the entry fill price. Each signal is an independent
entry at a UTC 4h close / next 15m open instant. Prices are per unit with no
leverage and no funding.

Conventions:
- Entry fill is the decision bar open with adverse slippage.
- Initial gross risk distance D = min(atr_multiple * ATR, stop_cap * E) is fixed
  for every arm and remains the denominator of net R for the life of the trade.
- Stops fill at the bar open when the bar gaps through them, otherwise at the
  stop price on an intrabar touch. Adverse exit slippage is always applied.
- Intrabar stop exits conservatively timestamp exit_time and label_available_time
  at the 15m bar END because the touch instant is unknown. Next-open and gap
  exits are observable at the bar open.
- Excursions include the complete exit bar OHLC when intrabar stopped (upper
  bounds). Open exits exclude the exit bar's high/low/close range but include
  the exit fill. Right-censored outcomes keep excursions through the cutoff.
- MA/stagnation/max-holding signals at a 4h close execute at the next 15m open
  (the bar beginning at that close instant), unless close_execution legacy
  replay is enabled, in which case the observed close is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from .candles import STEP
from .rule_exit import side_sign

FOUR_HOURS = pd.Timedelta(hours=4)
BARS_PER_4H = 16
REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
RESULT_COLUMNS = (
    "status",
    "decision_time",
    "entry_time",
    "entry_price",
    "entry_raw_price",
    "exit_time",
    "label_available_time",
    "exit_price",
    "exit_raw_price",
    "exit_reason",
    "trigger_time",
    "holding_hours",
    "observed_holding_hours",
    "exit_net_return",
    "gross_return",
    "fee_return",
    "r_return",
    "initial_risk_price",
    "initial_risk_fraction",
    "initial_stop_price",
    "initial_risk_reference_only",
    "mae_return",
    "mfe_return",
    "mae_r",
    "mfe_r",
    "ambiguous_bars",
    "breakeven_armed",
    "breakeven_time",
    "gap_stop",
    "mark_time",
    "mark_price",
    "unrealized_return",
)
DATETIME_COLUMNS = (
    "decision_time",
    "entry_time",
    "exit_time",
    "label_available_time",
    "trigger_time",
    "breakeven_time",
    "mark_time",
)
BOOL_COLUMNS = ("initial_risk_reference_only", "breakeven_armed", "gap_stop")


def _finite_number(value: float, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _boolean(value: bool, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool")
    return value


def _positive_int(value: int, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


@dataclass(frozen=True)
class NominalCosts:
    """Per-side taker fee and adverse slippage fractions."""

    taker_fee: float = 0.0005
    slippage: float = 0.0002

    def __post_init__(self):
        for name in ("taker_fee", "slippage"):
            value = _finite_number(getattr(self, name), name)
            if not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")


@dataclass(frozen=True)
class NominalExitPolicy:
    """MA exit with optional hard stop, breakeven, stagnation and time exits."""

    ma: int = 48
    hard_stop: bool = False
    atr_multiple: float = 1.5
    stop_cap: float = 0.025
    breakeven_r: float | None = None
    stagnation_bars: int | None = None
    min_move_pct: float | None = None
    max_holding_bars: int | None = None
    close_execution: bool = False

    def __post_init__(self):
        _positive_int(self.ma, "ma", minimum=2)
        _boolean(self.hard_stop, "hard_stop")
        _boolean(self.close_execution, "close_execution")
        multiple = _finite_number(self.atr_multiple, "atr_multiple")
        if multiple <= 0:
            raise ValueError("atr_multiple must be positive")
        cap = _finite_number(self.stop_cap, "stop_cap")
        if not 0 < cap < 1:
            raise ValueError("stop_cap must be in (0, 1)")
        if self.breakeven_r is not None:
            if _finite_number(self.breakeven_r, "breakeven_r") <= 0:
                raise ValueError("breakeven_r must be positive")
        if (self.stagnation_bars is None) != (self.min_move_pct is None):
            raise ValueError("stagnation_bars and min_move_pct must be provided together")
        if self.stagnation_bars is not None:
            _positive_int(self.stagnation_bars, "stagnation_bars")
            move = _finite_number(self.min_move_pct, "min_move_pct")
            if not 0 <= move < 100:
                raise ValueError("min_move_pct must be in [0, 100)")
        if self.max_holding_bars is not None:
            _positive_int(self.max_holding_bars, "max_holding_bars")


def _validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Expected a pandas DataFrame")
    if any(column not in frame.columns for column in REQUIRED_COLUMNS):
        raise ValueError("Frame requires date, open, high, low, close and volume columns")
    if frame.empty:
        raise ValueError("Frame must not be empty")
    data = frame[list(REQUIRED_COLUMNS)].reset_index(drop=True)
    dates = data["date"]
    if not pd.api.types.is_datetime64_any_dtype(dates) or dates.isna().any():
        raise ValueError("Expected timezone-aware UTC candle dates without NaT")
    tz = dates.dt.tz
    if tz is None or str(tz) != "UTC":
        raise ValueError("Expected timezone-aware UTC candle dates")
    times = pd.DatetimeIndex(dates).as_unit("ns")
    if not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("Expected sorted, unique candle dates")
    if not (times == times.floor(STEP)).all():
        raise ValueError("Expected 15-minute aligned candle opening times")
    if len(times) > 1 and not (times.diff()[1:] == STEP).all():
        raise ValueError("Expected continuous 15-minute candles without gaps")
    prices = {}
    for column in ("open", "high", "low", "close", "volume"):
        series = data[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValueError(f"{column} must be numeric")
        values = series.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} must contain finite values")
        prices[column] = values
    if (
        (prices["open"] <= 0).any()
        or (prices["high"] <= 0).any()
        or (prices["low"] <= 0).any()
        or (prices["close"] <= 0).any()
    ):
        raise ValueError("OHLC prices must be positive")
    if (prices["volume"] < 0).any():
        raise ValueError("Volume must be non-negative")
    if (
        (prices["high"] < np.maximum(prices["open"], prices["close"])).any()
        or (prices["low"] > np.minimum(prices["open"], prices["close"])).any()
        or (prices["high"] < prices["low"]).any()
    ):
        raise ValueError("Invalid OHLC: high/low do not bound open and close")
    return data


def _breakeven_stop_price(entry_price: float, sign: int, fee: float, slippage: float) -> float:
    """Exact raw stop price whose non-gapped fill nets zero after costs.

    Solves sign * (P * (1 - sign * slippage) - E) - fee * (E + P * (1 - sign * slippage)) = 0.
    """
    exit_factor = 1 - sign * slippage
    return entry_price * (sign + fee) / ((sign - fee) * exit_factor)


def _empty_result(index: pd.Index) -> pd.DataFrame:
    out = pd.DataFrame(index=index)
    for column in RESULT_COLUMNS:
        if column in DATETIME_COLUMNS:
            out[column] = pd.Series(pd.NaT, index=index, dtype="datetime64[ns, UTC]")
        elif column in BOOL_COLUMNS:
            out[column] = pd.Series(False, index=index, dtype=bool)
        elif column == "ambiguous_bars":
            out[column] = pd.Series(0, index=index, dtype="int64")
        elif column in ("status", "exit_reason"):
            out[column] = pd.Series(None, index=index, dtype=object)
        else:
            out[column] = pd.Series(np.nan, index=index, dtype=float)
    return out


def _finalize(rows: list[dict], index: pd.Index) -> pd.DataFrame:
    if not rows:
        return _empty_result(index)
    out = pd.DataFrame(rows, index=index).reindex(columns=list(RESULT_COLUMNS))
    for column in DATETIME_COLUMNS:
        out[column] = pd.to_datetime(out[column], utc=True)
    for column in BOOL_COLUMNS:
        out[column] = out[column].astype(bool)
    out["ambiguous_bars"] = out["ambiguous_bars"].astype(int)
    return out


class NominalMarket:
    """Independent nominal labels for decisions on UTC 4h boundaries."""

    def __init__(
        self,
        frame: pd.DataFrame,
        policy: NominalExitPolicy = NominalExitPolicy(),
        costs: NominalCosts = NominalCosts(),
    ):
        if not isinstance(policy, NominalExitPolicy):
            raise ValueError("policy must be a NominalExitPolicy")
        if not isinstance(costs, NominalCosts):
            raise ValueError("costs must be a NominalCosts")
        data = _validate_frame(frame)
        self.policy = policy
        self.costs = costs
        self.times = pd.DatetimeIndex(data["date"]).as_unit("ns")
        self.opens = data["open"].to_numpy(dtype=np.float64)
        self.highs = data["high"].to_numpy(dtype=np.float64)
        self.lows = data["low"].to_numpy(dtype=np.float64)
        self.closes = data["close"].to_numpy(dtype=np.float64)
        self.cutoff = self.times[-1] + STEP
        self.last_close = float(self.closes[-1])
        self.ma_by_close = self._build_ma(data)

    def _build_ma(self, data: pd.DataFrame) -> pd.Series:
        """Rolling close MA over every complete UTC 4h candle in the frame."""
        buckets = self.times.floor(FOUR_HOURS)
        working = pd.DataFrame(
            {
                "_bucket": buckets,
                "open": data["open"].to_numpy(dtype=np.float64),
                "high": data["high"].to_numpy(dtype=np.float64),
                "low": data["low"].to_numpy(dtype=np.float64),
                "close": data["close"].to_numpy(dtype=np.float64),
                "volume": data["volume"].to_numpy(dtype=np.float64),
            }
        )
        grouped = working.groupby("_bucket", sort=True)
        sizes = grouped.size()
        complete = sizes.index[sizes.eq(BARS_PER_4H)]
        if len(complete) == 0:
            return pd.Series(dtype=np.float64, index=pd.DatetimeIndex([], tz="UTC", name="close_time"))
        bars = grouped.agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).loc[complete]
        close_times = pd.DatetimeIndex(bars.index).as_unit("ns") + FOUR_HOURS
        ma = bars["close"].astype(np.float64).rolling(self.policy.ma).mean()
        ma.index = close_times
        return ma

    def _validate_decisions(self, decisions: pd.Series) -> pd.DatetimeIndex:
        if not isinstance(decisions, pd.Series):
            raise ValueError("decisions must be a pandas Series")
        if not pd.api.types.is_datetime64_any_dtype(decisions):
            raise ValueError("decisions must contain UTC timestamps")
        if decisions.isna().any():
            raise ValueError("decisions must not contain NaT")
        tz = decisions.dt.tz
        if tz is None or str(tz) != "UTC":
            raise ValueError("decisions must be timezone-aware UTC")
        times = pd.DatetimeIndex(decisions).as_unit("ns")
        if not (times == times.floor(FOUR_HOURS)).all():
            raise ValueError("decisions must be exact UTC 4h close / next 15m open instants")
        if len(times) and (times < self.times[0]).any():
            raise ValueError("decision precedes the first frame candle")
        if len(times) and (times > self.cutoff).any():
            raise ValueError("decision is after the market cutoff")
        in_frame = times[times != self.cutoff]
        if len(in_frame):
            positions = self.times.searchsorted(in_frame)
            valid = (positions < len(self.times)) & (self.times[positions] == in_frame)
            if not valid.all():
                raise ValueError("decision instant does not match a frame candle")
        return times

    def _align_atr(self, decisions: pd.Series, atr: pd.Series) -> np.ndarray:
        if isinstance(atr, pd.Series):
            if atr.index.equals(decisions.index):
                aligned = atr
            elif isinstance(atr.index, pd.DatetimeIndex):
                if atr.index.has_duplicates:
                    raise ValueError("ATR index must not contain duplicates")
                aligned = atr.reindex(pd.DatetimeIndex(decisions))
            else:
                if len(atr) != len(decisions):
                    raise ValueError("ATR must align with decisions")
                aligned = atr
            try:
                values = aligned.to_numpy(dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("ATR must be numeric") from exc
        else:
            try:
                values = np.asarray(atr, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError("ATR must be numeric") from exc
            if values.ndim != 1:
                raise ValueError("ATR must be one-dimensional")
        if len(values) != len(decisions):
            raise ValueError("ATR must align with decisions")
        if len(values) and (not np.isfinite(values).all() or (values <= 0).any()):
            raise ValueError("ATR must be finite and positive at every decision")
        return values

    def _base_row(self, decision: pd.Timestamp) -> dict:
        return {
            "status": None,
            "decision_time": decision,
            "entry_time": pd.NaT,
            "entry_price": np.nan,
            "entry_raw_price": np.nan,
            "exit_time": pd.NaT,
            "label_available_time": pd.NaT,
            "exit_price": np.nan,
            "exit_raw_price": np.nan,
            "exit_reason": None,
            "trigger_time": pd.NaT,
            "holding_hours": np.nan,
            "observed_holding_hours": np.nan,
            "exit_net_return": np.nan,
            "gross_return": np.nan,
            "fee_return": np.nan,
            "r_return": np.nan,
            "initial_risk_price": np.nan,
            "initial_risk_fraction": np.nan,
            "initial_stop_price": np.nan,
            "initial_risk_reference_only": not self.policy.hard_stop,
            "mae_return": np.nan,
            "mfe_return": np.nan,
            "mae_r": np.nan,
            "mfe_r": np.nan,
            "ambiguous_bars": 0,
            "breakeven_armed": False,
            "breakeven_time": pd.NaT,
            "gap_stop": False,
            "mark_time": pd.NaT,
            "mark_price": np.nan,
            "unrealized_return": np.nan,
        }

    def _label(self, decision: pd.Timestamp, sign: int, atr: float) -> dict:
        policy = self.policy
        fee = float(self.costs.taker_fee)
        slip = float(self.costs.slippage)
        row = self._base_row(decision)
        if decision == self.cutoff:
            row["status"] = "unfilled"
            return row
        start = int(self.times.searchsorted(decision))
        entry_raw = float(self.opens[start])
        entry_price = entry_raw * (1 + sign * slip)
        risk_price = min(float(policy.atr_multiple) * atr, float(policy.stop_cap) * entry_price)
        risk_fraction = risk_price / entry_price
        initial_stop = entry_price - sign * risk_price
        row.update(
            entry_time=self.times[start],
            entry_price=entry_price,
            entry_raw_price=entry_raw,
            initial_risk_price=risk_price,
            initial_risk_fraction=risk_fraction,
            initial_stop_price=initial_stop,
        )
        be_raw = (
            _breakeven_stop_price(entry_price, sign, fee, slip)
            if policy.breakeven_r is not None
            else None
        )
        active_stop = initial_stop if policy.hard_stop else None
        active_reason = "hard_stop" if policy.hard_stop else None
        breakeven_armed = False
        breakeven_time = None
        ambiguous_bars = 0
        pending_reason = None
        pending_trigger = None
        favorable_closes: list[float] = []
        exit_info = None
        total = len(self.times)
        for j in range(start, total):
            timestamp = self.times[j]
            bar_open = float(self.opens[j])
            bar_high = float(self.highs[j])
            bar_low = float(self.lows[j])
            bar_close = float(self.closes[j])
            bar_end = timestamp + STEP
            if active_stop is not None:
                gapped = (bar_open <= active_stop) if sign == 1 else (bar_open >= active_stop)
                if gapped:
                    exit_info = {
                        "raw": bar_open,
                        "reason": active_reason,
                        "exit_time": timestamp,
                        "label_time": timestamp,
                        "trigger_time": timestamp,
                        "gap_stop": True,
                        "bar": j,
                        "mode": "open",
                    }
                    break
            if pending_reason is not None:
                exit_info = {
                    "raw": bar_open,
                    "reason": pending_reason,
                    "exit_time": timestamp,
                    "label_time": timestamp,
                    "trigger_time": pending_trigger,
                    "gap_stop": False,
                    "bar": j,
                    "mode": "open",
                }
                break
            if active_stop is not None:
                touched = (bar_low <= active_stop) if sign == 1 else (bar_high >= active_stop)
                if touched:
                    exit_info = {
                        "raw": active_stop,
                        "reason": active_reason,
                        "exit_time": bar_end,
                        "label_time": bar_end,
                        "trigger_time": timestamp,
                        "gap_stop": False,
                        "bar": j,
                        "mode": "intrabar",
                    }
                    break
            if be_raw is not None and not breakeven_armed:
                trigger_level = entry_price + sign * float(policy.breakeven_r) * risk_price
                reached = (bar_high >= trigger_level) if sign == 1 else (bar_low <= trigger_level)
                if reached:
                    breakeven_armed = True
                    breakeven_time = bar_end
                    protective_hit = (bar_low <= be_raw) if sign == 1 else (bar_high >= be_raw)
                    if protective_hit:
                        ambiguous_bars += 1
                    active_stop = be_raw
                    active_reason = "breakeven"
            if bar_end == bar_end.floor(FOUR_HOURS):
                elapsed = j - start + 1
                if elapsed % BARS_PER_4H == 0:
                    bar_count = elapsed // BARS_PER_4H
                    favorable_closes.append(bar_close)
                    reasons = []
                    ma_value = float(self.ma_by_close.get(bar_end, np.nan))
                    if np.isfinite(ma_value):
                        if (sign == 1 and bar_close < ma_value) or (sign == -1 and bar_close > ma_value):
                            reasons.append("ma")
                    if policy.stagnation_bars is not None and bar_count == policy.stagnation_bars:
                        max_move = max(sign * (value - entry_price) for value in favorable_closes)
                        threshold = entry_price * float(policy.min_move_pct) / 100.0
                        if max_move <= threshold + np.spacing(entry_price):
                            reasons.append("stagnation")
                    if policy.max_holding_bars is not None and bar_count == policy.max_holding_bars:
                        reasons.append("max_holding")
                    if reasons:
                        reason = reasons[0]
                        if policy.close_execution:
                            exit_info = {
                                "raw": bar_close,
                                "reason": reason,
                                "exit_time": bar_end,
                                "label_time": bar_end,
                                "trigger_time": bar_end,
                                "gap_stop": False,
                                "bar": j,
                                "mode": "close",
                            }
                            break
                        pending_reason = reason
                        pending_trigger = bar_end
        if exit_info is None:
            row.update(
                status="right_censored",
                observed_holding_hours=float((self.cutoff - row["entry_time"]) / pd.Timedelta(hours=1)),
                breakeven_armed=breakeven_armed,
                breakeven_time=breakeven_time,
                ambiguous_bars=ambiguous_bars,
                mark_time=self.cutoff,
                mark_price=self.last_close,
                unrealized_return=sign * (self.last_close - entry_price) / entry_price,
            )
            low_min = float(self.lows[start:].min())
            high_max = float(self.highs[start:].max())
            self._set_excursions(row, sign, entry_price, risk_price, low_min, high_max)
            return row
        exit_raw = float(exit_info["raw"])
        exit_price = exit_raw * (1 - sign * slip)
        exit_time = exit_info["exit_time"]
        gross_return = sign * (exit_price - entry_price) / entry_price
        fee_return = fee * (entry_price + exit_price) / entry_price
        exit_net_return = gross_return - fee_return
        row.update(
            status="closed",
            exit_time=exit_time,
            label_available_time=exit_info["label_time"],
            exit_price=exit_price,
            exit_raw_price=exit_raw,
            exit_reason=exit_info["reason"],
            trigger_time=exit_info["trigger_time"],
            holding_hours=float((exit_time - row["entry_time"]) / pd.Timedelta(hours=1)),
            observed_holding_hours=float((exit_time - row["entry_time"]) / pd.Timedelta(hours=1)),
            exit_net_return=exit_net_return,
            gross_return=gross_return,
            fee_return=fee_return,
            r_return=exit_net_return * entry_price / risk_price,
            breakeven_armed=breakeven_armed,
            breakeven_time=breakeven_time,
            ambiguous_bars=ambiguous_bars,
            gap_stop=bool(exit_info["gap_stop"]),
        )
        exit_bar = exit_info["bar"]
        if exit_info["mode"] in ("intrabar", "close"):
            low_min = float(self.lows[start : exit_bar + 1].min())
            high_max = float(self.highs[start : exit_bar + 1].max())
            low_min = min(low_min, exit_price)
            high_max = max(high_max, exit_price)
        elif exit_bar > start:
            low_min = min(float(self.lows[start:exit_bar].min()), exit_price)
            high_max = max(float(self.highs[start:exit_bar].max()), exit_price)
        else:
            low_min = high_max = exit_price
        self._set_excursions(row, sign, entry_price, risk_price, low_min, high_max)
        return row

    @staticmethod
    def _set_excursions(
        row: dict, sign: int, entry_price: float, risk_price: float, low_min: float, high_max: float
    ) -> None:
        adverse_price = low_min if sign == 1 else high_max
        favorable_price = high_max if sign == 1 else low_min
        adverse_distance = max(0.0, sign * (entry_price - adverse_price))
        favorable_distance = max(0.0, sign * (favorable_price - entry_price))
        row.update(
            mae_return=adverse_distance / entry_price,
            mfe_return=favorable_distance / entry_price,
            mae_r=adverse_distance / risk_price,
            mfe_r=favorable_distance / risk_price,
        )

    def labels(self, decisions: pd.Series, side: str, atr: pd.Series) -> pd.DataFrame:
        sign = side_sign(side)
        times = self._validate_decisions(decisions)
        atr_values = self._align_atr(decisions, atr)
        if len(times) == 0:
            return _empty_result(decisions.index)
        rows = [
            self._label(decision, sign, float(atr_value))
            for decision, atr_value in zip(times, atr_values, strict=True)
        ]
        return _finalize(rows, decisions.index)
