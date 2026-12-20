"""Shared research market checks and the archived daily exit policy. Returns are fractions."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from math import isfinite

import numpy as np
import pandas as pd

from .candles import STEP, aggregate
from .signals import ROUND_TRIP_FEE

DAY = pd.Timedelta(days=1)
EXIT_VERSION = "utc-daily-rule-exit-v1"


@dataclass(frozen=True)
class ExitPolicy:
    volume_lookback: int = 5
    volume_multiple: float = 1.5
    timeout_days: int = 3
    timeout_return_pct: float = 3.0

    def __post_init__(self):
        for n in (self.volume_lookback, self.timeout_days):
            if type(n) is not int or n < 1:
                raise ValueError("Lookback and timeout must be positive integer days")
        for value in (self.volume_multiple, self.timeout_return_pct):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("Exit thresholds must be finite numbers")
        if self.volume_multiple <= 0 or not 0 <= self.timeout_return_pct < 100:
            raise ValueError("Expected positive volume multiple and return threshold in [0, 100)")


def side_sign(side: str) -> int:
    if side not in ("B", "S"):
        raise ValueError("Expected B or S")
    return 1 if side == "B" else -1


def tdx_exit(k: pd.Series, d: pd.Series, slope: pd.Series, side: str) -> pd.Series:
    """Reflect the long KDJ and MA20 slope conditions around 50 and 0 for shorts."""
    sign = side_sign(side)
    spread = sign * (d - k)
    direction = sign * slope
    return (
        spread.gt(0)
        & spread.shift().le(0)
        & ((d - 50) * sign).gt(15)
        & direction.lt(direction.rolling(3).mean())
        & direction.gt(1).rolling(3).sum().ge(1)
    ).fillna(False)


def daily_indicators(daily: pd.DataFrame, policy: ExitPolicy) -> pd.DataFrame:
    """Expects ordered, complete UTC days. The current day never enters its own volume reference."""
    bars = daily.copy()
    close = bars.close
    bars["ma25"] = close.rolling(25).mean()
    ma20 = close.rolling(20).mean()
    bars["j1"] = (ma20 / ma20.shift() - 1) * 100
    low = bars.low.rolling(5, min_periods=1).min()
    span = bars.high.rolling(5, min_periods=1).max() - low
    rsv = ((close - low) / span.replace(0, np.nan) * 100).fillna(0.0)
    bars["k"] = rsv.ewm(alpha=1 / 2, adjust=False).mean()
    bars["d"] = bars.k.ewm(alpha=1 / 3, adjust=False).mean()
    mean = bars.volume.shift().rolling(policy.volume_lookback).mean()
    volume = mean.gt(0) & bars.volume.ge(policy.volume_multiple * mean)
    for side in ("B", "S"):
        sign = side_sign(side)
        body = (close - bars.open) * sign
        update = volume & body.gt(0) & (close.diff() * sign).gt(0)
        bars[f"midpoint_{side}"] = ((bars.open + close) / 2).where(update)
        bars[f"tdx_{side}"] = tdx_exit(bars.k, bars.d, bars.j1, side)
    return bars


@dataclass
class ExitState:
    """One independent entry. Only actual, complete daily closes call observe."""

    side: str
    entry_day: pd.Timestamp
    entry_price: float
    policy: ExitPolicy
    midpoint: float | None = None
    timeout_checked: bool = False

    def observe(self, day, close, ma25, midpoint, tdx) -> tuple[str, ...]:
        age = (day - self.entry_day).days
        if age < 0:
            raise ValueError("Cannot observe a close before entry")
        if pd.notna(midpoint):
            self.midpoint = midpoint
        if age == 0:
            return ()
        sign = side_sign(self.side)
        reasons = []
        if pd.notna(ma25) and sign * (close - ma25) < 0:
            reasons.append("below_ma25" if sign == 1 else "above_ma25")
        if self.midpoint is not None and sign * (close - self.midpoint) < 0:
            reasons.append("below_volume_bull_midpoint" if sign == 1 else "above_volume_bear_midpoint")
        if not self.timeout_checked and age >= self.policy.timeout_days:
            self.timeout_checked = True
            # Decimal prices keep the exact threshold (e.g. 10.3 / 10) on the passing side.
            hurdle = Decimal(str(self.entry_price)) * (
                1 + sign * Decimal(str(self.policy.timeout_return_pct)) / 100
            )
            if sign * (Decimal(str(close)) - hurdle) < 0:
                reasons.append(
                    f"t{self.policy.timeout_days}_return_below_{self.policy.timeout_return_pct:g}pct"
                )
        if tdx:
            reasons.append("tdx_kdj_slope")
        return tuple(reasons)


class ExitMarket:
    """Market data bounds shared by hourly research and historical daily replays."""

    def __init__(self, frame: pd.DataFrame, fee: float):
        if type(fee) not in (int, float) or not isfinite(fee) or not 0 <= fee < 1:
            raise ValueError("Expected a round-trip fee fraction in [0, 1)")
        if frame.empty or not frame.date.is_monotonic_increasing or not frame.date.is_unique:
            raise ValueError("Expected ordered, unique UTC candles")
        if str(frame.date.dt.tz) != "UTC" or not frame.date.eq(frame.date.dt.floor(STEP)).all():
            raise ValueError("Expected 15-minute UTC opening times")
        prices = frame[["open", "high", "low", "close"]]
        if (
            not np.isfinite(prices).all().all()
            or (prices <= 0).any().any()
            or not np.isfinite(frame.volume).all()
            or frame.volume.lt(0).any()
        ):
            raise ValueError("Invalid OHLCV")
        self.fee = fee
        self.cutoff = frame.date.iloc[-1] + STEP
        self.last_close = float(frame.close.iloc[-1])

    def check_signals(self, dates: pd.Series, side: str) -> int:
        if (
            str(dates.dt.tz) != "UTC"
            or dates.isna().any()
            or not dates.eq(dates.dt.floor(STEP)).all()
            or (dates + STEP > self.cutoff).any()
        ):
            raise ValueError("Expected closed 15-minute UTC signal candles by the market cutoff")
        return side_sign(side)


class RuleExitMarket(ExitMarket):
    """Reproduce the daily study, including its next-day open and T+1 constraint."""

    version = EXIT_VERSION

    def __init__(self, frame: pd.DataFrame, policy: ExitPolicy, *, fee: float = ROUND_TRIP_FEE):
        super().__init__(frame, fee)
        self.policy = policy
        self.daily = daily_indicators(aggregate(frame, "1d"), policy)
        # An opening is known even if a later candle in the same day goes missing.
        self.openings = frame.loc[frame.date.eq(frame.date.dt.normalize())].set_index("date").open
        self._tables: dict[str, pd.DataFrame] = {}

    def _outcomes(self, side: str) -> pd.DataFrame:
        sign = side_sign(side)
        columns = ["date", "close", "ma25", f"midpoint_{side}", f"tdx_{side}"]
        bars = list(self.daily[columns].itertuples(index=False, name=None))
        starts = self.daily.date.searchsorted(self.openings.index)
        rows = []
        for (entry, price), start in zip(self.openings.items(), starts, strict=True):
            state = ExitState(side, entry, price, self.policy)
            row = dict(entry_price=price, status="right_censored", exit_reasons=())
            for i in range(start, len(bars)):
                day, close, ma25, midpoint, tdx = bars[i]
                if day == entry:
                    row["next_open_24h_net"] = sign * (close - price) / price - self.fee
                reasons = state.observe(day, close, ma25, midpoint, tdx)
                if reasons:
                    gross = sign * (close - price) / price
                    row.update(
                        status="closed",
                        exit_time=day + DAY,
                        exit_price=close,
                        holding_days=(day - entry).days + 1,
                        exit_reason=reasons[0],
                        exit_reasons=reasons,
                        exit_return=gross,
                        exit_net_return=gross - self.fee,
                    )
                    break
            else:
                row.update(
                    mark_time=self.cutoff,
                    mark_price=self.last_close,
                    mark_return=sign * (self.last_close - price) / price,
                )
            rows.append(row)
        table = pd.DataFrame(
            rows,
            index=self.openings.index,
            columns=[
                "entry_price",
                "status",
                "exit_time",
                "exit_price",
                "exit_reason",
                "exit_reasons",
                "holding_days",
                "exit_return",
                "exit_net_return",
                "mark_price",
                "mark_time",
                "mark_return",
                "next_open_24h_net",
            ],
        )
        for field in ("exit_time", "mark_time"):
            table[field] = pd.to_datetime(table[field], utc=True)
        table["exit_day"] = table.exit_time - DAY
        return table

    def labels(self, dates: pd.Series, side: str) -> pd.DataFrame:
        """'dates' are signal candle OPEN times, including 23:45 for the 00:00 decision."""
        self.check_signals(dates, side)
        if side not in self._tables:
            self._tables[side] = self._outcomes(side)
        entry = dates.dt.normalize() + DAY
        out = self._tables[side].reindex(pd.DatetimeIndex(entry)).set_axis(dates.index)
        out["entry_time"] = entry.where(out.entry_price.notna())
        out.loc[entry.ge(self.cutoff), "status"] = "no_entry_session"
        out.loc[out.status.isna(), "status"] = "untradable_entry"
        # Only require history known by the original decision. In particular a signal
        # before midnight must not need the remainder of its own day to be complete.
        ready = self.daily.loc[self.daily.ma25.notna(), "date"]
        warm = (dates + STEP).ge(ready.iloc[0] + DAY) if len(ready) else pd.Series(False, index=dates.index)
        out.loc[~warm, :] = None
        out.loc[~warm, "status"] = "missing_warmup"
        out["exit_reasons"] = out.exit_reasons.map(
            lambda value: list(value) if isinstance(value, tuple) else []
        )
        return out
