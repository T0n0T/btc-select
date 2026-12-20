"""BTC linear perpetual research labels. All prices and cash flows are per BTC."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from .candles import STEP
from .rule_exit import ExitMarket, side_sign

SETTLEMENT = pd.Timedelta(hours=8)
FOUR_HOURS = pd.Timedelta(hours=4)


@dataclass(frozen=True)
class IsolatedRisk:
    leverage: float = 20
    maintenance_rate: float = 0.004
    taker_fee: float = 0.0005

    def __post_init__(self):
        if any(
            type(v) not in (float, int) or not isfinite(v)
            for v in (self.leverage, self.maintenance_rate, self.taker_fee)
        ):
            raise ValueError("Expected finite leverage and fee parameters")
        if (
            self.leverage < 1
            or self.maintenance_rate < 0
            or self.taker_fee < 0
            or self.maintenance_rate + self.taker_fee >= 1 / self.leverage
        ):
            raise ValueError("Initial margin must exceed maintenance margin and closing fee")

    def liquidation_price(self, entry, side, funding_paid=0.0):
        """Isolated collateral excludes the separately paid opening fee."""
        sign = side_sign(side)
        margin = entry / self.leverage - funding_paid
        return (entry - sign * margin) / (1 - sign * (self.maintenance_rate + self.taker_fee))


@dataclass(frozen=True)
class TrendExit:
    period: str = "4h"
    ma: int = 24
    stagnation_bars: int | None = None
    min_move_pct: float | None = None

    def __post_init__(self):
        if self.period not in ("1h", "4h") or type(self.ma) is not int or self.ma < 2:
            raise ValueError("Expected a 1h or 4h MA with a period of at least two bars")
        n, move = self.stagnation_bars, self.min_move_pct
        if n is None and move is None:
            return
        if (
            type(n) is not int
            or n < 1
            or type(move) not in (int, float)
            or not isfinite(move)
            or not 0 <= move < 100
        ):
            raise ValueError("Stagnation needs a positive number of bars and a move in [0, 100)")


class IsolatedMarket(ExitMarket):
    """Every signal is independently filled at the next 15m open, on a UTC 4h boundary.

    Mark extrema have priority over a simultaneous closing signal. Liquidation
    timestamps denote the first time the entire triggering 15m bar was observable.
    """

    def __init__(self, frame, marks, rates, policy: TrendExit, risk: IsolatedRisk):
        super().__init__(frame, 2 * risk.taker_fee)
        self.risk, self.policy = risk, policy
        self.times = pd.DatetimeIndex(frame.date).as_unit("ns")
        if (
            not self.times.equals(pd.DatetimeIndex(marks.date).as_unit("ns"))
            or not frame.date.diff().iloc[1:].eq(STEP).all()
        ):
            raise ValueError("Expected uninterrupted, aligned 15m trade and mark candles")
        for candles in (frame, marks):
            values = candles[["open", "high", "low", "close"]]
            if (
                not np.isfinite(values).all().all()
                or (values <= 0).any().any()
                or (candles.low > values[["open", "close"]].min(axis=1)).any()
                or (candles.high < values[["open", "close"]].max(axis=1)).any()
            ):
                raise ValueError("Invalid trade or mark OHLC")
        self.opens, self.closes = frame.open.to_numpy(), frame.close.to_numpy()
        self.extrema = {"B": marks.low.to_numpy(), "S": marks.high.to_numpy()}
        # Settlements at entry and normal exit are excluded. Approximate the
        # settlement mark by the opening mark at that instant.
        expected = self.times[1:][self.times[1:].floor(SETTLEMENT) == self.times[1:]]
        actual = rates.loc[(rates.index > self.times[0]) & (rates.index < self.cutoff)]
        if not actual.index.as_unit("ns").equals(expected) or not np.isfinite(actual).all():
            raise ValueError("Missing, duplicate or unexpected BTC 8h funding settlements")
        self.funding = np.cumsum(actual.reindex(self.times, fill_value=0).to_numpy() * marks.open.to_numpy())
        self.stride = pd.Timedelta(policy.period) // STEP
        # Positions are exclusive stops into the original 15m series.
        ends = self.times + STEP
        self.stops = np.flatnonzero(ends == ends.floor(policy.period)) + 1
        self.stops = self.stops[self.stops >= self.stride]
        prices = self.closes[self.stops - 1]
        ma = pd.Series(prices).rolling(policy.ma).mean().to_numpy()
        self.breaks = {"B": self.stops[prices < ma], "S": self.stops[prices > ma]}

    def _outcome(self, start, side):
        if start == len(self.times):
            return dict(status="unfilled")
        entry = float(self.opens[start])
        sign = side_sign(side)
        breaks = self.breaks[side]
        i = breaks.searchsorted(start, side="right")
        stop = breaks[i] if i < len(breaks) else len(self.times)
        reasons = ["ma"] if i < len(breaks) else []
        n = self.policy.stagnation_bars
        if n is not None and (check := start + n * self.stride) <= stop:
            closed = self.closes[start + self.stride - 1 : check : self.stride]
            # Compare price differences to avoid treating 101/100 - 1 as strictly > 1%.
            move = (sign * (closed - entry)).max()
            threshold = entry * self.policy.min_move_pct / 100
            if move <= threshold + np.spacing(entry):
                reasons = (reasons if check == stop else []) + ["stagnation"]
                stop = check
        paid = sign * (self.funding[start:stop] - self.funding[start])
        lines = self.risk.liquidation_price(entry, side, paid)
        adverse = self.extrema[side][start:stop]
        breaches = np.flatnonzero(sign * (adverse - lines) <= 0)
        liquidated = bool(len(breaches))
        if liquidated:
            stop = start + breaches[0] + 1
            reasons = ["liquidation"]
        held = stop - start
        cost = float(paid[held - 1])
        row = dict(
            entry_price=entry,
            entry_time=self.times[start],
            initial_liquidation_price=lines[0],
            last_liquidation_price=lines[held - 1],
            funding_cost=cost / entry,
            holding_hours=held / 4,
            exit_reasons=tuple(reasons),
            liquidated=liquidated,
        )
        if not reasons:
            return dict(row, status="right_censored", mark_time=self.cutoff, mark_price=self.last_close)
        fee, margin = self.risk.taker_fee, 1 / self.risk.leverage
        if liquidated:
            # Assume all posted collateral is lost. Funding already affected the
            # residual margin and trigger. Do not subtract it again or invent a fill.
            net = -margin - fee
            row.update(trigger_start=self.times[stop - 1], trigger_extreme=adverse[held - 1])
        else:
            price = self.closes[stop - 1]
            net = (sign * (price - entry) - fee * (entry + price) - cost) / entry
            row["exit_price"] = price
        # A secondary training target, never an entry feature. No close from a
        # liquidation bar or incomplete 4h interval enters this excursion.
        completed = self.closes[start + 15 : stop - int(liquidated) : 16]
        best = np.max(sign * (completed - entry), initial=0.0) / entry
        return dict(
            row,
            status="closed",
            exit_time=self.times[stop - 1] + STEP,
            exit_reason=reasons[0],
            exit_net_return=net,
            collateral_return=net / (margin + fee),
            best_4h_return=best,
        )

    def labels(self, dates, side):
        self.check_signals(dates, side)
        entries = dates + STEP
        if not entries.eq(entries.dt.floor(FOUR_HOURS)).all() or (dates < self.times[0]).any():
            raise ValueError("Expected in-range signals at completed UTC 4h closes")
        starts = self.times.searchsorted(entries)
        rows = [self._outcome(int(start), side) for start in starts]
        out = pd.DataFrame(rows, index=dates.index)
        for name in ("entry_time", "exit_time", "trigger_start", "mark_time"):
            out[name] = pd.to_datetime(out.get(name, pd.Series(index=dates.index, dtype=float)), utc=True)
        for name in ("exit_net_return", "collateral_return", "best_4h_return", "exit_price", "entry_price"):
            if name not in out:
                out[name] = np.nan
        for name in ("status", "exit_reason", "liquidated"):
            if name not in out:
                out[name] = None
        return out
