"""BTC research exits on completed UTC hours. All reported returns are fractions."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from math import isfinite

import pandas as pd
import talib

from .candles import STEP, aggregate
from .rule_exit import ExitMarket
from .signals import ROUND_TRIP_FEE

HOUR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class HourlyExitPolicy:
    timeframe: str = "1h"
    ma_hours: int = 48
    momentum_hours: int | None = 3
    momentum_return_pct: float | None = 2.0
    momentum_atr_multiple: float | None = None
    atr_hours: int = 14

    def __post_init__(self):
        if self.timeframe != "1h":
            raise ValueError("Hourly exits require timeframe 1h")
        if type(self.ma_hours) is not int or self.ma_hours < 2:
            raise ValueError("ma_hours must be an integer of at least two")
        if type(self.atr_hours) is not int or not 2 <= self.atr_hours <= 100000:
            raise ValueError("atr_hours is outside the TA-Lib ATR period range")
        pct, multiple = self.momentum_return_pct, self.momentum_atr_multiple
        if self.momentum_hours is None:
            if pct is not None or multiple is not None:
                raise ValueError("MA-only exits cannot have a momentum threshold")
            return
        if type(self.momentum_hours) is not int or self.momentum_hours < 1:
            raise ValueError("momentum_hours must be a positive integer")
        if (pct is None) == (multiple is None):
            raise ValueError("Choose exactly one fixed percentage or ATR multiple")
        if pct is not None and (type(pct) not in (int, float) or not isfinite(pct) or not 0 <= pct < 100):
            raise ValueError("momentum_return_pct must be in [0, 100)")
        if multiple is not None and (
            type(multiple) not in (int, float) or not isfinite(multiple) or multiple <= 0
        ):
            raise ValueError("momentum_atr_multiple must be positive and finite")


def _hourly_atr(bars: pd.DataFrame, period: int) -> pd.Series:
    """Wilder ATR, restarting the seed after each break in the hourly bars."""
    out = pd.Series(index=bars.index, dtype=float)
    for _, part in bars.groupby(bars.index.to_series().diff().ne(HOUR).cumsum()):
        if len(part) > period:
            out.loc[part.index] = talib.ATR(
                *(part[key].to_numpy(dtype=float) for key in ("high", "low", "close")), timeperiod=period
            )
    return out


class HourlyExitMarket(ExitMarket):
    """Enter at the first hourly open at or after the signal candle closes."""

    version = "utc-hourly-ma-momentum-v2"

    def __init__(self, frame: pd.DataFrame, policy: HourlyExitPolicy, *, fee: float = ROUND_TRIP_FEE):
        super().__init__(frame, fee)
        self.policy = policy
        # Price the entry independently of whether the rest of its hour is complete.
        self.openings = frame.loc[frame.date.eq(frame.date.dt.floor(HOUR))].set_index("date").open
        # A missing hour invalidates both the path through it and the contiguous MA warmup.
        hours = pd.date_range(frame.date.iloc[0].floor(HOUR), self.cutoff.floor(HOUR) - HOUR, freq=HOUR)
        bars = aggregate(frame, "1h").set_index("date")
        self.closes = bars.close.reindex(hours)
        self.atr = _hourly_atr(bars, policy.atr_hours) if policy.momentum_atr_multiple is not None else None
        self.ma = self.closes.rolling(policy.ma_hours, min_periods=policy.ma_hours).mean()
        self.close_24h = self.closes.where(self.closes.rolling(24, min_periods=24).count().eq(24)).shift(-23)

    def _outcome(self, start: int, price: float, sign: int, atr: float) -> dict:
        """Check MA every hour and the best of the initial N closes exactly once."""
        closes, averages = self.closes.to_numpy(), self.ma.to_numpy()
        policy = self.policy
        best = None
        for i in range(start, len(closes)):
            close = closes[i]
            if not isfinite(close) or not isfinite(averages[i]):
                return {"status": "data_gap"}
            hours = i - start + 1
            reasons = []
            if sign * (close - averages[i]) < 0:
                reasons.append(("below_ma" if sign == 1 else "above_ma") + str(policy.ma_hours))
            if policy.momentum_hours is not None and hours <= policy.momentum_hours:
                if best is None or sign * (close - best) > 0:
                    best = close
                if hours == policy.momentum_hours:
                    # Equality is a failed breakout. Compare decimal prices before fees.
                    distance = (
                        Decimal(str(atr)) * Decimal(str(policy.momentum_atr_multiple))
                        if policy.momentum_atr_multiple is not None
                        else Decimal(str(price)) * Decimal(str(policy.momentum_return_pct)) / 100
                    )
                    if sign * (Decimal(str(best)) - Decimal(str(price))) <= distance:
                        reasons.append("initial_momentum_timeout")
            if reasons:
                gross = sign * (close - price) / price
                return {
                    "status": "closed",
                    "exit_time": self.closes.index[i] + HOUR,
                    "exit_price": close,
                    "exit_ma": averages[i],
                    "exit_reason": reasons[0],
                    "exit_reasons": reasons,
                    "holding_hours": hours,
                    "best_initial_return": sign * (best - price) / price if best is not None else None,
                    "exit_return": gross,
                    "exit_net_return": gross - self.fee,
                }
        return {
            "status": "right_censored",
            "mark_time": self.cutoff,
            "mark_price": self.last_close,
            "mark_return": sign * (self.last_close - price) / price,
        }

    def labels(self, dates: pd.Series, side: str) -> pd.DataFrame:
        """Input timestamps identify the start of the 15m signal candle."""
        sign = self.check_signals(dates, side)
        decision = dates + STEP
        entries = pd.DatetimeIndex(decision.dt.ceil(HOUR))
        prices = self.openings.reindex(entries)
        prior_hour = decision.dt.floor(HOUR) - HOUR
        signal_ma = self.ma.reindex(prior_hour).set_axis(dates.index)
        signal_atr = (
            self.atr.reindex(prior_hour).set_axis(dates.index)
            if self.atr is not None
            else pd.Series(0.0, index=dates.index)
        )
        starts = self.closes.index.searchsorted(entries)
        rows = []
        for entry, price, ma, atr, start in zip(entries, prices, signal_ma, signal_atr, starts, strict=True):
            if not isfinite(ma) or not isfinite(atr):
                rows.append({"status": "missing_warmup"})
            elif entry >= self.cutoff:
                rows.append({"status": "no_entry_session"})
            elif not isfinite(price):
                rows.append({"status": "untradable_entry"})
            else:
                outcome = self._outcome(start, price, sign, atr)
                rows.append(dict(outcome, entry_time=entry, entry_price=price))
        result = pd.DataFrame(
            rows,
            index=dates.index,
            columns=[
                "status",
                "entry_time",
                "entry_price",
                "exit_time",
                "exit_price",
                "exit_ma",
                "exit_reason",
                "exit_reasons",
                "holding_hours",
                "best_initial_return",
                "exit_return",
                "exit_net_return",
                "mark_time",
                "mark_price",
                "mark_return",
            ],
        )
        for key in ("entry_time", "exit_time", "mark_time"):
            result[key] = pd.to_datetime(result[key], utc=True)
        result["signal_ma"] = signal_ma
        if self.atr is not None:
            result["signal_atr"] = signal_atr
            result["momentum_threshold"] = signal_atr * self.policy.momentum_atr_multiple / result.entry_price
        result["exit_reasons"] = result.exit_reasons.map(
            lambda value: value if isinstance(value, list) else []
        )
        # The fixed 24h comparator is never used to select an alert or to train the regressor.
        close_24h = self.close_24h.reindex(entries).set_axis(dates.index)
        result["next_open_24h_net"] = sign * (close_24h - result.entry_price) / result.entry_price - self.fee
        return result
