"""Offline execution of fixed 4h B2 signals on confirmed 15-minute trade bars."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .b2_research import BAR, B2Params, compute_b2_features
from .candles import COLUMNS, STEP, aggregate

TRAIN_CUTOFF = pd.Timestamp("2025-01-01T00:00:00Z")
INITIAL_RISK_ATR = 1.5
FEE_RATE = 0.0005
SLIPPAGE = 0.0002
STEPS_PER_BAR = int(BAR / STEP)


@dataclass(frozen=True)
class B2ExitPolicy:
    name: str
    max_bars: int
    close_below: str | None = None
    hard_stop: bool = False
    trail_atr: float | None = None
    target_r: float | None = None

    def __post_init__(self) -> None:
        if not self.name or type(self.max_bars) is not int or self.max_bars < 1:
            raise ValueError("A named policy needs a positive integer holding cap")
        if self.close_below not in {None, "st_l", "lt_r"}:
            raise ValueError("Unsupported close-based exit")
        if (self.target_r is not None and not self.hard_stop) or (
            self.trail_atr is not None and self.hard_stop
        ):
            raise ValueError("A target requires a hard stop, which is separate from trailing")
        for value in (self.trail_atr, self.target_r):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError("Trail and target multiples must be positive and finite")


def declared_exit_policies() -> tuple[B2ExitPolicy, ...]:
    """The ten predefined policies. Only the exit logic changes."""
    return (
        B2ExitPolicy("hold_6_baseline", 6),
        B2ExitPolicy("hold_3", 3),
        B2ExitPolicy("hold_9", 9),
        B2ExitPolicy("hold_12", 12),
        B2ExitPolicy("st_l_next_open_cap12", 12, close_below="st_l"),
        B2ExitPolicy("lt_r_next_open_cap12", 12, close_below="lt_r"),
        B2ExitPolicy("atr_trail_2p5_cap12", 12, trail_atr=2.5),
        B2ExitPolicy("stop_1p5atr_plus_st_l_cap12", 12, close_below="st_l", hard_stop=True),
        B2ExitPolicy("bracket_2r_1r_cap12", 12, hard_stop=True, target_r=2.0),
        B2ExitPolicy("bracket_3r_1r_cap12", 12, hard_stop=True, target_r=3.0),
    )


def utc_timestamp(value) -> pd.Timestamp:
    instant = pd.Timestamp(value)
    if pd.isna(instant) or instant.tzinfo is None:
        raise ValueError("An explicit timezone-aware timestamp is required")
    return instant.tz_convert("UTC")


def validate_execution_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject holes, ambiguous timestamps or invalid prices before aggregation."""
    bars = frame[COLUMNS].copy().reset_index(drop=True)
    if bars.empty:
        raise ValueError("No 15-minute trade bars")
    dates = pd.DatetimeIndex(bars.date)
    if dates.tz is None or dates.hasnans:
        raise ValueError("15-minute timestamps must be timezone-aware and nonmissing")
    dates = dates.tz_convert("UTC").as_unit("ns")
    expected = pd.date_range(dates[0], periods=len(dates), freq=STEP)
    if dates[0] != dates[0].floor(BAR) or len(dates) % STEPS_PER_BAR or not dates.equals(expected):
        raise ValueError("Continuous 15-minute trade bars must span whole UTC 4h periods")
    values = bars[COLUMNS[1:]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError("Trade bars contain invalid prices or volume")
    if (values[:, 1] < values[:, [0, 2, 3]].max(axis=1)).any() or (
        values[:, 2] > values[:, [0, 1, 3]].min(axis=1)
    ).any():
        raise ValueError("Invalid OHLC bounds")
    bars["date"] = dates
    bars[COLUMNS[1:]] = values
    return bars


class B2ExitMarket:
    def __init__(self, execution: pd.DataFrame, *, fee: float = FEE_RATE, slippage: float = SLIPPAGE):
        if not 0 <= fee < 1 or not 0 <= slippage < 1:
            raise ValueError("Fees and slippage must be in [0, 1)")
        self.execution = validate_execution_bars(execution)
        self.dates = pd.DatetimeIndex(self.execution.date)
        self.bars = aggregate(self.execution, "4h")
        self.cutoff = self.dates[-1] + STEP
        self.features = compute_b2_features(self.bars, B2Params())
        self.atr = (self.features.atr14_pct * self.bars.close.shift() / 100.0).to_numpy(float)
        self.opens, self.highs, self.lows, self.closes = self.execution[["open", "high", "low", "close"]].to_numpy().T
        self.fee = fee
        self.slippage = slippage

    def signal_indices(self, start, end) -> np.ndarray:
        times = self.bars.date + BAR
        return np.flatnonzero(self.features.cur_b2 & times.ge(start) & times.lt(end))

    def end_index(self, end) -> int:
        end = utc_timestamp(end)
        if end != end.floor(BAR) or not self.dates[0] < end <= self.cutoff:
            raise ValueError("Replay end must be an available UTC 4h boundary")
        return int(self.dates.searchsorted(end))

    def path(self, signal: int, policy: B2ExitPolicy, *, end: int) -> dict:
        """Simulate a single opportunity, including those a portfolio might skip."""
        first = (signal + 1) * STEPS_PER_BAR
        if not 0 <= signal < len(self.bars) or not 0 < end <= len(self.dates) or first > end:
            raise ValueError("Signal and replay boundary must align")
        decision = self.bars.date.iloc[signal] + BAR
        atr = self.atr[signal]
        row = dict(
            policy=policy.name, decision_time=decision, phase=self.features.phase.iloc[signal],
            status="unfilled", entry_time=pd.NaT, exit_time=pd.NaT, label_available_time=pd.NaT,
            exit_reason="unfilled", exit_timing="", entry_raw_price=np.nan, entry_fill_price=np.nan,
            exit_raw_price=np.nan, exit_fill_price=np.nan, gross_return=np.nan, net_return=np.nan,
            slippage_return=np.nan, fee_return=np.nan, fee_rate_per_side=self.fee, slippage_per_side=self.slippage,
            initial_risk_price=np.nan, initial_risk_fraction=np.nan, initial_stop_price=np.nan,
            initial_risk_reference_only=not policy.hard_stop, target_price=np.nan, planned_stop_net_r=np.nan,
            r_return=np.nan, mae_return=np.nan, mae_worst_return=np.nan, mfe_return=np.nan, mfe_best_return=np.nan,
            holding_hours_lower=np.nan, holding_hours_upper=np.nan, mark_return=np.nan,
            ambiguous_bars=0, gap_stop=False, pending_exit_reason="", period_purged=False,
        )
        if first == end:
            return row
        if not np.isfinite(atr) or atr <= 0:
            raise ValueError(f"ATR unavailable at {decision}")

        entry_raw = self.opens[first]
        fill = entry_raw * (1 + self.slippage)
        r0 = INITIAL_RISK_ATR * atr
        risk_fraction = r0 / fill
        initial_stop = fill - (r0 if policy.hard_stop else policy.trail_atr * atr) if (
            policy.hard_stop or policy.trail_atr is not None
        ) else np.nan
        if initial_stop <= 0:
            raise ValueError(f"Initial stop must be positive at {decision}")
        target = fill + policy.target_r * r0 if policy.target_r is not None else np.nan
        unit_cost = fill * (1 + self.fee)
        sell_multiplier = (1 - self.slippage) * (1 - self.fee)
        row.update(
            entry_time=decision, entry_raw_price=entry_raw, entry_fill_price=fill, target_price=target,
            initial_risk_price=r0, initial_risk_fraction=risk_fraction, initial_stop_price=initial_stop,
            planned_stop_net_r=(initial_stop * sell_multiplier / unit_cost - 1) / risk_fraction,
        )

        observed_low = min(fill, entry_raw)
        observed_high = max(fill, entry_raw)
        lowest_possible = observed_low
        highest_possible = observed_high
        stop = initial_stop
        cap = first + policy.max_bars * STEPS_PER_BAR
        reason = ""
        exit_timing = "open"
        exit_raw = np.nan
        expiry = min(end, cap)
        i = first
        close_line = self.features[policy.close_below].to_numpy(float) if policy.close_below else None
        for i in range(first, expiry):
            op, hi, lo = self.opens[i], self.highs[i], self.lows[i]
            observed_low, observed_high = min(observed_low, op), max(observed_high, op)
            if op <= stop:
                row["gap_stop"] = bool(op < stop)
                reason, exit_raw = ("gap_stop" if row["gap_stop"] else "stop_at_open"), op
                break
            if op >= target:
                reason, exit_raw = "target_gap", target
                break

            stop_hit, target_hit = lo <= stop, hi >= target
            if stop_hit or target_hit:
                exit_timing = "intrabar"
                lowest_possible = min(observed_low, lo)
                highest_possible = max(observed_high, hi)
                if stop_hit:
                    reason = "trailing_stop" if policy.trail_atr is not None else "hard_stop"
                    exit_raw = stop
                    if target_hit:
                        row["ambiguous_bars"] = 1
                else:
                    reason, exit_raw = "take_profit", target
                break

            observed_low, observed_high = min(observed_low, lo), max(observed_high, hi)
            if (i + 1) % STEPS_PER_BAR:
                continue
            four = i // STEPS_PER_BAR
            if close_line is not None and self.closes[i] < close_line[four]:
                reason, i = f"{policy.close_below}_close", i + 1
                break
            if policy.trail_atr is not None:
                stop = max(stop, self.bars.high.iloc[four] - policy.trail_atr * atr)
        else:
            i = expiry
            reason = "time_cap" if i == cap else ""

        if reason and i < end and np.isnan(exit_raw):
            exit_raw = self.opens[i]  # Schedule set at the preceding 4h close.
        if not np.isfinite(exit_raw):
            marked = self.closes[end - 1]
            held_hours = (end - first) * (STEP / pd.Timedelta(hours=1))
            row.update(
                status="right_censored", exit_reason="right_censored", pending_exit_reason=reason,
                mark_return=marked / unit_cost - 1,
            )
            lower = upper = held_hours
        else:
            exit_fill = exit_raw * (1 - self.slippage)
            exit_time = self.dates[i]
            available = exit_time + STEP if exit_timing == "intrabar" else exit_time
            net = exit_raw * sell_multiplier / unit_cost - 1
            gross = exit_raw / entry_raw - 1
            slipped = exit_fill / fill - 1
            row.update(
                status="closed", exit_time=exit_time, label_available_time=available,
                exit_reason=reason, exit_timing=exit_timing, exit_raw_price=exit_raw, exit_fill_price=exit_fill,
                gross_return=gross, slippage_return=slipped - gross, fee_return=net - slipped,
                net_return=net, r_return=net / risk_fraction,
            )
            observed_low = min(observed_low, exit_raw, exit_fill)
            observed_high = max(observed_high, exit_raw, exit_fill)
            lower = (exit_time - decision) / pd.Timedelta(hours=1)
            upper = (available - decision) / pd.Timedelta(hours=1)
        row.update(
            mae_return=observed_low / fill - 1, mae_worst_return=min(observed_low, lowest_possible) / fill - 1,
            mfe_return=observed_high / fill - 1, mfe_best_return=max(observed_high, highest_possible) / fill - 1,
            holding_hours_lower=lower, holding_hours_upper=upper,
        )
        return row

    def replay(self, indices: np.ndarray, policy: B2ExitPolicy, *, end, purge_boundary=False) -> list[dict]:
        limit = self.end_index(end)
        busy_until = self.dates[0]
        rows = []
        for signal in sorted(set(map(int, indices))):
            decision = self.bars.date.iloc[signal] + BAR
            row = self.path(signal, policy, end=limit)
            if decision < busy_until and row["status"] != "unfilled":
                # Retain status and intent without writing a fill that was never executed.
                for key, value in list(row.items()):
                    if isinstance(value, (int, float, np.number, bool)) and key not in {
                        "period_purged", "fee_rate_per_side", "slippage_per_side", "initial_risk_reference_only",
                    }:
                        row[key] = np.nan
                row.update(
                    status="overlap_suppressed", entry_time=pd.NaT, exit_time=pd.NaT,
                    label_available_time=pd.NaT, exit_reason="overlap_suppressed", exit_timing="",
                    pending_exit_reason="",
                )
            elif row["status"] == "closed":
                busy_until = row["label_available_time"]
            elif row["status"] == "right_censored":
                busy_until = self.cutoff + BAR
            if purge_boundary:
                row["period_purged"] = row["status"] in {"unfilled", "right_censored"} or (
                    row["status"] == "closed" and row["label_available_time"] >= end
                )
            rows.append(row)
        return rows


def exit_metrics(rows: list[dict], *, return_key="net_return") -> dict:
    usable = [
        row for row in rows if row["status"] == "closed" and not row["period_purged"]
        and np.isfinite(row.get(return_key, np.nan))
    ]
    returns = np.array([row[return_key] for row in usable], dtype=float)
    winners, losers = returns[returns > 0], returns[returns < 0]
    r_values = returns / np.array([row["initial_risk_fraction"] for row in usable], dtype=float)

    def median(key):
        return np.median([row[key] for row in usable]) if usable else np.nan

    return dict(
        signals=len(rows), closed=len(usable), wins=len(winners), losses=len(losers),
        censored=sum(row["status"] == "right_censored" for row in rows),
        unfilled=sum(row["status"] == "unfilled" for row in rows),
        overlaps=sum(row["status"] == "overlap_suppressed" for row in rows),
        purged=sum(row["period_purged"] for row in rows),
        win_rate=len(winners) / len(usable) if usable else np.nan,
        mean=np.mean(returns) if usable else np.nan, median=np.median(returns) if usable else np.nan,
        avg_win=np.mean(winners) if len(winners) else np.nan, avg_loss=np.mean(losers) if len(losers) else np.nan,
        avg_win_loss=np.mean(winners) / -np.mean(losers) if len(winners) and len(losers) else np.nan,
        profit_factor=winners.sum() / -losers.sum() if len(losers) else np.inf if len(winners) else np.nan,
        mean_r=np.mean(r_values) if usable else np.nan, median_r=np.median(r_values) if usable else np.nan,
        p10_r=np.quantile(r_values, .1) if usable else np.nan, p90_r=np.quantile(r_values, .9) if usable else np.nan,
        worst=np.min(returns) if usable else np.nan,
        median_mae=median("mae_worst_return"), median_mfe=median("mfe_return"),
        median_hours=median("holding_hours_upper"),
        ambiguous=sum(row["ambiguous_bars"] == 1 for row in usable),
        reasons=dict(pd.Series([row["exit_reason"] for row in usable], dtype=str).value_counts()),
    )
