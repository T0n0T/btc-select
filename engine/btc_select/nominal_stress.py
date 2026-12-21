"""Frozen-signal funding and isolated-margin diagnostics, separate from fitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .candles import STEP


def stress_outcome(row, frame, marks, rates, *, leverage=None, maintenance=0.004, fee=0.0005,
                   stop_slippage=None, delay_stop=False):
    """Replay one nominal path without changing its entry or model score.

    Mark extremes have conservative priority when liquidation and a trade stop
    share a 15m interval. This is an uncertainty bound for the unobserved path.
    A liquidation loses the original isolated margin plus opening fee. Funding
    already reduced that collateral and is never deducted a second time.
    """
    if row["status"] not in ("closed", "right_censored"):
        return dict(status=row["status"], net_after_funding=np.nan, liquidated=False)
    dates = pd.DatetimeIndex(frame.date).as_unit("ns")
    if not dates.equals(pd.DatetimeIndex(marks.date).as_unit("ns")):
        raise ValueError("Trade and mark candles must align")
    closed = row["status"] == "closed"
    when = pd.Timestamp(row["entry_time"])
    exit_time = pd.Timestamp(row["exit_time"]) if closed else dates[-1] + STEP
    entry = float(row["entry_price"])
    sign = 1 if row["side"] == "B" else -1
    if row["side"] not in ("B", "S") or entry <= 0:
        raise ValueError("Invalid side or entry")
    if rates.index.has_duplicates or not rates.index.is_monotonic_increasing or not np.isfinite(rates).all():
        raise ValueError("Funding rates must be finite, sorted, unique")
    rates = rates.copy()
    rates.index = rates.index.as_unit("ns")
    if leverage is not None and (leverage < 1 or maintenance + fee >= 1 / leverage):
        raise ValueError("Invalid isolated margin parameters")
    intrabar = closed and str(row["exit_reason"]) in ("hard_stop", "breakeven", "stop", "breakeven_stop")
    exit_fill = float(row["exit_price"]) if closed else np.nan
    gap = bool(row.get("gap_stop", False))
    if intrabar and delay_stop:
        if gap:
            exit_time += STEP
        if exit_time not in dates:
            return dict(status="incomplete_delay", net_after_funding=np.nan, liquidated=False)
        raw = float(frame.open.iloc[dates.get_loc(exit_time)])
        slip = stop_slippage if stop_slippage is not None else 0.0002
        exit_fill = raw * (1 - sign * slip)
        intrabar = False
    elif intrabar and stop_slippage is not None:
        exit_fill = float(row["exit_raw_price"]) * (1 - sign * stop_slippage)
    # A gap-stop recorded at a known open must not consume that candle's future
    # range. Intrabar times are stored as the first fully observable bar end.
    stop = dates.searchsorted(exit_time, side="left")
    first = dates.searchsorted(when)
    expected = pd.date_range((dates[0] + STEP).ceil("8h"), dates[-1] + STEP, freq="8h", inclusive="left").as_unit("ns")
    actual = rates.loc[(rates.index >= dates[0]) & (rates.index < dates[-1] + STEP)]
    irregular = actual.index.difference(expected)
    unknown = expected.difference(actual.index).union(irregular)
    known = actual.loc[actual.index.isin(expected)]
    funding_times = known.index.asi8
    funding_values = known.to_numpy(float)
    paid, uncertainty = 0.0, 0
    first_line, last_line = np.nan, np.nan
    for i in range(first, stop):
        instant = dates[i]
        if when < instant < exit_time:
            if instant in unknown:
                return dict(status="missing_funding", net_after_funding=np.nan, liquidated=False, unknown_time=instant)
            j = funding_times.searchsorted(instant.value)
            if j < len(funding_times) and funding_times[j] == instant.value:
                paid += sign * funding_values[j] * float(marks.open.iloc[i])
        # Non-grid delayed funding inside the candle also makes the path unknown.
        a = unknown.searchsorted(max(when, instant), side="right")
        b = unknown.searchsorted(min(exit_time, instant + STEP), side="left")
        if b > a:
            return dict(status="missing_funding", net_after_funding=np.nan, liquidated=False, unknown_time=unknown[a])
        if leverage is None:
            continue
        margin = entry / leverage - paid
        line = (entry - sign * margin) / (1 - sign * (maintenance + fee))
        first_line = line if np.isnan(first_line) else first_line
        last_line = line
        adverse = float(marks.low.iloc[i] if sign == 1 else marks.high.iloc[i])
        if sign * (adverse - line) <= 0:
            uncertainty = int(intrabar and not gap and i == stop - 1)
            return dict(status="closed", net_after_funding=-1 / leverage - fee, liquidated=True,
                        funding_cost=paid / entry, exit_time=instant + STEP, trigger_time=instant,
                        ambiguous_liquidation_stop=uncertainty, initial_liquidation_price=first_line,
                        final_liquidation_price=line)
    # The next open may gap beyond the margin line before a scheduled exit can
    # execute. Use its opening mark only, with no later high or low from that bar.
    if leverage is not None and closed and (not intrabar or gap) and exit_time in dates:
        line = (entry - sign * (entry / leverage - paid)) / (1 - sign * (maintenance + fee))
        if sign * (float(marks.open.iloc[dates.get_loc(exit_time)]) - line) <= 0:
            return dict(status="closed", net_after_funding=-1 / leverage - fee, liquidated=True,
                        funding_cost=paid / entry, exit_time=exit_time, trigger_time=exit_time,
                        ambiguous_liquidation_stop=1, initial_liquidation_price=first_line, final_liquidation_price=line)
    if not closed:
        return dict(status="right_censored", net_after_funding=np.nan, liquidated=False, funding_cost=paid / entry)
    net = (sign * (exit_fill - entry) - fee * (entry + exit_fill) - paid) / entry
    return dict(status="closed", net_after_funding=net, liquidated=False, funding_cost=paid / entry,
                exit_time=exit_time, exit_price=exit_fill, ambiguous_liquidation_stop=uncertainty,
                initial_liquidation_price=first_line, final_liquidation_price=last_line)


def fixed_risk_account(trades, *, capital=100_000.0, risk_fraction=0.0025, notional_cap=0.25,
                       fee=0.0005, slippage=0.0002):
    """One open position, fixed initial account risk, fully reserved notional.

    Realized cash diagnostic only. Intratrade drawdown is reported separately
    from closed-trade drawdown. No leverage or reinvestment is applied.
    """
    if capital <= 0 or not 0 < risk_fraction <= 0.01 or not 0 < notional_cap <= 1:
        raise ValueError("Invalid fixed account limits")
    busy_until = pd.Timestamp.min.tz_localize("UTC")
    balance, peak, max_drawdown, skipped, rows = capital, capital, 0.0, 0, []
    for row in trades.sort_values(["entry_time", "side"]).to_dict("records"):
        if pd.isna(row["entry_time"]):
            continue
        entry_time = pd.Timestamp(row["entry_time"])
        if entry_time < busy_until:
            skipped += 1
            continue
        sign = 1 if row["side"] == "B" else -1
        entry = row["entry_price"]
        stop_fill = (entry - sign * row["initial_risk_price"]) * (1 - sign * slippage)
        loss = -(sign * (stop_fill - entry) - fee * (entry + stop_fill)) / entry
        notional = min(capital * risk_fraction / loss, capital * notional_cap, max(0, balance))
        if notional <= 0:
            skipped += 1
            continue
        busy_until = pd.Timestamp(row["exit_time"]) if row["status"] == "closed" else pd.Timestamp.max.tz_localize("UTC")
        pnl = notional * row["exit_net_return"] if row["status"] == "closed" else np.nan
        if np.isfinite(pnl):
            balance += pnl
            peak = max(peak, balance)
            max_drawdown = max(max_drawdown, peak - balance)
        rows.append(dict(entry_time=entry_time, side=row["side"], status=row["status"], notional=notional,
                         planned_loss=notional * loss, realized_pnl=pnl, balance=balance,
                         adverse_excursion_cash=notional * row["mae_return"]))
    return dict(initial_capital=capital, risk_fraction=risk_fraction, max_positions=1,
                max_notional_fraction=notional_cap, max_total_planned_risk_fraction=risk_fraction,
                alerts=len(trades), accepted=len(rows), skipped_overlap_or_cash=skipped,
                final_realized_cash=balance, realized_pnl=balance - capital,
                closed_trade_max_drawdown=max_drawdown,
                max_single_adverse_excursion=max((r["adverse_excursion_cash"] for r in rows), default=0.0),
                max_planned_loss=max((r["planned_loss"] for r in rows), default=0.0),
                max_realized_loss=max((-r["realized_pnl"] for r in rows if np.isfinite(r["realized_pnl"])), default=0.0),
                rows=rows, scope="Realized cash only, intratrade drawdown separate, before funding, no compounding")
