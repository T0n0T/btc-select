"""Independent path checks and matched, quarter-block diagnostics for B2 exits."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .b2_exit_research import INITIAL_RISK_ATR, STEPS_PER_BAR, B2ExitMarket, B2ExitPolicy
from .b2_research import BAR
from .candles import STEP

DRAWS = 10_000
SEED = 20261221


def audit_replay(market: B2ExitMarket, policy: B2ExitPolicy, indices, rows, *, end, purge=False,
                 enforce_nonoverlap=True) -> float:
    """Find the earliest precomputed event instead of replaying the engine state machine."""
    limit = market.end_index(end)
    rows_by_time = {row["decision_time"]: row for row in rows}
    if len(rows_by_time) != len(rows) or len(rows) != len(indices):
        raise AssertionError("Replay must retain exactly one row for each signal")
    busy = market.dates[0]
    max_diff = 0.0
    for signal in sorted(indices):
        t = market.bars.date.iloc[signal] + BAR
        row = rows_by_time[t]

        def check(field, expected):
            nonlocal max_diff
            if isinstance(expected, (float, np.floating)) and np.isfinite(expected):
                diff = abs(row[field] - expected)
                if not np.isfinite(diff) or not np.isclose(row[field], expected, rtol=1e-13, atol=1e-12):
                    raise AssertionError(f"{t} {policy.name} {field} differs: {diff}")
                max_diff = max(diff, max_diff)
            elif pd.isna(expected):
                if pd.notna(row[field]):
                    raise AssertionError(f"{t} {policy.name} expected missing {field}")
            elif row[field] != expected:
                raise AssertionError(f"{t} {policy.name} unexpected {field}")

        begin = int(market.dates.searchsorted(t))
        if begin == limit:
            check("status", "unfilled")
            check("entry_time", pd.NaT)
            check("net_return", np.nan)
            check("period_purged", purge)
            continue
        if enforce_nonoverlap and t < busy:
            check("status", "overlap_suppressed")
            check("entry_time", pd.NaT)
            check("net_return", np.nan)
            continue

        raw_buy = float(market.execution.open.iloc[begin])
        buy = raw_buy + raw_buy * market.slippage
        atr = float(market.atr[signal])
        r0 = INITIAL_RISK_ATR * atr
        upper = buy + policy.target_r * r0 if policy.target_r is not None else np.inf
        scheduled = begin + policy.max_bars * STEPS_PER_BAR
        scheduled_reason = "time_cap"
        if policy.close_below:
            four = market.bars.iloc[signal + 1:min(scheduled, limit) // STEPS_PER_BAR]
            cross = four.close.lt(market.features.loc[four.index, policy.close_below])
            if cross.any():
                scheduled = (int(cross.idxmax()) + 1) * STEPS_PER_BAR
                scheduled_reason = f"{policy.close_below}_close"

        span = min(limit, scheduled) - begin
        candles = market.execution.iloc[begin:begin + span]
        op, hi, lo = candles[["open", "high", "low"]].to_numpy(float).T
        lower = np.full(span, buy - r0 if policy.hard_stop else -np.inf)
        if policy.trail_atr is not None:
            completed = market.bars.high.iloc[signal + 1:signal + 1 + span // STEPS_PER_BAR]
            peaks = np.maximum.accumulate(np.r_[buy, completed])
            lower = np.repeat(peaks - policy.trail_atr * atr, STEPS_PER_BAR)[:span]

        hit = np.flatnonzero((lo <= lower) | (hi >= upper))
        before_close = 0
        ambiguous = 0
        gap = False
        if len(hit):
            k = int(hit[0])
            event = begin + k
            if op[k] <= lower[k]:
                gap = bool(op[k] < lower[k])
                raw_sell, reason = op[k], "gap_stop" if gap else "stop_at_open"
            elif op[k] >= upper:
                raw_sell, reason = upper, "target_gap"
            elif lo[k] <= lower[k]:
                raw_sell = lower[k]
                reason = "trailing_stop" if policy.trail_atr is not None else "hard_stop"
                before_close = 1
                ambiguous = int(hi[k] >= upper)
            else:
                raw_sell, reason, before_close = upper, "take_profit", 1
        elif scheduled < limit:
            event, raw_sell, reason = scheduled, market.execution.open.iloc[scheduled], scheduled_reason
        else:
            check("status", "right_censored")
            check("entry_time", t)
            check("net_return", np.nan)
            check("period_purged", purge)
            check("pending_exit_reason", scheduled_reason if limit == scheduled else "")
            check("holding_hours_upper", float(span * STEP / pd.Timedelta(hours=1)))
            check("mae_worst_return", min(buy, float(lo.min())) / buy - 1)
            check("mfe_best_return", max(buy, float(hi.max())) / buy - 1)
            busy = end + BAR
            continue

        instant = market.dates[event]
        busy = instant + before_close * STEP
        sell = raw_sell - raw_sell * market.slippage
        units = 1 / (buy + buy * market.fee)
        net = units * sell - units * sell * market.fee - 1
        gross, slipped = (raw_sell - raw_buy) / raw_buy, (sell - buy) / buy
        held = event - begin
        exit_open = market.execution.open.iloc[event]
        confirmed_low = min(buy, exit_open, raw_sell, sell, lo[:held].min(initial=np.inf))
        confirmed_high = max(buy, exit_open, raw_sell, sell, hi[:held].max(initial=-np.inf))
        worst = min(confirmed_low, lo[held]) if before_close else confirmed_low
        best = max(confirmed_high, hi[held]) if before_close else confirmed_high
        for field, expected in {
            "status": "closed", "entry_time": t, "exit_time": instant, "label_available_time": busy,
            "exit_reason": reason, "entry_raw_price": raw_buy, "entry_fill_price": buy,
            "exit_timing": "intrabar" if before_close else "open",
            "exit_raw_price": float(raw_sell), "exit_fill_price": float(sell), "net_return": net,
            "gross_return": gross, "slippage_return": slipped - gross, "fee_return": net - slipped,
            "initial_risk_price": r0, "initial_risk_fraction": r0 / buy, "r_return": net * buy / r0,
            "holding_hours_lower": float(held * STEP / pd.Timedelta(hours=1)),
            "holding_hours_upper": float((held + before_close) * STEP / pd.Timedelta(hours=1)),
            "mae_return": confirmed_low / buy - 1, "mae_worst_return": worst / buy - 1,
            "mfe_return": confirmed_high / buy - 1, "mfe_best_return": best / buy - 1, "ambiguous_bars": ambiguous,
            "gap_stop": gap, "period_purged": purge and busy >= end,
        }.items():
            check(field, expected)
    return max_diff


def funding_result(row: dict, rates: pd.Series, marks: pd.Series, *, fee: float) -> dict:
    """Apply known 00/08/16 UTC settlements to a 1x path, with endpoint sensitivity."""
    result = dict(
        funding_status="not_closed", funding_events=0, funding_return=np.nan,
        net_after_funding=np.nan, net_after_funding_low=np.nan, net_after_funding_high=np.nan,
    )
    if row["status"] != "closed":
        return result
    start, end = row["entry_time"], row["exit_time"]
    if (rates.empty or rates.index.min() > start.floor("8h") or rates.index.max() < end.floor("8h")):
        return {**result, "funding_status": "outside_rate_archive"}
    if marks.empty or marks.index.min() > start or marks.index.max() + STEP < end:
        return {**result, "funding_status": "outside_mark_archive"}
    required = pd.date_range(start.ceil("8h"), end, freq="8h")
    actual = rates.loc[(rates.index >= start) & (rates.index <= end)]
    if len(actual.index.difference(required)) or not np.isfinite(rates.reindex(required)).all():
        return {**result, "funding_status": "missing_rate_or_irregular_time"}
    mark_open = marks.reindex(required).to_numpy(float)
    if not np.isfinite(mark_open).all() or (mark_open <= 0).any():
        return {**result, "funding_status": "missing_mark"}
    cashflows = -rates.reindex(required).to_numpy(float) * mark_open / (row["entry_fill_price"] * (1 + fee))
    interior = (required > start) & ((required < end) | ((required == end) & (row["exit_timing"] == "intrabar")))
    adjustment = float(cashflows[interior].sum())
    boundary = cashflows[~interior]
    central = row["net_return"] + adjustment
    return dict(
        funding_status="known_assumed_schedule", funding_events=int(interior.sum()), funding_return=adjustment,
        net_after_funding=central, net_after_funding_low=central + boundary[boundary < 0].sum(),
        net_after_funding_high=central + boundary[boundary > 0].sum(),
    )


def quarter(timestamp) -> pd.Period:
    return pd.Timestamp(timestamp).tz_localize(None).to_period("Q")


def quarter_block_interval(times, values, start, end, *, draws=DRAWS, seed=SEED):
    """Resample whole observed calendar quarters, including zero-signal quarters."""
    periods = pd.period_range(quarter(start), quarter(end - STEP), freq="Q")
    heads = periods.get_indexer([quarter(t) for t in times])
    if (heads < 0).any():
        raise ValueError("Observations must lie in the stated block window")
    sums = np.bincount(heads, weights=values, minlength=len(periods))
    counts = np.bincount(heads, minlength=len(periods))
    rng = np.random.default_rng(seed)
    sample = rng.integers(len(periods), size=(draws, len(periods)))
    sizes = counts[sample].sum(axis=1)
    valid = sizes > 0
    interval = np.quantile(sums[sample[valid]].sum(axis=1) / sizes[valid], [.025, .975]) if valid.any() else [np.nan] * 2
    return dict(
        quarters=len(periods), active=int(np.count_nonzero(counts)), empty_draws=int((~valid).sum()),
        low=interval[0], high=interval[1],
    )


def matched_opens(market: B2ExitMarket, times: Sequence, *, start, end, horizon: int, draws=DRAWS):
    """Joint draws matched on observable trend, day/month filters, UTC hour, and calendar quarter."""
    dates = pd.DatetimeIndex(market.bars.date + BAR)
    features = market.features
    candidates = (
        features.mature & features.above_lt & features.tr_ok & features.daily_ok & features.monthly_dea.gt(0)
        & ~features.cur_b2 & (dates >= start) & (dates + horizon * BAR < end) & np.isfinite(market.atr)
        & (market.atr > 0)
    ).to_numpy()
    quarters = dates.tz_localize(None).to_period("Q")
    phases = features.phase.to_numpy()
    pools = []
    for t in times:
        index = dates.get_loc(t)
        pools.append(np.flatnonzero(candidates & (quarters == quarter(t)) & (dates.hour == t.hour) & (phases == phases[index])))
    counts = [len(pool) for pool in pools]
    if not pools or not all(counts):
        return None, counts
    rng = np.random.default_rng(SEED)
    samples = np.stack([rng.choice(pool, size=10 * draws) for pool in pools], axis=1)
    spaced = np.all(np.diff(np.sort(samples, axis=1), axis=1) >= horizon, axis=1)
    return samples[spaced][:draws], counts


def random_comparison(market: B2ExitMarket, policy: B2ExitPolicy, rows, draws, *, start, end):
    usable = {
        row["decision_time"]: row["net_return"]
        for row in sorted(rows, key=lambda item: item["decision_time"]) if row["status"] == "closed"
    }
    if draws is None or not len(draws) or len(usable) != draws.shape[1]:
        return None
    limit = market.end_index(end)
    controls, inverse = np.unique(draws, return_inverse=True)
    paths = [market.path(int(index), policy, end=limit) for index in controls]
    error = audit_replay(market, policy, controls, paths, end=end, enforce_nonoverlap=False)
    returns = np.array([row["net_return"] for row in paths])
    if not np.isfinite(returns).all():
        raise AssertionError("Matched controls must have a complete, observable exit")
    sample = returns[inverse].reshape(draws.shape)
    deltas = np.array(list(usable.values())) - sample.mean(axis=0)
    return dict(
        paths=len(controls), draws=len(sample), random_mean=sample.mean(), delta=deltas.mean(), audit_error=error,
        draw_range=np.quantile(sample.mean(axis=1), [.025, .975]),
        delta_interval=quarter_block_interval(list(usable), deltas, start, end),
    )
