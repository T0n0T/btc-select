"""Event diagnostics and independent one-position replay for the R4 ablation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from btc_select.ml.signals import WAVE_LABEL_VERSION, metric, pnl_stats, resolve_label_spec
from btc_select.runtime.candles import STEP

from .deep_engulf import HORIZON, SEED
from .trend_state.data import BAR
from .trend_state.replay import COST, paired_interval, quarters

SPEC = resolve_label_spec(WAVE_LABEL_VERSION)
DRAWS = 4000


def executions(raw, frame, funding):
    """Next open, 15m SL-first barrier, timeout at the 72h close. No label-price fills."""
    dates = pd.DatetimeIndex(raw.date)
    if not dates.is_monotonic_increasing or not (dates[1:] - dates[:-1] == STEP).all():
        raise ValueError("Missing or unordered execution bar")
    available = frame.loc[frame.label_B.notna()]
    start = dates.get_indexer(available.index)
    count = int(HORIZON // STEP)
    if (start < 0).any() or (start + count > len(raw)).any():
        raise ValueError("Missing execution interval for settled signal")
    o, h, low, c = (raw[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    rows = []
    for i, atr in zip(start, available.atr_4h.to_numpy(float), strict=True):
        entry = o[i]
        sl, tp = entry - SPEC["sl_atr"] * atr, entry + SPEC["tp_atr"] * atr
        last = i + count - 1
        stop = np.flatnonzero(low[i : last + 1] <= sl)
        take = np.flatnonzero(h[i : last + 1] >= tp)
        if len(stop) and (not len(take) or stop[0] <= take[0]):
            last = i + stop[0]
            price, why = min(o[last], sl), "stop"
        elif len(take):
            last = i + take[0]
            price, why = tp, "take"
        else:
            price, why = c[last], "timeout"
        # Intrabar hits are recorded at the end of their 15m candle.
        exit_time = dates[last] + STEP
        rows.append((entry, price, exit_time, why, price / entry - 1))
    trades = pd.DataFrame(rows, index=available.index, columns=["entry", "exit", "end", "reason", "gross"])
    trades["net"] = trades.gross - 2 * COST
    trades["funding"] = np.nan
    if not funding.empty:
        # funding_prefix indexes rates at the *start* of the corresponding 4h interval.
        cumulative = funding.cumsum()
        cumulative.index = cumulative.index + BAR
        eligible = (trades.index >= funding.index[0]) & (trades.end <= cumulative.index[-1])
        times = trades.loc[eligible]

        def paid_by(ts):
            return cumulative.reindex(ts, method="ffill", fill_value=0).to_numpy()

        trades.loc[eligible, "funding"] = paid_by(times.end) - paid_by(times.index)
    return trades


def single_position(events):
    """Initially flat, reject overlaps, allow reopening exactly at settlement."""
    if not events.index.is_monotonic_increasing or events.index.has_duplicates:
        raise ValueError("Expected unique, ordered signals")
    keep = []
    free = None
    for entry, end in events.end.items():
        if pd.isna(end) or end <= entry:
            raise ValueError("Invalid trade interval")
        if free is None or entry >= free:
            keep.append(entry)
            free = end
    return events.loc[keep]


def execution_metrics(events):
    trades = single_position(events)
    net = trades.net
    funded = trades.dropna(subset=["funding"])
    return dict(
        n=len(trades),
        skipped=len(events) - len(trades),
        **pnl_stats(net),
        hit_rate=(net > 0).mean(),
        worst=net.min(),
        without_best=net.sort_values().iloc[:-1].mean(),
        double_cost_mean=(net - 2 * COST).mean(),
        funding_n=len(funded),
        before_funding=funded.net.mean(),
        after_funding=(funded.net - funded.funding).mean(),
    )


def matched_events(chosen, pool, *, match_hour):
    """Same number of long entries per quarter (and UTC hour for the market).

    Random reference distributions are conditional on this history. There is
    no compounding here: 72h event returns may overlap. A separate bootstrap
    resamples paired quarterly excesses, not individual events.
    """
    if chosen.empty:
        return None
    if not chosen.index.isin(pool.index).all() or not np.isfinite(pool.to_numpy()).all():
        raise ValueError("Invalid matching population")
    if chosen.index.equals(pool.index):
        return dict(expected_bp=pool.mean() * 1e4, excess_bp=0.0, random_range_bp=[0, 0], quarter_ci_bp=None)
    rng = np.random.default_rng(SEED)
    keys = pd.Series(quarters(pool.index), index=pool.index)
    if match_hour:
        keys += pool.index.strftime("-%H")
    reference = pool.groupby(keys).transform("mean").loc[chosen.index]
    delta = (chosen - reference) * 1e4
    draws = np.zeros(DRAWS)
    for key, group in chosen.groupby(keys.loc[chosen.index]):
        values = pool[keys.eq(key)].to_numpy()
        n = len(group)
        # Random keys give a uniform subset without replacement per draw.
        idx = np.argpartition(rng.random((DRAWS, len(values))), n - 1, axis=1)[:, :n]
        draws += values[idx].sum(axis=1)
    q = quarters(chosen.index)
    return dict(
        expected_bp=reference.mean() * 1e4,
        excess_bp=delta.mean(),
        random_range_bp=np.quantile((chosen.mean() - draws / len(chosen)) * 1e4, [0.025, 0.975]),
        quarter_ci_bp=paired_interval(delta, q) if len(set(q)) >= 2 else None,
    )


def summarize(population, mask, pool, tier=0):
    """Compare desktop hits and next-open expectancy without cumulating overlapping labels."""
    valid = population.label_B.notna()
    events = population.loc[mask & valid]
    if events.net.isna().any():
        raise ValueError("Missing executable outcome")
    hits = int(events.label_B.sum())
    m = metric(hits, len(events), tier)
    groups = quarters(events.index)
    quarterly = {}
    signals = quarters(population.index[mask])
    for q in np.unique(quarters(population.index)):
        part = events.loc[groups == q]
        quarterly[q] = dict(
            alerts=(signals == q).sum(), n=len(part), hits=int(part.label_B.sum()), mean=part.net.mean()
        )
    return dict(
        alerts=int(mask.sum()),
        purged=int((mask & ~valid).sum()),
        n=len(events),
        hits=hits,
        rate=events.label_B.mean(),
        wilson=[m["low"], m["high"]] if len(events) else None,
        label_mean=events.ret_B.mean(),
        mean=events.net.mean(),
        worst=events.net.min(),
        without_best=events.net.sort_values().iloc[:-1].mean(),
        quarterly=quarterly,
        silent=[q for q, s in quarterly.items() if not s["alerts"]],
        no_settlement=[q for q, s in quarterly.items() if not s["n"]],
        positive_quarters=sum(s["mean"] > 0 for s in quarterly.values()),
        market=matched_events(events.net, population.loc[valid, "net"], match_hour=True),
        deep=matched_events(events.net, population.loc[valid & pool, "net"], match_hour=False),
        execution=execution_metrics(events),
    )
