#!/usr/bin/env python3
"""Replay BTC SqueezeExpansion longs at fixed entries and vary only the exit clock and SMA."""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.candles import PERIOD_MS, STEP, aggregate
from btc_select.rule_exit_research import ARMS, _draw_controls, funding_costs
from btc_select.validation import to_json_safe

# Reuse the archive integrity checks, ex-ante matching and paired calendar bootstrap.
study = runpy.run_path(str(Path(__file__).with_name("analyze-squeeze-ma48.py")))
NET = "exit_net_return"
BASE = "1h_48"
SLOW = "1h_48_at_4h"
# Observation period, number of closes in the average, decision period.
EXITS = {
    BASE: ("1h", 48, "1h"),
    "15m_192": ("15m", 192, "15m"),
    SLOW: ("1h", 48, "4h"),
    "4h_12": ("4h", 12, "4h"),
    "1h_96": ("1h", 96, "1h"),
    "4h_24": ("4h", 24, "4h"),
    "1h_192": ("1h", 192, "1h"),
    "4h_48": ("4h", 48, "4h"),
}
HOUR = pd.Timedelta(hours=1)


def closed_prices(frame, period):
    step = pd.Timedelta(milliseconds=PERIOD_MS[period])
    bars = aggregate(frame, period)
    if not bars.date.diff().iloc[1:].eq(step).all():
        raise ValueError("Incomplete price path")
    return bars.close.set_axis(bars.date + step)


def exits(close, entries, window, clock):
    """First qualifying complete close strictly after each entry. No forced last-bar exits."""
    ma = close.rolling(window).mean()
    before = ma.reindex(entries)
    if before.isna().any():
        raise ValueError("Entry is off grid or the moving average lacks warmup")
    check = pd.Timedelta(milliseconds=PERIOD_MS[clock])
    hit = close[(close.index == close.index.floor(check)) & (close < ma)]
    positions = hit.index.searchsorted(entries, side="right")
    if (positions == len(hit)).any():
        raise ValueError("Right-censored opportunities would invalidate the complete paired comparison")
    times = hit.index.take(positions)
    return pd.DataFrame(
        {
            "entry_ma": before.to_numpy(),
            "exit_time": times,
            "exit_price": hit.to_numpy()[positions],
            "exit_ma": ma.loc[times].to_numpy(),
            "holding_hours": (times - entries) / HOUR,
        },
        index=entries.index,
    )


def excursions(frame, trades):
    """Worst gross mark relative to entry using lows from [entry, exit) in 15m bar-open time."""
    starts = frame.date.searchsorted(trades.entry_time)
    ends = frame.date.searchsorted(trades.exit_time)
    low = frame.low.to_numpy()
    minima = [low[a:b].min() for a, b in zip(starts, ends, strict=True)]
    return np.minimum(np.array(minima) / trades.entry_price - 1, 0)


def replay(pool, close, window, clock, frame, rates, fee):
    t = pool[
        [
            "fold",
            "leg",
            "entry_time",
            "entry_price",
            "phase",
            "age",
            "above_ma",
            "year",
            "breakout",
            "with_timeout",
            "next_open_24h_net",
            *ARMS,
        ]
    ].join(exits(close, pool.entry_time, window, clock))
    t["status"] = "closed"
    t["above_exit_ma"] = (
        frame.set_index(frame.date + STEP).close.reindex(t.entry_time).to_numpy() > t.entry_ma
    )
    t[NET] = (t.exit_price - t.entry_price) / t.entry_price - fee
    t["net_after_funding"] = t[NET] - funding_costs(t, "B", frame, rates)
    t["mae"] = excursions(frame, t)
    if not np.isfinite(t[[NET, "net_after_funding", "mae"]]).all().all():
        raise ValueError("All opportunities and outcomes must be retained")
    return t


def controls(pool, arm, nfolds, seed, draws):
    """Use the same broad random draws under every exit, including the original 1h run."""
    t = study["match"](pool, arm)
    counts = t.groupby("fold").size().reindex(range(nfolds), fill_value=0)
    folds = [{"fold": i, "alerts": n} for i, n in counts.items()]
    samples = _draw_controls(pool, folds, draws, np.random.default_rng(seed))
    if samples is None or len(samples) != draws:
        raise ValueError("Incomplete broad random controls")
    t["broad_random"] = t.fold.map({f["fold"]: f.get("random_mean") for f in folds})
    t["broad_excess"] = t[NET] - t.broad_random
    np.testing.assert_allclose(t.broad_random.mean(), samples.mean(), atol=1e-12)
    tail = (1 + (samples >= t[NET].mean()).sum()) / (draws + 1)
    # Sensitivity only. Primary random opportunities are fixed across exit policies.
    own = study["match"](pool.assign(above_ma=pool.above_exit_ma), arm)
    t["own_ma_excess"] = own.timing_excess
    first = pool[pool.breakout].set_index("leg")
    t["breakout_time"] = t.leg.map(first.entry_time)
    if not t.breakout_time.le(t.entry_time).all():
        raise ValueError("Found a squeeze with no preceding or simultaneous breakout")
    t["breakout_net"] = t.leg.map(first[NET])
    t["breakout_delta"] = t[NET] - t.breakout_net
    return t, tail


def paired(t, ref):
    pd.testing.assert_series_equal(t.entry_time, ref.entry_time)
    pd.testing.assert_series_equal(t.entry_price, ref.entry_price)
    pd.testing.assert_series_equal(t.times, ref.times)
    return t.assign(
        delta=t[NET] - ref[NET],
        delta_excess=t.timing_excess - ref.timing_excess,
        extra_hours=t.holding_hours - ref.holding_hours,
    )


def pair_stats(t):
    return {
        "n": len(t),
        "better": t.delta.gt(0).sum(),
        "worse": t.delta.lt(0).sum(),
        "same": t.delta.eq(0).sum(),
        "extra_hours": t.extra_hours.mean(),
        "delta": t.delta.mean(),
        "delta_median": t.delta.median(),
        "delta_excess": t.delta_excess.mean(),
    }


def sensitivity(t):
    return {
        "n": len(t),
        "net": t[NET].mean(),
        "timing_excess": t.timing_excess.mean(),
        "funded": t.net_after_funding.mean(),
        "funded_excess": t.funded_excess.mean(),
        "delta": t.delta.mean(),
        "delta_excess": t.delta_excess.mean(),
    }


def report(t, folds, tail):
    nfolds = len(folds)
    by_fold = t.groupby("fold")[[NET, "timing_excess", "phase_excess", "broad_excess"]].mean()
    profitable = by_fold[NET] > 0
    greatest_gain = t.delta.idxmax()
    ends = t.fold.map({f["fold_index"]: pd.Timestamp(f["val_end"]) for f in folds})
    cols = [
        NET,
        "broad_excess",
        "phase_excess",
        "timing_excess",
        "funded_excess",
        "delta",
        "delta_excess",
        "breakout_delta",
        "own_ma_excess",
    ]
    return {
        **study["summary"](t),
        "broad_random": t.broad_random.mean(),
        "broad_excess": t.broad_excess.mean(),
        "fraction_broad_at_least_observed": tail,
        "timing_excess_rematched_to_exit_ma": t.own_ma_excess.mean(),
        "same_leg_breakout_mean": t.breakout_net.mean(),
        "same_time_as_breakout": t.entry_time.eq(t.breakout_time).sum(),
        "vs_breakout": t.breakout_delta.mean(),
        "holding_hours": t.holding_hours.mean(),
        "mean_mae": t.mae.mean(),
        "worst_mae": t.mae.min(),
        "worst_net": t[NET].min(),
        "overlaps": (t.entry_time < t.exit_time.cummax().shift()).sum(),
        "cross_fold": (t.exit_time > ends).sum(),
        "active_folds": len(by_fold),
        "profitable_folds": profitable.sum(),
        "beat_broad_folds": by_fold.broad_excess.gt(0).sum(),
        "beat_phase_folds": by_fold.phase_excess.gt(0).sum(),
        "beat_timing_folds": by_fold.timing_excess.gt(0).sum(),
        "both_folds": (profitable & by_fold.timing_excess.gt(0)).sum(),
        "vs_1h_48": pair_stats(t),
        "largest_improvement_entry": t.at[greatest_gain, "entry_time"] if t.delta.max() > 0 else None,
        "without_largest_improvement": sensitivity(t.drop(greatest_gain)) if t.delta.max() > 0 else None,
        "without_top_3": sensitivity(t.drop(t[NET].nlargest(3).index)),
        "without_2024": sensitivity(t[t.year != 2024]),
        "recent_4": sensitivity(t[t.fold >= nfolds - 4]),
        "phase": {name: sensitivity(part) for name, part in t.groupby("phase")},
        "intervals_95": {length: study["block_intervals"](t, nfolds, length, cols=cols) for length in (1, 2)},
    }


def hourly_breaks(ref, slower):
    """Classify the original 1h break at its next UTC 4h boundary, using the same hourly MA."""
    t = paired(slower, ref)
    boundary = ref.exit_time.dt.ceil("4h")
    if (t.exit_time < boundary).any():
        raise ValueError("The slower clock cannot exit before the hourly break")
    kind = np.select(
        [ref.exit_time.eq(boundary), t.exit_time.eq(boundary)],
        ["aligned", "still_below"],
        default="recovered",
    )
    return {key: pair_stats(group) for key, group in t.groupby(kind)}


def selection_history(frame, prices, baseline, fee):
    """Separate historical cross-check on the original rule-selection folds, never pooled with later data."""
    target = study["STRATEGY"]
    params = baseline["results"][target]["selection"]["params"]
    folds = baseline["manifest"]["early_folds"]
    start, stop = pd.Timestamp(folds[0]["val_start"]), pd.Timestamp(folds[-1]["val_end"])
    bars = study["analyze"](frame[frame.date < stop], "BTC", target, params=params, use_czsc=False)
    times = bars.date + STEP
    bars = bars.loc[times.eq(times.dt.floor("4h"))].copy()
    up = bars.trend.eq("up")
    bars["leg"] = (~up).cumsum()
    age = (up.groupby(bars.leg).cumsum() - 1) * 4
    bars["age"] = pd.cut(age, [0, 24, 72, np.inf], right=False)
    t = bars[up & bars.date.ge(start)].copy()
    t["fold"] = (t.date - start) // pd.Timedelta(days=90)
    t["entry_time"] = t.date + STEP
    t["entry_price"] = t.entry_time.map(frame.set_index("date").open)
    t["phase"] = study["phases"](frame, t.entry_time).phase
    t["above_ma"] = t.close > t.entry_time.map(prices["1h"].rolling(48).mean())
    rule = t.enter_long.eq(1) & t.enter_long.groupby(t.leg).cumsum().eq(1)
    outcomes = {}
    for name, (period, window, clock) in EXITS.items():
        labels = exits(prices[period], t.entry_time, window, clock)
        if labels.exit_time.gt(stop).any():
            raise ValueError("Selection-period outcomes would cross into the later comparison")
        t[NET] = (labels.exit_price - t.entry_price) / t.entry_price - fee
        null = t.groupby([*study["MATCH"], "leg"], observed=True)[NET].transform("mean")
        excess = t.loc[rule, NET] - null[rule]
        outcomes[name] = {
            "mean": t.loc[rule, NET].mean(),
            "timing_excess": excess.mean(),
            "profitable_folds": t.loc[rule, NET].groupby(t.fold).mean().gt(0).sum(),
            "beat_timing_folds": excess.groupby(t.fold).mean().gt(0).sum(),
        }
    return {
        "start": start,
        "end": stop,
        "selection_folds": len(folds),
        "n": rule.sum(),
        "opportunities": len(t),
        "rule": outcomes,
    }


def analyze(run):
    pool, plan, result, hashes = study["load_archive"](run)
    frame = pd.read_feather(run / "input.feather")
    raw = pd.read_csv(run / "funding.csv", converters={"funding_rate": float})
    rates = raw.set_index(pd.to_datetime(raw.funding_time, unit="ms", utc=True).dt.as_unit("ns")).funding_rate
    folds = plan["folds"]
    names = [name for ref in plan["baselines"] for name in ref["strategies"]]
    seed = result["seed"] + names.index(study["STRATEGY"]) * 100  # B is the first side in the archive.
    source = next(ref for ref in plan["baselines"] if study["STRATEGY"] in ref["strategies"])
    data = (run / "source" / source["report"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError("Original selection archive mismatch")
    original = json.loads(data)
    selection = original["results"][study["STRATEGY"]]["selection"]
    if selection["params"] != result["params"] or original["manifest"]["later_folds"] != folds:
        raise ValueError("Rule or fold dates differ from the original selection")
    prices = {p: closed_prices(frame, p) for p in ("15m", "1h", "4h")}
    rows, simple, arms = {}, {}, {arm: {} for arm in ARMS}
    for name, (period, window, clock) in EXITS.items():
        trades = replay(pool, prices[period], window, clock, frame, rates, plan["round_trip_fee"])
        simple[name] = trades.loc[trades.breakout, NET].mean()
        if name == BASE:
            pd.testing.assert_series_equal(trades.exit_time, pool.exit_time)
            for col in ["exit_price", "holding_hours", NET, "net_after_funding"]:
                np.testing.assert_allclose(trades[col], pool[col], rtol=0, atol=1e-12)
        for arm in ARMS:
            t, tail = controls(trades, arm, len(folds), seed, result["draws"])
            if name == BASE:
                baseline = result["sides"]["B"]["arms"][arm]
                np.testing.assert_allclose(t.broad_random.mean(), baseline["random_mean"], atol=1e-12)
            t = paired(t, t if name == BASE else rows[arm, BASE])
            arms[arm][name] = report(t, folds, tail)
            rows[arm, name] = t.assign(arm=arm, policy=name)

    contrasts = {}
    for arm in ARMS:
        contrasts[arm] = {"hourly_breaks": hourly_breaks(rows[arm, BASE], rows[arm, SLOW])}
        for slow, fast in [("4h_12", SLOW), ("4h_24", "1h_96"), ("4h_48", "1h_192")]:
            pair = paired(rows[arm, slow], rows[arm, fast])
            contrasts[arm][f"{slow}_vs_{fast}"] = {
                **pair_stats(pair),
                "intervals_95": study["block_intervals"](pair, len(folds), 1, cols=["delta", "delta_excess"]),
            }
    meta = {
        "strategy": study["STRATEGY"],
        "side": "B",
        "input_sha256": hashes,
        "opportunities": len(pool),
        "legs": pool.leg.nunique(),
        "folds": folds,
        "params": result["params"],
        "features": selection["models"]["B"]["features"],
        "original_report_sha256": source["sha256"],
        "fee": plan["round_trip_fee"],
        "units": "Returns and differences in fractions. MAE is the lowest raw price return during the trade.",
        "matching": "Frozen fold, daily phase, leg age group and position vs 1h MA48. Timing also locks the leg.",
        "policies": {
            name: {"bars": bars, "sma": window, "check": clock}
            for name, (bars, window, clock) in EXITS.items()
        },
        "broad_seed": seed,
        "broad_draws": result["draws"],
        "bootstrap_seed": study["SEED"],
        "bootstrap_draws": study["DRAWS"],
        "arms": arms,
        "contrasts": contrasts,
        "simple_breakout": {"n": pool.breakout.sum(), "mean": simple},
        "selection_history_only": selection_history(frame, prices, original, plan["round_trip_fee"]),
    }
    keep = [
        "arm",
        "policy",
        "fold",
        "leg",
        "phase",
        "age",
        "above_ma",
        "entry_time",
        "entry_price",
        "entry_ma",
        "exit_time",
        "exit_price",
        "exit_ma",
        "holding_hours",
        NET,
        "mae",
        "net_after_funding",
        "broad_random",
        "phase_random",
        "times",
        "timing_random",
        "timing_excess",
        "funded_random",
        "delta",
        "delta_excess",
        "own_ma_excess",
        "breakout_time",
        "breakout_net",
    ]
    return meta, pd.concat(rows.values(), ignore_index=True)[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    args = parser.parse_args()
    meta, ledger = analyze(args.run)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.json").write_text(
        json.dumps(to_json_safe(meta), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    ledger.to_csv(args.output / "trades.csv", index=False)
    print(args.output)


if __name__ == "__main__":
    main()
