#!/usr/bin/env python3
"""Diagnose an existing BTC SqueezeExpansion B / MA48-only run. No fitting or selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.candles import STEP, aggregate
from btc_select.hourly_exit import HourlyExitMarket, HourlyExitPolicy
from btc_select.rule_exit_research import ARMS, funding_costs
from btc_select.strategy import analyze
from btc_select.validation import to_json_safe

STRATEGY = "SqueezeExpansion"
DRAWS = 50_000
SEED = 20261220
MATCH = ["fold", "phase", "above_ma", "age"]
NET = "exit_net_return"


def phases(frame, decisions):
    """A daily candle becomes available at *the next* UTC midnight, including at an exact close."""
    day = aggregate(frame, "1d")
    close = day.set_index(day.date + pd.Timedelta(days=1)).close
    ma = close.rolling(200).mean()
    slope = ma.diff(20)
    vol = np.log(close).diff().rolling(30).std()
    reference = vol.shift().rolling(365).median()
    context = (
        pd.DataFrame(
            {
                "daily_close": close,
                "ma200": ma,
                "ma200_change_20d": slope,
                "vol30": vol,
                "vol_reference": reference,
            }
        )
        .reindex(decisions.dt.floor("D"))
        .set_axis(decisions.index)
    )
    if context.isna().any().any():
        raise ValueError("Insufficient daily history for phase assignment")
    distance = context.daily_close - context.ma200
    change = context.ma200_change_20d
    context["phase"] = np.select(
        [(distance > 0) & (change > 0), (distance < 0) & (change < 0)],
        ["up", "down"],
        default="mixed",
    )
    context["volatility"] = np.where(context.vol30 > context.vol_reference, "high", "low")
    return context


def first_breakouts(frame, pool, params):
    """Keep the frozen trend and range breakout. Omit all squeeze, volume and model gates."""
    bars = aggregate(frame, "4h")
    upper = bars.high.shift().rolling(params["range_lookback"]).max()
    clears = bars.close > upper * (1 + params["breakout_bps"] / 10_000)
    known = clears.set_axis(bars.date + pd.Timedelta(hours=4))
    breakout = known.loc[pool.decision_time].set_axis(pool.index)
    return breakout & breakout.groupby(pool.leg).cumsum().eq(1)


def load_archive(run):
    report = json.loads((run / "results.json").read_text())
    plan, result = report["plan"], report["results"][STRATEGY]
    only = HourlyExitPolicy(momentum_hours=None, momentum_return_pct=None)
    if (
        report["status"] != "completed"
        or plan["symbol"] != "BTC"
        or plan["round_trip_fee"] != 0.001
        or HourlyExitPolicy(**plan["policy"]) != only
        or HourlyExitPolicy(**result["sides"]["B"]["exit_policy"]) != only
    ):
        raise ValueError("Expected a completed BTC MA48-only archive at 10 bps round trip")
    ledger = f"{STRATEGY}/opportunities-B.feather"
    files = {
        name: hashlib.sha256((run / name).read_bytes()).hexdigest()
        for name in ("results.json", "input.feather", "funding.csv", ledger)
    }
    if (
        files["input.feather"] != plan["data_sha256"]
        or files["funding.csv"] != plan["funding_sensitivity"]["sha256"]
    ):
        raise ValueError("Candle or funding history mismatch")
    frame, pool = pd.read_feather(run / "input.feather"), pd.read_feather(run / ledger)
    if not frame.date.diff().iloc[1:].eq(STEP).all() or not pool.status.eq("closed").all():
        raise ValueError(
            "Requires continuous candles and fully resolved controls. Do not drop missing outcomes."
        )
    # Rebuild the complete decision grid and leg ages, including warmup before the first fold.
    bars = analyze(frame, "BTC", STRATEGY, params=result["params"], use_czsc=False)
    bars = bars.loc[(bars.date + STEP).dt.floor("4h").eq(bars.date + STEP)].copy()
    up = bars.trend.eq("up")
    bars["age_hours"] = (up.groupby((~up).cumsum()).cumsum() - 1) * 4
    folds = plan["folds"]
    eligible = pd.concat(
        [
            bars.loc[
                up & bars.date.ge(pd.Timestamp(f["val_start"])) & bars.date.lt(pd.Timestamp(f["val_end"]))
            ].assign(fold=f["fold_index"])
            for f in folds
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(pool.date, eligible.date)
    np.testing.assert_array_equal(pool.fold, eligible.fold)
    np.testing.assert_array_equal(pool.decision_time, pool.date + STEP)
    np.testing.assert_array_equal(pool.entry_time, pool.decision_time)
    np.testing.assert_array_equal(
        pool.leg.ne(pool.leg.shift()), eligible.age_hours.eq(0) | pool.index.to_series().eq(0)
    )
    candidate = eligible.enter_long.eq(1)
    for arm, qualifies in {
        "rule": candidate,
        "model": candidate & pool.probability_24h.ge(result["sides"]["B"]["probability_threshold"]),
        "regression": candidate & pool.predicted_exit_net_return.gt(0),
    }.items():
        first = qualifies & qualifies.groupby(pool.leg).cumsum().eq(1)
        np.testing.assert_array_equal(pool[arm], first)
        if pool.loc[first, "leg"].duplicated().any():
            raise ValueError("A trend leg is reused")
    labels = HourlyExitMarket(frame, only).labels(pool.date, "B")
    pd.testing.assert_frame_equal(pool[["entry_time", "exit_time"]], labels[["entry_time", "exit_time"]])
    for key in ("entry_price", "exit_price", "signal_ma", "holding_hours", NET, "next_open_24h_net"):
        np.testing.assert_allclose(pool[key], labels[key], rtol=0, atol=1e-12)
    rates = pd.read_csv(run / "funding.csv", converters={"funding_rate": float})
    rates = rates.set_index(
        pd.to_datetime(rates.funding_time, unit="ms", utc=True).dt.as_unit("ns")
    ).funding_rate
    np.testing.assert_allclose(
        pool.net_after_funding, pool[NET] - funding_costs(pool, "B", frame, rates), rtol=0, atol=1e-12
    )
    # Hold the entries fixed even for the return regressor. Only the exit changes.
    original = HourlyExitMarket(frame, HourlyExitPolicy()).labels(pool.date, "B")
    pool["with_timeout"] = original[NET]
    pool["timeout_hours"] = original.holding_hours
    pool["above_ma"] = eligible.close.gt(pool.signal_ma)
    pool["age_hours"] = eligible.age_hours
    pool["age"] = pd.cut(
        pool.age_hours, [0, 24, 72, np.inf], right=False, labels=["0-24", "24-72", "72+"]
    ).astype(str)
    pool["year"] = pool.entry_time.dt.year
    pool["breakout"] = first_breakouts(frame, pool, result["params"])
    if not np.isfinite(pool[[NET, "net_after_funding", "with_timeout", "next_open_24h_net"]]).all().all():
        raise ValueError("Incomplete exit or control returns")
    return pool.join(phases(frame, pool.decision_time)), plan, result, files


def assignment_weights(options):
    """Exact marginal leg probabilities for uniform distinct assignments across ALL periods.

    Each alert has a list of eligible legs. Retire a leg when no later slot can use it.
    Counting feasible suffixes avoids giving the first slot priority over a scarce leg.
    """
    future = [frozenset()] * (len(options) + 1)
    for i in reversed(range(len(options))):
        future[i] = future[i + 1].union(options[i])

    def choices(i, used):
        for leg in options[i]:
            if leg not in used:
                yield leg, (used | {leg}) & future[i + 1]

    @cache
    def count(i, used):
        if i == len(options):
            return 1
        return sum(count(i + 1, nxt) for _, nxt in choices(i, used))

    total = count(0, frozenset())
    if not total:
        raise ValueError("No distinct trend-leg assignment")
    prefixes = Counter({frozenset(): 1})
    weights = []
    for i in range(len(options)):
        marginal, following = Counter(), Counter()
        for used, paths in prefixes.items():
            for leg, nxt in choices(i, used):
                suffixes = count(i + 1, nxt)
                if suffixes:
                    marginal[leg] += paths * suffixes
                    following[nxt] += paths
        weights.append({leg: n / total for leg, n in marginal.items()})
        prefixes = following
    return weights


def match(pool, arm):
    actual = pool.loc[pool[arm]].copy()
    if actual.empty or actual.leg.duplicated().any():
        raise ValueError("Expected alerts in distinct legs")
    means = {key: group.groupby("leg")[NET].mean() for key, group in pool.groupby(MATCH)}
    candidates = [means[key] for key in actual[MATCH].itertuples(index=False, name=None)]
    weights = assignment_weights([tuple(m.index) for m in candidates])
    actual["phase_random"] = [
        sum(w * m[leg] for leg, w in wt.items()) for m, wt in zip(candidates, weights, strict=True)
    ]
    actual["possible_legs"] = list(map(len, weights))
    # Same leg, same ex-ante phase and age. Include the actual time in the uniform null.
    grouped = pool.groupby([*MATCH, "leg"])
    actual["times"] = grouped[NET].transform("size")
    for source, target in [
        (NET, "timing_random"),
        ("net_after_funding", "funded_random"),
        ("holding_hours", "random_hours"),
        ("with_timeout", "timeout_random"),
        ("next_open_24h_net", "fixed_random"),
    ]:
        actual[target] = grouped[source].transform("mean")
    actual["phase_excess"] = actual[NET] - actual.phase_random
    actual["timing_excess"] = actual[NET] - actual.timing_random
    actual["funded_excess"] = actual.net_after_funding - actual.funded_random
    actual["timeout_delta"] = actual[NET] - actual.with_timeout
    actual["timeout_excess_delta"] = actual.timing_excess - (actual.with_timeout - actual.timeout_random)
    actual["fixed_delta"] = actual[NET] - actual.next_open_24h_net
    return actual


def timing_diagnostics(pool, t):
    """Replay uniform random timing within each fixed leg. Trim both samples symmetrically."""
    groups = pool.groupby([*MATCH, "leg"])[NET]
    rng = np.random.default_rng(SEED)
    returns = np.column_stack(
        [
            rng.choice(groups.get_group(key).to_numpy(), size=DRAWS)
            for key in t[[*MATCH, "leg"]].itertuples(index=False, name=None)
        ]
    )
    means = returns.mean(axis=1)
    observed = t[NET].mean()
    tails = (1 + (means >= observed).sum()) / (DRAWS + 1)
    # This sensitivity drops a different top three in every simulated sample.
    trimmed = np.sort(returns, axis=1)[:, :-3].mean(axis=1) if len(t) > 3 else None
    other_times = t.loc[t.times > 1]
    no_age = pool.groupby(["fold", "leg", "phase", "above_ma"])[NET].transform("mean")
    return {
        "draws": DRAWS,
        "random_mean": means.mean(),
        "random_interval_95": np.quantile(means, [0.025, 0.975]),
        "fraction_random_at_least_observed": tails,
        "excess_without_age_matching": observed - no_age.loc[t.index].mean(),
        "exclude_actual_time_n": len(other_times),
        "exclude_actual_time_excess": (
            other_times.timing_excess * other_times.times / (other_times.times - 1)
        ).mean(),
        "both_trim_3_random": trimmed.mean() if trimmed is not None else None,
        "both_trim_3_excess": t[NET].sort_values().iloc[:-3].mean() - trimmed.mean()
        if trimmed is not None
        else None,
    }


def block_intervals(trades, nfolds, length, *, cols=None):
    """Resample paired totals and counts, keeping zero-alert periods in the calendar."""
    cols = cols or [
        NET,
        "broad_excess",
        "phase_excess",
        "timing_excess",
        "net_after_funding",
        "funded_excess",
        "timeout_delta",
        "timeout_excess_delta",
        "fixed_delta",
        "breakout_delta",
    ]
    by_fold = trades.groupby("fold")
    sums = by_fold[cols].sum().reindex(range(nfolds), fill_value=0).to_numpy()
    counts = by_fold.size().reindex(range(nfolds), fill_value=0).to_numpy()
    rng = np.random.default_rng(SEED)
    starts = rng.integers(nfolds, size=(DRAWS, (nfolds + length - 1) // length))
    ids = (starts[:, :, None] + np.arange(length)).reshape(DRAWS, -1)[:, :nfolds] % nfolds
    n = counts[ids].sum(axis=1)
    valid = n > 0
    averages = sums[ids[valid]].sum(axis=1) / n[valid, None]
    return dict(zip(cols, np.quantile(averages, [0.025, 0.975], axis=0).T, strict=True))


def summary(t):
    x = t[NET]
    return {
        "n": len(t),
        "wins": x.gt(0).sum(),
        "mean": x.mean(),
        "median": x.median(),
        "funded": t.net_after_funding.mean(),
        "phase_random": t.phase_random.mean(),
        "phase_excess": t.phase_excess.mean(),
        "timing_random": t.timing_random.mean(),
        "timing_excess": t.timing_excess.mean(),
        "funded_excess": t.funded_excess.mean(),
    }


def diagnose(pool, arm, reference, nfolds):
    t = match(pool, arm)
    x = t[NET]
    broad = pd.DataFrame(reference["folds"]).set_index("fold")
    counts = t.groupby("fold").size().reindex(range(nfolds), fill_value=0)
    np.testing.assert_array_equal(broad.closed, counts)
    np.testing.assert_allclose(
        broad["mean"], t.groupby("fold")[NET].mean().reindex(range(nfolds)), atol=1e-12
    )
    t["broad_excess"] = x - t.fold.map(broad.random_mean)
    np.testing.assert_allclose(t.broad_excess.mean(), reference["excess"], atol=1e-12)
    simple = pool.loc[pool.breakout].set_index("leg")
    t["breakout_entry"] = t.leg.map(simple.entry_time)
    t["breakout_net"] = t.leg.map(simple[NET])
    if not t.breakout_entry.le(t.entry_time).all():
        raise ValueError("Every alert must have a contemporaneous or earlier breakout in its leg")
    t["breakout_delta"] = x - t.breakout_net
    t["duration"] = pd.cut(t.holding_hours, [0, 24, 48, np.inf], labels=["1-24", "25-48", "49+"])
    groups = {
        k: {name: summary(g) for name, g in t.groupby(k, observed=True)}
        for k in ("year", "phase", "age", "volatility", "duration")
    }
    folds = t.groupby("fold")[[NET, "broad_excess", "phase_excess", "timing_excess"]].mean()
    report = {
        **summary(t),
        "active": len(folds),
        "positive_periods": folds.gt(0).sum().to_dict(),
        "archive_random": reference["random_mean"],
        "archive_excess": reference["excess"],
        "archive_tail": reference["fraction_random_at_least_observed"],
        "archive_screen": reference["research_screen_passed"],
        "quantiles": x.quantile([0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1]).to_dict(),
        "avg_win": x[x > 0].mean(),
        "avg_loss": x[x < 0].mean(),
        "top3_fraction_of_net_sum": x.nlargest(3).sum() / x.sum() if x.sum() else None,
        "max_loss_streak": x.lt(0).groupby(x.ge(0).cumsum()).sum().max(),
        "duration_mean": t.holding_hours.mean(),
        "duration_random": t.random_hours.mean(),
        "overlaps": (t.entry_time < t.exit_time.cummax().shift()).sum(),
        "funded_plus_10bp": t.net_after_funding.mean() - 0.001,
        "timing_set_size": t.times.agg(["min", "median", "max"]).to_dict(),
        "timing_checks": timing_diagnostics(pool, t),
        "timing_wins": t.timing_excess.gt(0).sum(),
        "timing_median": t.timing_excess.median(),
        "first_breakout": {
            "all_n": len(simple),
            "all_mean": simple[NET].mean(),
            "same_leg_mean": t.breakout_net.mean(),
            "same_time": t.breakout_entry.eq(t.entry_time).sum(),
            "better": t.breakout_delta.gt(0).sum(),
            "worse": t.breakout_delta.lt(0).sum(),
            "same_leg_delta": t.breakout_delta.mean(),
        },
        "single_possible_leg": t.possible_legs.eq(1).sum(),
        "same_entries": {
            "timeout_mean": t.with_timeout.mean(),
            "timeout_hours": t.timeout_hours.mean(),
            "timeout_random": t.timeout_random.mean(),
            "delta": t.timeout_delta.mean(),
            "delta_median": t.timeout_delta.median(),
            "better": t.timeout_delta.gt(0).sum(),
            "worse": t.timeout_delta.lt(0).sum(),
            "unchanged": t.timeout_delta.eq(0).sum(),
            "incremental_timing_excess": t.timeout_excess_delta.mean(),
            "fixed_24h_mean": t.next_open_24h_net.mean(),
            "fixed_24h_random": t.fixed_random.mean(),
            "delta_vs_fixed": t.fixed_delta.mean(),
        },
        "intervals_95": {length: block_intervals(t, nfolds, length) for length in (1, 2)},
        "groups": groups,
        "by_phase_and_year": {
            phase: {year: summary(g) for year, g in sub.groupby("year")} for phase, sub in t.groupby("phase")
        },
        "without_year": {year: summary(t[t.year != year]) for year in sorted(t.year.unique())},
        "without_best": {k: summary(t.drop(x.nlargest(k).index)) for k in (1, 3, 5)},
        "last_4_periods": summary(t[t.fold >= nfolds - 4]),
        "windows_4_periods": [summary(t[t.fold.between(start, start + 3)]) for start in range(nfolds - 3)],
        "periods": [summary(t[t.fold == i]) if counts.loc[i] else {"n": 0} for i in range(nfolds)],
    }
    keep = [
        "fold",
        "entry_time",
        "exit_time",
        "leg",
        "phase",
        "volatility",
        "age_hours",
        "above_ma",
        "daily_close",
        "ma200",
        "ma200_change_20d",
        "vol30",
        "vol_reference",
        "probability_24h",
        "predicted_exit_net_return",
        "entry_price",
        "exit_price",
        "holding_hours",
        NET,
        "net_after_funding",
        "with_timeout",
        "timeout_hours",
        "next_open_24h_net",
        "phase_random",
        "phase_excess",
        "possible_legs",
        "timing_random",
        "times",
        "timing_excess",
        "funded_random",
        "random_hours",
        "timeout_random",
        "fixed_random",
        "breakout_entry",
        "breakout_net",
    ]
    return report, t[keep].assign(arm=arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New diagnostics directory")
    args = parser.parse_args()
    pool, plan, result, files = load_archive(args.run)
    reports, rows = {}, []
    for arm in ARMS:
        reports[arm], ledger = diagnose(pool, arm, result["sides"]["B"]["arms"][arm], len(plan["folds"]))
        rows.append(ledger)
    metadata = {
        "strategy": STRATEGY,
        "side": "B",
        "policy": plan["policy"],
        "fee": plan["round_trip_fee"],
        "hashes": files,
        "folds": plan["folds"],
        "opportunities": len(pool),
        "legs": pool.leg.nunique(),
        "params": result["params"],
        "threshold": result["sides"]["B"]["probability_threshold"],
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "archive_random_draws": result["draws"],
        "units": "fractions; periods and years attributed to the actual signal and entry respectively",
        "rule_model_shared": (pool.rule & pool.model).sum(),
        "rule_regression_shared": (pool.rule & pool.regression).sum(),
        "fold_max_probability": pool.groupby("fold").probability_24h.max().to_list(),
        "arms": reports,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "results.json").write_text(
        json.dumps(to_json_safe(metadata), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pd.concat(rows, ignore_index=True).to_csv(args.output / "trades.csv", index=False)
    print(args.output)


if __name__ == "__main__":
    main()
