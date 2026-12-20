#!/usr/bin/env python3
"""Walk-forward study of BTC 4h signals with 15m isolated-margin risk monitoring."""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.candles import STEP, aggregate
from btc_select.experiment_config import validate_resources
from btc_select.isolated_exit import FOUR_HOURS, IsolatedMarket, IsolatedRisk, TrendExit
from btc_select.price_action_research import _write
from btc_select.rule_exit_research import _draw_controls, regression_scores
from btc_select.signals import alert_eligibility, first_qualified
from btc_select.strategy import analyze
from btc_select.validation import WINDOW_SPECS

ROOT = Path(__file__).resolve().parents[1]
NET = "exit_net_return"
SYMBOL = "BTC-USDT-SWAP"


def checksum(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_inputs(args, cfg):
    end = pd.Timestamp(cfg["end_exclusive"]).tz_convert("UTC")
    days = cfg["history_days"]
    if type(days) is not int or days < 465 or end.floor(FOUR_HOURS) != end:
        raise ValueError("Expected at least 465 days ending on a UTC 4h boundary")
    start = end - pd.Timedelta(days=days)

    expected = pd.date_range(start, end, freq=STEP, inclusive="left").as_unit("ns")

    def read(file):
        data = pd.read_feather(file)
        data = data.loc[data.date.between(start, end, inclusive="left")].reset_index(drop=True)
        if not pd.DatetimeIndex(data.date).as_unit("ns").equals(expected):
            raise ValueError(f"{file.name} must cover the selected UTC range exactly")
        return data

    frame, marks = read(args.data), read(args.marks)
    f = pd.read_csv(args.funding, converters={"funding_rate": float})
    f = f.loc[f.instrument_name.eq(SYMBOL)]
    rates = f.set_index(pd.to_datetime(f.funding_time, unit="ms", utc=True).dt.as_unit("ns")).funding_rate
    span = WINDOW_SPECS[cfg["fit_window"]] or pd.Timedelta(days=365)
    # Leave at least ten days of follow-up. This is not an exit deadline.
    count = (days - span.days - 10) // 90
    if count < 1:
        raise ValueError("Not enough history for this fit window and a 90-day validation period")
    # Pin the same validation dates when the user shortens the history.
    first = end - pd.Timedelta(days=10 + count * 90)
    folds = [
        {
            "fold_index": i,
            "val_start": first + pd.Timedelta(days=i * 90),
            "val_end": first + pd.Timedelta(days=(i + 1) * 90),
        }
        for i in range(count)
    ]
    return frame, marks, rates, folds


def opportunities(a, side, folds, params):
    at = a.date + STEP
    bars = a.loc[at.eq(at.dt.floor(FOUR_HOURS))].copy()
    eligible = alert_eligibility(bars, side)
    bars["leg"] = (~eligible).cumsum()
    age = (eligible.groupby(bars.leg).cumsum() - 1) * 4
    bars["age"] = pd.cut(age, [0, 24, 72, np.inf], right=False, labels=["0-24", "24-72", "72+"])
    dist = bars["%-distance_ma60_1d"]
    slope = bars["%-slope_ma60_1d"]
    bars["phase"] = np.select(
        [(dist > 0) & (slope > 0), (dist < 0) & (slope < 0)],
        ["up", "down"],
        default="mixed",
    )
    hourly = aggregate(a, "1h")
    ma = hourly.close.rolling(48).mean().set_axis(hourly.date + pd.Timedelta(hours=1))
    bars["above_ma"] = bars.close > (bars.date + STEP).map(ma)
    window = params["range_lookback"]
    pad = params["breakout_bps"] / 10000
    candles = aggregate(a, "4h")
    if side == "B":
        clears = candles.close.gt(candles.high.shift().rolling(window).max() * (1 + pad))
    else:
        clears = candles.close.lt(candles.low.shift().rolling(window).min() * (1 - pad))
    bars["breakout"] = (bars.date + STEP).map(clears.set_axis(candles.date + FOUR_HOURS))
    bars = bars.loc[bars.date.between(folds[0]["val_start"], folds[-1]["val_end"], inclusive="left")].copy()
    bars["fold"] = (bars.date - folds[0]["val_start"]) // pd.Timedelta(days=90)
    bars["rule"] = first_qualified(bars, side, pd.Series(True, index=bars.index))
    pool = bars.loc[
        alert_eligibility(bars, side),
        ["date", "fold", "leg", "age", "phase", "above_ma", "rule", "breakout"],
    ].copy()
    pool["breakout"] &= pool.breakout.groupby(pool.leg).cumsum().eq(1)
    return bars, pool


def forecasts(a, market, folds, side, features, target, cfg, check_budget):
    settings = {
        "feature_sets": {"fixed": {"include": features}},
        "xgb_sets": {"fixed": cfg["xgb"]},
        "seed": cfg["seed"],
        "resources": cfg["resources"],
    }
    selected = {
        "model": {"features": "fixed", "window": cfg["fit_window"], "xgb": "fixed"},
        "features": features,
    }
    return regression_scores(
        a,
        market,
        folds,
        side=side,
        selected=selected,
        settings=settings,
        check_budget=check_budget,
        target_column=target,
    )


def summarize(pool, arm, nfolds, cfg):
    t = pool.loc[pool[arm]].copy()
    if t.leg.duplicated().any():
        raise ValueError("Repeated alert in a single trend leg")
    folds = [{"fold": i, "alerts": int(t.fold.eq(i).sum())} for i in range(nfolds)]
    out = {
        "alerts": len(t),
        "closed": int(t[NET].count()),
        "folds": folds,
        "liquidations": int(t.liquidated.sum()),
        "reasons": t.exit_reason.value_counts().to_dict(),
    }
    if not len(t) or not pool.status.eq("closed").all():
        out["control_status"] = "no_alerts" if not len(t) else "incomplete_follow_up"
        return out
    draws = cfg["random_draws"]
    rng = np.random.default_rng(cfg["seed"])
    random = _draw_controls(pool, folds, draws, rng)
    # A second, more restrictive timing benchmark fixes the selected leg and
    # matches UTC fold, daily regime, elapsed leg age and 1h MA48 position.
    t["same_leg"] = t.matched_mean
    t["times"] = t.matched_count
    t["timing_excess"] = t[NET] - t.same_leg
    if random is not None:
        t["broad_excess"] = t[NET] - t.fold.map({f["fold"]: f.get("random_mean") for f in folds})
        out.update(
            random_mean=random.mean(),
            excess=t[NET].mean() - random.mean(),
            tail=(1 + (random >= t[NET].mean()).sum()) / (len(random) + 1),
        )
    for f in folds:
        z = t[t.fold.eq(f["fold"])]
        f.update(
            mean=z[NET].mean(),
            same_leg=z.same_leg.mean(),
            timing_excess=z.timing_excess.mean(),
            liquidations=int(z.liquidated.sum()),
        )
    cols = [NET, "timing_excess"] + (["broad_excess"] if random is not None else [])
    grouped = t.groupby("fold")
    totals = grouped[cols].sum().reindex(range(nfolds), fill_value=0).to_numpy()
    counts = grouped.size().reindex(range(nfolds), fill_value=0).to_numpy()
    samples = rng.integers(nfolds, size=(draws, nfolds))
    sizes = counts[samples].sum(axis=1)
    resampled = totals[samples[sizes > 0]].sum(axis=1) / sizes[sizes > 0, None]
    out.update(
        control_status="matched" if random is not None else "broad_unavailable",
        mean=t[NET].mean(),
        median=t[NET].median(),
        wins=int(t[NET].gt(0).sum()),
        mean_hours=t.holding_hours.mean(),
        mean_ex_top3=t[NET].sort_values(ascending=False).iloc[3:].mean(),
        same_leg=t.same_leg.mean(),
        timing_excess=t.timing_excess.mean(),
        median_matched_times=t.times.median(),
        single_time=int(t.times.eq(1).sum()),
        positive_folds=sum(f["mean"] > 0 for f in folds),
        beats_random=sum(f["mean"] > f.get("random_mean", np.nan) for f in folds),
        beats_same_leg=sum(f["timing_excess"] > 0 for f in folds),
        positive_and_beats_same_leg=sum(f["mean"] > 0 and f["timing_excess"] > 0 for f in folds),
        intervals=dict(zip(cols, np.quantile(resampled, [0.025, 0.975], axis=0).T, strict=True)),
    )
    return out


def run(args):
    start = time.monotonic()
    cfg = json.loads(args.config.read_text())
    resources = validate_resources(cfg["resources"])
    cfg["resources"] = resources

    def check_budget():
        if time.monotonic() - start > resources["max_runtime_seconds"]:
            raise TimeoutError("Research time budget exhausted")
        if (
            args.output.is_dir()
            and sum(p.stat().st_size for p in args.output.iterdir()) > resources["max_disk_bytes"]
        ):
            raise ValueError("Research output size exceeded the disk budget")

    if cfg["strategy"] != "SqueezeTrend4h":
        raise ValueError("Expected SqueezeTrend4h")
    if not cfg["policies"] or not all(re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in cfg["policies"]):
        raise ValueError("Expected named exit policies")
    if set(cfg["feature_sets"]) != {"4h", "multi"}:
        raise ValueError("Configure the 4h and multi feature groups separately")
    if cfg["random_draws"] < 1 or not 0 <= cfg["space_gate_pct"] < 100:
        raise ValueError("Invalid number of draws or excursion threshold")
    risk = IsolatedRisk(**cfg["risk"])
    frame, marks, rates, folds = load_inputs(args, cfg)
    a = analyze(frame, "BTC", cfg["strategy"], params=cfg["strategy_params"], use_czsc=False)
    features = {
        name: [c for c in a if c.startswith("%-") and c.endswith(tuple(suffixes))]
        for name, suffixes in cfg["feature_sets"].items()
    }
    if not all(features.values()):
        raise ValueError("Empty feature set")
    inputs = [args.data, args.marks, args.funding]
    frozen = None
    if args.prior_long:
        inputs.append(args.prior_long)
        prior = pd.read_feather(args.prior_long)
        frozen = prior.loc[
            prior.rule & prior.date.between(frame.date.iloc[0], frame.date.iloc[-1]),
            "date",
        ]
    out = {
        "config": cfg,
        "features": features,
        "start": frame.date.iloc[0],
        "bars": len(frame),
        "folds": folds,
        "sha256": {p.name: checksum(p) for p in inputs},
        "results": {},
        "fits": {},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    selected, archived = [], []
    for side in ("B", "S"):
        bars, base = opportunities(a, side, folds, cfg["strategy_params"])
        out["results"][side] = {}
        out["fits"][side] = {}
        for name, values in cfg["policies"].items():
            check_budget()
            market = IsolatedMarket(frame, marks, rates, TrendExit(**values), risk)
            pool = base.join(market.labels(base.date, side))
            matched = pool.groupby(["fold", "leg", "phase", "age", "above_ma"], observed=True)[NET]
            pool["matched_mean"] = matched.transform("mean")
            pool["matched_count"] = matched.transform("size")
            if side == "B" and frozen is not None:
                archived.append(market.labels(frozen, side).assign(policy=name))
            fits, predictions = {}, {}
            arms = ["rule", "breakout"]
            for family, columns in features.items():
                pred, fits[family] = forecasts(a, market, folds, side, columns, NET, cfg, check_budget)
                predictions[family] = bars.date.map(pred)
                pool[f"predicted_{family}"] = predictions[family]
                pool[family] = first_qualified(bars, side, predictions[family].gt(0))
                arms.append(family)
            best, fits["space"] = forecasts(
                a,
                market,
                folds,
                side,
                features["multi"],
                "best_4h_return",
                cfg,
                check_budget,
            )
            pool["predicted_space"] = pool.date.map(best)
            qualifies = predictions["multi"].gt(0)
            pool["dual"] = first_qualified(
                bars,
                side,
                qualifies & bars.date.map(best).gt(cfg["space_gate_pct"] / 100),
            )
            arms.append("dual")
            out["fits"][side][name] = fits
            out["results"][side][name] = {
                "opportunities": len(pool),
                "liquidations": int(pool.liquidated.sum()),
                "open": int(pool.status.ne("closed").sum()),
                "arms": {arm: summarize(pool, arm, len(folds), cfg) for arm in arms},
            }
            pool = pool.assign(policy=name, side=side)
            selected.append(pool.loc[pool[arms].any(axis=1)])
            pool.reset_index(drop=True).to_feather(args.output / f"{side}-{name}.feather")
            print(
                side,
                name,
                len(pool),
                "opportunities,",
                int(pool.status.ne("closed").sum()),
                "unresolved",
                flush=True,
            )
    pd.concat(selected).to_csv(args.output / "trades.csv", index=False)
    if archived:
        pd.concat(archived).to_csv(args.output / "prior-long.csv", index=False)
    _write(args.output / "results.json", out)
    check_budget()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "marks", "funding", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--prior-long",
        type=Path,
        help="Optional old long alerts for separate risk replay",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "examples/isolated-trend-4h.json")
    run(parser.parse_args())
