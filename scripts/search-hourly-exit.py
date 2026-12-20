#!/usr/bin/env python3
"""Select hourly exit profiles on the early rolling periods, before later diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.hourly_exit import HourlyExitMarket, HourlyExitPolicy
from btc_select.price_action_research import _bounded
from btc_select.signals import alert_eligibility, first_alerts, first_qualified
from btc_select.strategy import analyze
from btc_select.validation import normalize_ohlcv_frame


def _write(path: Path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        + "\n"
    )


def grid():
    out = []
    for ma in (24, 48, 72):
        for hours in (3, 6, 12):
            for pct in (0.5, 1.0, 1.5, 2.0):
                out.append(
                    HourlyExitPolicy(
                        ma_hours=ma, momentum_hours=hours, momentum_return_pct=pct
                    )
                )
            for multiple in (0.5, 1.0, 1.5, 2.0):
                out.append(
                    HourlyExitPolicy(
                        ma_hours=ma,
                        momentum_hours=hours,
                        momentum_return_pct=None,
                        momentum_atr_multiple=multiple,
                    )
                )
        out.append(
            HourlyExitPolicy(ma_hours=ma, momentum_hours=None, momentum_return_pct=None)
        )
    return out


def serial(policy):
    return {
        "timeframe": policy.timeframe,
        "ma_hours": policy.ma_hours,
        "momentum_hours": policy.momentum_hours,
        "momentum_return_pct": policy.momentum_return_pct,
        "momentum_atr_multiple": policy.momentum_atr_multiple,
        "atr_hours": policy.atr_hours,
    }


def score(pool: pd.DataFrame, selected: pd.Series, folds: list[dict]) -> dict:
    selected_pool = pool.loc[selected]
    fold_results = []
    for fold in folds:
        part = selected_pool.loc[selected_pool.fold.eq(fold["fold_index"])]
        closed = part.loc[part.status.eq("closed") & part.exit_time.le(fold["val_end"])]
        mean = float(closed.exit_net_return.mean()) if len(closed) else None
        fold_results.append(
            {
                "fold": fold["fold_index"],
                "alerts": len(part),
                "closed": len(closed),
                "mean": mean,
            }
        )
    random_by_fold = []
    for fold in folds:
        eligible = pool.loc[pool.fold.eq(fold["fold_index"])]
        eligible = eligible.loc[
            eligible.status.eq("closed") & eligible.exit_time.le(fold["val_end"])
        ]
        means = eligible.groupby("leg").exit_net_return.mean()
        random_by_fold.append(float(means.mean()) if len(means) else None)
    count = sum(f["closed"] for f in fold_results)
    mean = (
        sum((f["mean"] or 0.0) * f["closed"] for f in fold_results) / count
        if count
        else None
    )
    random_total = sum(
        (r or 0.0) * f["closed"]
        for r, f in zip(random_by_fold, fold_results, strict=True)
    )
    random_mean = random_total / count if count else None
    positive = sum(f["mean"] is not None and f["mean"] > 0 for f in fold_results)
    positive_excess = sum(
        f["mean"] is not None and r is not None and f["mean"] > r
        for f, r in zip(fold_results, random_by_fold, strict=True)
    )
    blocks = np.random.default_rng(20261220).integers(
        0, len(folds), size=(4000, len(folds))
    )
    totals = np.array([(f["mean"] or 0.0) * f["closed"] for f in fold_results])
    counts = np.array([f["closed"] for f in fold_results])
    den = counts[blocks].sum(axis=1)
    boot = totals[blocks].sum(axis=1)[den > 0] / den[den > 0]
    interval = np.quantile(boot, [0.025, 0.975]).tolist() if len(boot) else None
    excess = (
        mean - random_mean if mean is not None and random_mean is not None else None
    )
    return {
        "alerts": int(selected_pool.shape[0]),
        "closed": count,
        "mean": mean,
        "random_mean": random_mean,
        "excess": excess,
        "positive_folds": positive,
        "positive_excess_folds": positive_excess,
        "active_folds": sum(f["closed"] > 0 for f in fold_results),
        "total_folds": len(folds),
        "quarter_block_mean_interval_95": interval,
        "folds": fold_results,
    }


def rank(item):
    metric = item["metrics"]["rule"]
    return (
        metric["closed"] >= 16,
        min(metric["positive_folds"], metric["positive_excess_folds"]),
        metric["excess"] if metric["excess"] is not None else -math.inf,
        metric["mean"] if metric["mean"] is not None else -math.inf,
        metric["closed"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = pd.read_feather(args.data)
    frame = normalize_ohlcv_frame(source)
    experiments = {}
    all_dates = set()
    for report_path in args.baseline:
        report = json.loads(report_path.read_text())
        manifest = report["manifest"]
        early = [
            {
                **fold,
                "val_start": pd.Timestamp(fold["val_start"]),
                "val_end": pd.Timestamp(fold["val_end"]),
            }
            for fold in manifest["early_folds"]
        ]
        settings = manifest["settings"]
        for name, previous in report["results"].items():
            analyzed = analyze(
                frame,
                settings["symbol"],
                name,
                use_czsc=False,
                params=previous["selection"]["params"],
            )
            base = _bounded(
                analyzed,
                early,
                opportunity_period=settings.get("opportunity_periods", {}).get(
                    name, "4h"
                ),
            )
            scores = base.copy()
            chosen = previous["selection"]["models"]
            for side in ("B", "S"):
                selected = chosen[side]
                cache = (
                    report_path.parent
                    / name
                    / f"selection-{selected['model']['name']}-{side}.feather"
                )
                if not cache.is_file():
                    archive_root = (
                        Path.home()
                        / ".local/share/btc-select-research"
                        / (
                            "ma144-24h-20261220"
                            if name == "Ma144MacdReversal"
                            else "price-action-20261220-reproduced"
                        )
                    )
                    cache = (
                        archive_root
                        / name
                        / f"selection-{selected['model']['name']}-{side}.feather"
                    )
                if not cache.is_file():
                    raise FileNotFoundError(
                        f"Archived selection probabilities are missing: {cache}"
                    )
                probs = pd.read_feather(cache)[["date", f"prob_{side}"]]
                scores = scores.merge(
                    probs, on="date", how="left", suffixes=("", "_archived")
                )
            signals = {}
            for side in ("B", "S"):
                threshold = chosen[side]["threshold"]
                signals[side] = {
                    "rule": first_qualified(
                        scores, side, pd.Series(True, index=scores.index)
                    ),
                    "model": first_alerts(scores, side, threshold),
                }
                elig = alert_eligibility(scores, side) & scores.random_opportunity
                all_dates.update(scores.loc[elig, "date"].tolist())
            experiments[name] = (scores, early, signals)
    unique_dates = pd.Series(sorted(all_dates), dtype="datetime64[ns, UTC]")
    policies = grid()
    results = {}
    for index, policy in enumerate(policies):
        print(f"policy {index + 1}/{len(policies)} {serial(policy)}", flush=True)
        market = HourlyExitMarket(frame, policy)
        labels = {}
        for side in ("B", "S"):
            label = market.labels(unique_dates, side).set_index(unique_dates)
            labels[side] = label
        for name, (scores, early, signals) in experiments.items():
            results.setdefault(name, {})
            for side in ("B", "S"):
                elig = alert_eligibility(scores, side) & scores.random_opportunity
                pool = scores.loc[elig, ["date", "fold", f"leg_{side}"]].rename(
                    columns={f"leg_{side}": "leg"}
                )
                pool = pool.join(labels[side], on="date")
                results[name].setdefault(side, []).append(
                    {
                        "policy": serial(policy),
                        "metrics": {
                            arm: score(pool, mask.loc[pool.index], early)
                            for arm, mask in signals[side].items()
                        },
                    }
                )
    chosen = {}
    for name, sides in results.items():
        chosen[name] = {}
        for side, candidates in sides.items():
            chosen[name][side] = max(candidates, key=rank)
    report = {
        "status": "completed",
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "early_folds": [
            {
                k: (v.isoformat() if isinstance(v, pd.Timestamp) else v)
                for k, v in f.items()
            }
            for f in next(iter(experiments.values()))[1]
        ],
        "grid_size": len(policies),
        "selection_rule": "Choose one profile per strategy and side using only the early rule arm. Rank by >=16 closed alerts, minimum positive and random-beating folds, excess over deterministic eligible-leg random expectancy, mean, then count. The model arm is evidence only.",
        "candidates": results,
        "selected": chosen,
    }
    _write(args.output / "results.json", report)
    _write(args.output / "selected-policy.json", chosen)
    print(args.output / "results.json")


if __name__ == "__main__":
    main()
