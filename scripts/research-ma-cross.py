#!/usr/bin/env python3
"""Offline 4h MA crossing study with calendar folds, known funding, and 20x isolated risk."""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.candles import STEP
from btc_select.experiment_config import validate_resources
from btc_select.isolated_exit import FOUR_HOURS, IsolatedRisk, TrendExit
from btc_select.ma_cross_research import (
    FundingCoverageMarket,
    calendar_folds,
    crossing_pool,
    pooled_forecasts,
    prepare_crossings,
    summarize,
)
from btc_select.ma_cross_strategy import CROSSINGS
from btc_select.price_action_research import _write
from btc_select.strategy import analyze

ROOT = Path(__file__).resolve().parents[1]


def checksum(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_inputs(args, cfg):
    start, end, fit_start = [pd.Timestamp(cfg[key]).tz_convert("UTC") for key in ("start_inclusive", "end_exclusive", "fit_start")]
    if any(t.floor(FOUR_HOURS) != t for t in (start, end, fit_start)):
        raise ValueError("Expected UTC 4h boundaries")
    if fit_start < start + pd.Timedelta(days=365) or not 1 <= cfg["followup_days"] <= 90:
        raise ValueError("Expected a full initial fit year and 1..90 follow-up days")
    validation_end = end - pd.Timedelta(days=cfg["followup_days"])
    if not fit_start < validation_end or end > pd.Timestamp.now(tz="UTC"):
        raise ValueError("Invalid validation range or incomplete candles")
    expected = pd.date_range(start, end, freq=STEP, inclusive="left").as_unit("ns")

    def read(file):
        data = pd.read_feather(file)
        data = data.loc[data.date.between(start, end, inclusive="left")].reset_index(drop=True)
        if not pd.DatetimeIndex(data.date).as_unit("ns").equals(expected):
            raise ValueError(f"{file.name} does not cover the requested continuous interval")
        return data

    frame, marks = read(args.data), read(args.marks)
    data = pd.read_csv(args.funding)
    data = data.loc[data.instrument_name.eq("BTC-USDT-SWAP")]
    rates = data.set_index(pd.to_datetime(data.funding_time, unit="ms", utc=True).dt.as_unit("ns")).funding_rate
    folds = calendar_folds(start, validation_end)
    train_folds = [fold for fold in folds if fold["val_start"] >= fit_start]
    if not train_folds:
        raise ValueError("No out-of-sample calendar quarter")
    return frame, marks, rates, folds, train_folds


def run(args):
    started = time.monotonic()
    cfg = json.loads(args.config.read_text())
    cfg["resources"] = validate_resources(cfg["resources"])
    if cfg["strategy"] != "MaCross4h" or not cfg["crossings"] or any(type(i) is not int or not 0 <= i < len(CROSSINGS) for i in cfg["crossings"]):
        raise ValueError("Expected distinct MaCross4h crossing IDs")
    if len(set(cfg["crossings"])) != len(cfg["crossings"]) or type(cfg["random_draws"]) is not int or cfg["random_draws"] < 1:
        raise ValueError("Duplicate crossing IDs or invalid random draws")
    if not cfg["policies"] or not all(re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in cfg["policies"]):
        raise ValueError("Expected named exit policies")

    def check_budget():
        if time.monotonic() - started > cfg["resources"]["max_runtime_seconds"]:
            raise TimeoutError("Research time budget exhausted")
        if args.output.exists() and sum(p.stat().st_size for p in args.output.rglob("*") if p.is_file()) > cfg["resources"]["max_disk_bytes"]:
            raise ValueError("Research disk budget exhausted")

    frame, marks, rates, folds, train_folds = load_inputs(args, cfg)
    a = analyze(frame, "BTC", "MaCross4h", use_czsc=False)
    bars, flags, features, finite = prepare_crossings(a, cfg["crossings"])
    risk = IsolatedRisk(**cfg["risk"])
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = [args.data, args.marks, args.funding]
    source_files = [Path(__file__), *[ROOT / "engine/btc_select" / name for name in (
        "ma_cross_strategy.py", "ma_cross_research.py", "isolated_exit.py", "rule_exit_research.py",
        "strategy.py", "candles.py", "signals.py", "training.py", "price_action_strategies.py", "validation.py",
    )]]
    out = {
        "config": cfg, "data_start": frame.date.iloc[0], "end_exclusive": frame.date.iloc[-1] + STEP,
        "feature_ready": (bars.loc[finite, "date"] + STEP).iloc[0],
        "bars": len(frame), "folds": folds, "train_folds": train_folds, "features": features,
        "crossing_definitions": [{"id": i, "name": CROSSINGS[i][0], "fast": CROSSINGS[i][1], "slow": CROSSINGS[i][2]} for i in cfg["crossings"]],
        "input_sha256": {str(p.resolve()): checksum(p) for p in inputs},
        "source_sha256": {p.name: checksum(p) for p in source_files}, "results": {}, "fits": {},
    }
    trades = []
    for policy, values in cfg["policies"].items():
        market = FundingCoverageMarket(frame, marks, rates, TrendExit(**values), risk)
        out["missing_funding"] = list(market.missing)
        out["irregular_funding"] = [{"time": t, "rate": r} for t, r in market.irregular.items()]
        out["results"][policy], out["fits"][policy] = {}, {}
        for side in ("B", "S"):
            check_budget()
            labels = market.labels(bars.date, side)
            predictions, records = pooled_forecasts(a, bars, flags, features, market, train_folds, side, cfg, check_budget)
            out["fits"][policy][side] = records
            out["results"][policy][side] = {}
            for i in cfg["crossings"]:
                name = CROSSINGS[i][0]
                pool = crossing_pool(bars, flags, finite, name, side, labels, folds, predictions)
                oos_ids = [f["fold_index"] for f in train_folds]
                oos = pool.loc[pool.fold.isin(oos_ids)].copy()
                diagnostic_ids = [f["fold_index"] for f in folds if f["fold_index"] not in oos_ids]
                initial = pool.loc[pool.fold.isin(diagnostic_ids)].copy()
                result = {
                    "oos": {arm: summarize(oos, arm, oos_ids, cfg) for arm in ("rule", "regression")},
                    "initial_rule": summarize(initial, "rule", diagnostic_ids, cfg),
                }
                out["results"][policy][side][name] = result
                pool["oos"] = pool.fold.isin(oos_ids)
                pool = pool.assign(policy=policy, side=side, crossing=name)
                trades.append(pool.loc[pool.rule].copy())
                pool.reset_index(drop=True).to_feather(args.output / f"{policy}-{side}-{name}.feather")
                print(policy, side, name, "rule", result["oos"]["rule"]["alerts"], "model", result["oos"]["regression"]["alerts"], flush=True)
                check_budget()
        _write(args.output / "results.partial.json", out)
    pd.concat(trades).to_csv(args.output / "trades.csv", index=False)
    out["runtime_seconds"] = time.monotonic() - started
    _write(args.output / "results.json", out)
    check_budget()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "marks", "funding", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "examples/ma-cross-4h.json")
    run(parser.parse_args())
