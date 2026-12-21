#!/usr/bin/env python3
"""Independently audit factor alignment and selected calculations without importing the feature module."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close_enough(actual, expected, tolerance=2e-9):
    if pd.isna(expected):
        return pd.isna(actual)
    return pd.notna(actual) and math.isclose(float(actual), float(expected), rel_tol=1e-7, abs_tol=tolerance)


def load(path, values, quality=False):
    frame = pd.read_csv(path)
    frame["time"] = pd.to_datetime(frame.bar_end_utc, utc=True)
    frame["available"] = frame.time + pd.Timedelta(hours=1)
    if quality:
        frame["quality_ok"] = pd.to_numeric(frame.vol_rel_diff, errors="coerce").abs().le(0.01)
    else:
        frame["quality_ok"] = True
    return frame.sort_values("time", kind="stable").reset_index(drop=True)


def latest(frame, decision, max_age):
    valid = frame.loc[frame.available.le(decision) & frame.time.le(decision)]
    if valid.empty:
        return None
    row = valid.iloc[-1]
    return row if decision - row.time <= pd.Timedelta(max_age) else None


def expected_change(frame, row, decision, col, hours):
    if row is None:
        return np.nan
    anchor = frame.loc[frame.time.eq(row.time - pd.Timedelta(hours=hours))]
    if anchor.empty or not bool(anchor.iloc[-1].quality_ok) or float(anchor.iloc[-1][col]) <= 0:
        return np.nan
    if not bool(row.quality_ok):
        return np.nan
    return float(row[col] / anchor.iloc[-1][col] - 1)


def expected_percentile(frame, current, decision, col, threshold):
    if current is None or not bool(current.quality_ok):
        return np.nan
    start = current.time - pd.Timedelta(days=30)
    valid = frame.loc[frame.time.gt(start) & frame.time.le(current.time)
                      & frame.available.le(decision) & frame.quality_ok]
    if len(valid) < threshold:
        return np.nan
    values = pd.to_numeric(valid[col]).to_numpy()
    value = float(current[col])
    return float(((values < value).sum() + 0.5 * (values == value).sum()) / len(values))


def expected_taker(frame, decision, horizon):
    last = latest(frame, decision, "8h")
    if last is None or not bool(last.quality_ok):
        return np.nan, np.nan, None
    count = int(pd.Timedelta(horizon) / pd.Timedelta("4h"))
    start = last.time - pd.Timedelta(horizon) + pd.Timedelta("4h")
    window = frame.loc[frame.time.between(start, last.time, inclusive="both")]
    if len(window) != count or not window.quality_ok.all() or not (window.available <= decision).all():
        return np.nan, np.nan, last
    buy = pd.to_numeric(window.buy_vol_btc).sum()
    sell = pd.to_numeric(window.sell_vol_btc).sum()
    total = buy + sell
    return ((buy - sell) / total, buy - sell, last) if total > 0 else (np.nan, np.nan, last)


def audit(args):
    rows = pd.read_csv(args.factors, low_memory=False)
    rows["decision_time"] = pd.to_datetime(rows.decision_time, utc=True)
    market = pd.read_feather(args.market)
    market["date"] = pd.to_datetime(market.date, utc=True)
    market = market.sort_values("date").reset_index(drop=True)
    daily = load(args.oi_daily, (("oi_btc", "oi_btc"),))
    oi4 = load(args.oi_4h, (("oi_btc", "oi_btc"),))
    taker = load(args.taker_4h, (), quality=True)

    prices = market.set_index("date")
    bars = prices.resample("4h", origin="start_day").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), count=("close", "size"))
    bars = bars.loc[bars["count"].eq(16)].copy()
    close = bars.close
    ret = close.pct_change(fill_method=None)
    rv24 = ret.rolling(6, min_periods=6).std(ddof=0)
    rv30 = ret.rolling(180, min_periods=180).std(ddof=0)
    eff24 = close.diff(6).abs() / close.diff().abs().rolling(6, min_periods=6).sum().replace(0, np.nan)
    clv = (2 * close - bars.high - bars.low) / (bars.high - bars.low).replace(0, np.nan)

    errors = []
    max_error = 0.0
    checked = {"candidate_rows": len(rows), "candidate_outcomes": 0, "oi_daily_changes": 0,
               "oi_percentiles": 0, "oi4_changes": 0, "taker_windows": 0, "ohlcv_factors": 0}
    if args.opportunities:
        base = pd.read_csv(args.opportunities, low_memory=False)
        base = base.loc[base.policy.eq("hard_stop_ma48") & base.is_rule.astype(bool)
                        & base.is_validation_candidate.astype(bool) & base.period.eq("validation")].copy()
        base["decision_time"] = pd.to_datetime(base.decision_time, utc=True)
        paired = rows.merge(base[["side", "decision_time", "status", "exit_net_return"]],
                            on=["side", "decision_time"], how="outer", suffixes=("", "_source"), indicator=True,
                            validate="one_to_one")
        if len(paired) != len(rows) or not paired._merge.eq("both").all():
            errors.append({"field": "candidate_pool", "feature_rows": len(rows), "source_rows": len(base),
                           "merge_counts": paired._merge.value_counts().to_dict()})
        else:
            for i, item in paired.iterrows():
                if item.status != item.status_source or not close_enough(item.exit_net_return, item.exit_net_return_source):
                    errors.append({"row": i, "field": "candidate_outcome", "decision_time": item.decision_time})
                checked["candidate_outcomes"] += 1
    for i, row in rows.iterrows():
        decision = row.decision_time
        d = latest(daily, decision, "30h")
        h = latest(oi4, decision, "8h")
        for label, source, current, age, horizons in (
            ("daily", daily, d, "30h", (24,)),
            ("4h", oi4, h, "8h", (4, 24)),
        ):
            expected = {hours: expected_change(source, current, decision, "oi_btc", hours)
                        for hours in horizons}
            for hours, value in expected.items():
                col = f"oi_change_{hours}h_daily" if label == "daily" else (
                    "oi_change_4h" if hours == 4 else "oi_change_24h_4h"
                )
                if not close_enough(row.get(col), value):
                    errors.append({"row": i, "field": col, "actual": row.get(col), "expected": value})
                checked["oi_daily_changes" if label == "daily" else "oi4_changes"] += 1
            if label == "daily":
                rank = expected_percentile(source, current, decision, "oi_btc", 20)
                if not close_enough(row.get("oi_percentile_30d_daily"), rank):
                    errors.append({"row": i, "field": "oi_percentile_30d_daily",
                                   "actual": row.get("oi_percentile_30d_daily"), "expected": rank})
                checked["oi_percentiles"] += 1
            else:
                rank = expected_percentile(source, current, decision, "oi_btc", 135)
                if not close_enough(row.get("oi_percentile_30d_4h"), rank):
                    errors.append({"row": i, "field": "oi_percentile_30d_4h",
                                   "actual": row.get("oi_percentile_30d_4h"), "expected": rank})
                checked["oi_percentiles"] += 1
        for horizon in ("4h", "24h"):
            imbalance, net, _ = expected_taker(taker, decision, horizon)
            col = f"taker_imbalance_{horizon}"
            if not close_enough(row.get(col), imbalance):
                errors.append({"row": i, "field": col, "actual": row.get(col), "expected": imbalance})
            cvd = f"taker_cvd_change_btc_{horizon}"
            if not close_enough(row.get(cvd), net):
                errors.append({"row": i, "field": cvd, "actual": row.get(cvd), "expected": net})
            checked["taker_windows"] += 1
        close_time = decision - pd.Timedelta(hours=4)
        if close_time in bars.index:
            expected_factors = {
                "ohlcv_vol_compression_24h_vs_30d": rv24.get(close_time) / rv30.get(close_time) if pd.notna(rv30.get(close_time)) and rv30.get(close_time) != 0 else np.nan,
                "ohlcv_efficiency_24h": eff24.get(close_time),
                "ohlcv_close_location_4h": clv.get(close_time),
            }
            for name, expected in expected_factors.items():
                actual = row.get(name)
                if not close_enough(actual, expected):
                    errors.append({"row": i, "field": name, "actual": actual, "expected": expected})
                if pd.notna(actual) and pd.notna(expected):
                    max_error = max(max_error, abs(float(actual) - float(expected)))
                checked["ohlcv_factors"] += 1
        else:
            errors.append({"row": i, "field": "decision_time", "actual": decision, "expected": "closed OHLCV 4h bar"})
    result = {
        "status": "passed" if not errors else "failed", "error_count": len(errors),
        "max_numeric_absolute_error": max_error, "checked": checked, "errors": errors[:100],
        "availability_assumption": "bar_end_utc + 1 hour; retrospective publication time is unverified",
        "independent_method": "Pandas resampling, direct as-of selection and explicit source-bucket loops; no import of derivative_features.py",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    manifest_path = args.output.parent / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("outputs", {})[args.output.name] = {
            "bytes": args.output.stat().st_size, "sha256": sha256(args.output),
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    if not errors:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(f"Audit failed with {len(errors)} mismatches")
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=Path, required=True)
    parser.add_argument("--opportunities", type=Path)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--oi-daily", type=Path, required=True)
    parser.add_argument("--oi-4h", type=Path, required=True)
    parser.add_argument("--taker-4h", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
