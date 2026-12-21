#!/usr/bin/env python3
"""Append prospective paper observations for the frozen hard-stop MA144 rules.

There is no exchange client, model activation or order submission in this script.
Only signals confirmed after the recorded freeze time are eligible.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.candles import STEP, aggregate
from btc_select.ma_cross_strategy import crossing_events, ma_context
from btc_select.nominal_exit import NominalCosts, NominalExitPolicy, NominalMarket
from btc_select.validation import to_json_safe

ROOT = Path(__file__).resolve().parents[1]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frame_checksum(frame):
    digest = hashlib.sha256()
    dates = pd.DatetimeIndex(frame.date).as_unit("ns").asi8.astype("<i8")
    digest.update(dates.tobytes())
    digest.update(np.asarray(frame[["open", "high", "low", "close", "volume"]], dtype="<f8").tobytes())
    return digest.hexdigest()


def utc_timestamp(value, name):
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError(f"{name} requires a timezone-aware timestamp")
    return timestamp.tz_convert("UTC")


def observe(args):
    frozen = json.loads(args.freeze.read_text())
    for relative, expected in frozen["source_sha256"].items():
        if checksum(ROOT / relative) != expected:
            raise ValueError(f"Frozen source changed, use a separate paper ledger for {relative}")
    cfg = frozen["config"]
    freeze_time = utc_timestamp(frozen["frozen_at_utc"], "Freeze time")
    now = pd.Timestamp.now(tz="UTC")
    as_of = utc_timestamp(args.as_of, "Observation time") if args.as_of else now
    if as_of > now:
        raise ValueError("Cannot observe a future time")
    if as_of < freeze_time:
        raise ValueError("Observation time precedes the freeze")
    frame = pd.read_feather(args.data)
    frame = frame.loc[frame.date.between(pd.Timestamp(cfg["start_inclusive"]), as_of.floor("15min"), inclusive="left")].reset_index(drop=True)
    if (frame.empty or frame.date.iloc[0] != pd.Timestamp(cfg["start_inclusive"])
            or not frame.date.diff().iloc[1:].eq(STEP).all()):
        raise ValueError("Continuous closed 15m data from the frozen start is required")
    primary = cfg["policies"]["hard_stop_ma48"]
    market = NominalMarket(frame, policy=NominalExitPolicy(**primary), costs=NominalCosts(**cfg["costs"]))
    prefix = frozen.get("data_prefix")
    if prefix and (len(frame) < prefix["rows"] or frame_checksum(frame.iloc[:prefix["rows"]]) != prefix["content_sha256"]):
        raise ValueError("Frozen historical data prefix changed or is incomplete")
    freeze_hash = checksum(args.freeze)
    latest = {}
    if args.ledger.exists():
        for line in args.ledger.read_text().splitlines():
            event = json.loads(line)
            if event["freeze_sha256"] != freeze_hash:
                raise ValueError("Paper ledger belongs to a different freeze")
            if utc_timestamp(event["observed_at"], "Recorded observation time") > as_of:
                raise ValueError("Observation time would move the ledger backwards")
            latest[event["observation_key"]] = event
    bars = ma_context(aggregate(frame, "4h"))
    bars["decision_time"] = bars.date + pd.Timedelta(hours=4)
    features = [column for column in bars if column.startswith("%-")]
    available = np.isfinite(bars[features].to_numpy(float)).all(axis=1)
    up, down = crossing_events(bars["%-spread_price_ma144_4h"])
    observations = []
    for side, crosses in (("B", up), ("S", down)):
        selected = bars.loc[available & crosses & bars.decision_time.gt(freeze_time)]
        if selected.empty:
            continue
        atr = selected["%-atr_pct_4h"] * selected.close
        rows = market.labels(selected.decision_time, side, atr)
        rows["side"] = side
        observations.extend(rows.to_dict("records"))
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    data_hash = checksum(args.data)
    with args.ledger.open("a") as output:
        for row in observations:
            payload = to_json_safe(row)
            key = f"{row['side']}:{pd.Timestamp(row['decision_time']).isoformat()}"
            event = {"observation_key": key, "observed_at": as_of.isoformat(), "data_end_exclusive": (frame.date.iloc[-1] + STEP).isoformat(),
                         "recorded_at_utc": now.isoformat(), "data_sha256": data_hash,
                         "freeze_sha256": freeze_hash, "observation": payload}
            if key not in latest or latest[key]["observation"] != payload:
                output.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
    summary = {"freeze_at": freeze_time.isoformat(), "as_of": as_of.isoformat(), "eligible_signals": len(observations),
               "appended_events": count, "ledger": str(args.ledger.resolve()),
               "scope": "Prospective paper rules only, no model, no funding, no trading; timestamps record observations and do not prove real-time signal delivery"}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("freeze", "data", "ledger"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--as-of", help="UTC observation limit, defaults to current time")
    observe(parser.parse_args())
