#!/usr/bin/env python3
"""Copy historical research inputs and append confirmed public OKX candles.

Only the new output directory is written. The application history stays untouched.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

STEP = pd.Timedelta(minutes=15)
BASE_URL = "https://www.okx.com"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def funding_coverage(rates, start, end):
    selected = rates.loc[rates.instrument_name.eq("BTC-USDT-SWAP")]
    dates = pd.DatetimeIndex(pd.to_datetime(selected.funding_time, unit="ms", utc=True)).as_unit("ns")
    dates = dates[(dates > start) & (dates < end)].sort_values()
    expected = pd.date_range((start + STEP).ceil("8h"), end, freq="8h", inclusive="left").as_unit("ns")
    missing, irregular = expected.difference(dates), dates.difference(expected)
    warnings = []
    if len(missing):
        warnings.append("Missing standard funding times remain unknown for all spanning positions")
    if len(irregular):
        warnings.append("Irregular timestamps require historical settlement-schedule verification")
    return {"instrument": "BTC-USDT-SWAP", "expected_interior_8h_times": len(expected),
            "missing_count": len(missing), "missing_standard_8h_utc": [value.isoformat() for value in missing],
            "irregular_count": len(irregular), "irregular_utc": [value.isoformat() for value in irregular],
            "duplicate_count": int(dates.duplicated().sum()), "warnings": warnings,
            "assumption": "Standard 00/08/16 UTC schedule, boundary settlements excluded, historical schedule changes unverified"}


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    client = requests.Session()
    if args.proxy:
        client.proxies.update(https=args.proxy)
    evidence = []

    def request(path, params):
        for attempt in range(3):
            try:
                response = client.get(BASE_URL + path, params=params, timeout=15)
                response.raise_for_status()
                body = response.json()
                if body.get("code") != "0" or not body.get("data"):
                    raise ValueError(f"Invalid public response for {path}")
                name = f"response-{len(evidence):03}.json"
                (args.output / name).write_text(json.dumps(body, indent=2) + "\n")
                evidence.append({"path": path, "params": params, "file": name, "received_utc": pd.Timestamp.now(tz="UTC").isoformat()})
                return body["data"]
            except (ValueError, requests.RequestException):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    server = pd.to_datetime(int(request("/api/v5/public/time", {})[0]["ts"]), unit="ms", utc=True)
    end = pd.Timestamp(args.end).tz_convert("UTC") if args.end else server.floor("4h")
    start = pd.Timestamp("2022-01-01", tz="UTC")
    if end > server.floor("4h") or end != end.floor("4h") or end <= start:
        raise ValueError("Expected a completed UTC 4h end boundary")
    expected = pd.date_range(start, end, freq=STEP, inclusive="left").as_unit("ns")
    files = {}
    for name, source, endpoint in (
        ("trades", args.data, "/api/v5/market/history-candles"),
        ("marks", args.marks, "/api/v5/market/history-mark-price-candles"),
    ):
        original = pd.read_feather(source)
        original = original.loc[original.date.between(start, end, inclusive="left")].copy()
        resume = original.date.max() + STEP
        rows, cursor = [], end.value // 1_000_000
        while cursor > resume.value // 1_000_000:
            params = {"instId": "BTC-USDT-SWAP", "bar": "15m", "limit": "100", "after": cursor}
            batch = request(endpoint, params)
            before = min(int(row[0]) for row in batch)
            if before >= cursor:
                raise ValueError("History pagination did not advance")
            for row in batch:
                when = pd.to_datetime(int(row[0]), unit="ms", utc=True)
                if resume <= when < end:
                    if row[-1] != "1":
                        raise ValueError("Requested a candle without exchange confirmation")
                    rows.append(dict(date=when, **dict(zip(("open", "high", "low", "close"), map(float, row[1:5]), strict=True)), volume=float(row[6]) if name == "trades" else 0.0))
            cursor = before
            time.sleep(0.16)
        fresh = pd.DataFrame(rows)
        combined = pd.concat([original, fresh], ignore_index=True).sort_values("date").reset_index(drop=True)
        combined["date"] = pd.to_datetime(combined.date, utc=True).dt.as_unit("ns")
        if not pd.DatetimeIndex(combined.date).equals(expected):
            raise ValueError(f"{name} has gaps or duplicates")
        values = combined[["open", "high", "low", "close"]].to_numpy(float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{name} contains invalid prices")
        target = args.output / f"{name}.feather"
        combined.to_feather(target)
        files[name] = {"file": target.name, "rows": len(combined), "sha256": checksum(target), "source": str(source.resolve()), "source_sha256": checksum(source), "appended": len(fresh)}
    rates = pd.read_csv(args.funding)
    recent = request("/api/v5/public/funding-rate-history", {"instId": "BTC-USDT-SWAP", "limit": "100"})
    extra = pd.DataFrame([{"instrument_name": row["instId"], "funding_time": int(row["fundingTime"]), "funding_rate": float(row["realizedRate"])} for row in recent])
    refresh_overlap = bool(rates.loc[rates.instrument_name.eq("BTC-USDT-SWAP"), "funding_time"].isin(extra.funding_time).any())
    rates = pd.concat([rates, extra], ignore_index=True).drop_duplicates(["instrument_name", "funding_time"], keep="last").sort_values("funding_time")
    rates = rates.loc[rates.funding_time.lt(end.value // 1_000_000)]
    coverage = funding_coverage(rates, start, end)
    coverage["public_refresh_overlaps_archive"] = refresh_overlap
    if not refresh_overlap:
        coverage["warnings"].append("Latest 100 funding records do not overlap the archive, inspect the reported gap before using funding labels")
    rates.to_csv(args.output / "funding.csv", index=False)
    files["funding"] = {"file": "funding.csv", "rows": len(rates), "sha256": checksum(args.output / "funding.csv"), "source": str(args.funding.resolve()), "source_sha256": checksum(args.funding)}
    # Exact cross-check of the first and last used trade candles against public history.
    for instant in (start, end - STEP):
        result = request("/api/v5/market/history-candles", {"instId": "BTC-USDT-SWAP", "bar": "15m", "limit": "1", "after": instant.value // 1_000_000 + 1})[0]
        observed = pd.read_feather(args.output / "trades.feather").set_index("date").loc[instant]
        assert int(result[0]) == instant.value // 1_000_000 and result[-1] == "1"
        np.testing.assert_allclose(observed[["open", "high", "low", "close"]].to_numpy(float), list(map(float, result[1:5])), rtol=0, atol=1e-8)
    summary = {"server_time": server.isoformat(), "decision_time": pd.Timestamp.now(tz="UTC").isoformat(), "start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(), "files": files, "public_responses": evidence, "funding_coverage": coverage, "historical_confirmation": "Historical archive plus current first/last public spot checks, not every historical candle individually queried"}
    (args.output / "data-manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("data", "marks", "funding", "output"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--end", help="Frozen exclusive UTC 4h boundary, latest completed if omitted")
    parser.add_argument("--proxy")
    prepare(parser.parse_args())
