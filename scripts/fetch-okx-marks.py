#!/usr/bin/env python3
"""Cache completed OKX BTC-USDT-SWAP 15m mark-price candles for an offline replay."""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.okx.com/api/v5/market/history-mark-price-candles"
STEP = 900_000
PAGE = 100


def fetch(start, stop, folder, proxy):
    folder.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    last = [0.0]
    local = threading.local()

    def page(after):
        file = folder / f"{after}.json"
        if file.exists():
            return json.loads(file.read_text())
        if not hasattr(local, "client"):
            local.client = requests.Session()
            if proxy:
                local.client.proxies.update(https=proxy)
        for attempt in range(6):
            with lock:
                time.sleep(max(0, last[0] + 0.16 - time.monotonic()))
                last[0] = time.monotonic()
            try:
                r = local.client.get(
                    URL,
                    params={"instId": "BTC-USDT-SWAP", "bar": "15m", "limit": PAGE, "after": after},
                    timeout=15,
                )
                r.raise_for_status()
                body = r.json()
                if body.get("code") != "0" or not body.get("data"):
                    raise ValueError(str(body)[:100])
                rows = body["data"]
                expected = range(after - STEP, max(start - STEP, after - STEP * (PAGE + 1)), -STEP)
                if [int(row[0]) for row in rows if int(row[0]) >= start and row[5] == "1"] != list(expected):
                    raise ValueError(f"Missing or incomplete mark prices before {after}")
                file.with_suffix(".tmp").write_text(json.dumps(rows))
                file.with_suffix(".tmp").replace(file)
                return rows
            except (requests.RequestException, ValueError) as exc:
                print(f"{after} retry {attempt + 1}: {exc}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(1 + attempt)

    pages = range(stop, start, -STEP * PAGE)
    with ThreadPoolExecutor(max_workers=4) as workers:
        rows = []
        for i, batch in enumerate(workers.map(page, pages), 1):
            rows.extend(batch)
            if i % 100 == 0:
                print(f"{i}/{len(pages)} pages", flush=True)
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "confirm"])
    df["date"] = df.date.astype("int64")
    df = df[df.date >= start].sort_values("date").reset_index(drop=True)
    if df.date.tolist() != list(range(start, stop, STEP)) or not df.confirm.eq("1").all():
        raise ValueError("Mark history does not match requested interval")
    df["date"] = pd.to_datetime(df.date, unit="ms", utc=True).dt.as_unit("ns")
    return df.drop(columns="confirm").astype(dict.fromkeys(["open", "high", "low", "close"], float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="Inclusive UTC date")
    parser.add_argument("--end", required=True, help="Exclusive UTC date")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proxy")
    args = parser.parse_args()
    a, b = [pd.Timestamp(raw, tz="UTC").value // 1_000_000 for raw in (args.start, args.end)]
    if a >= b or a % STEP or b % STEP or b > time.time_ns() // 1_000_000:
        parser.error("Expected a closed 15m range")
    result = fetch(a, b, args.output.parent / "mark-pages", args.proxy)
    result.to_feather(args.output)
    print(f"{len(result)} closed mark bars saved")
