#!/usr/bin/env python3
"""Replay frozen 24h alerts and regress BTC rule-exit returns (hourly by default)."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Original 15m Feather file"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New research directory"
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        action="append",
        required=True,
        help="Frozen results.json, repeatable",
    )
    parser.add_argument(
        "--exit-policy", type=Path, default=ROOT / "examples" / "rule-exit.json"
    )
    parser.add_argument(
        "--funding",
        type=Path,
        help="Optional OKX BTC-USDT-SWAP 8h funding CSV for sensitivity",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-runtime-seconds", type=int, default=2400)
    parser.add_argument("--max-disk-bytes", type=int, default=2 * 1024**3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = str(args.threads)
    if hasattr(os, "nice"):
        os.nice(10)
    from btc_select.rule_exit_research import parse_exit_policy, run
    from threadpoolctl import threadpool_limits

    policy = parse_exit_policy(json.loads(args.exit_policy.read_text(encoding="utf-8")))
    resources = {
        "threads": args.threads,
        "max_runtime_seconds": args.max_runtime_seconds,
        "max_disk_bytes": args.max_disk_bytes,
    }
    with threadpool_limits(limits=args.threads):
        run(
            args.data,
            args.output,
            args.baseline,
            policy,
            resources,
            funding_path=args.funding,
        )
    shutil.copy2(__file__, args.output / "source")
    print(args.output / "results.json")


if __name__ == "__main__":
    main()
