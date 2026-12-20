#!/usr/bin/env python3
"""Run the isolated price-action study using engine/.venv/bin/python."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new directory for retained research results")
    parser.add_argument("--config", type=Path, default=ROOT / "examples" / "price-action-research.json")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    threads = int(settings["resources"]["threads"])
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(threads)
    if hasattr(os, "nice"):
        os.nice(10)
    from btc_select.price_action_research import run
    from threadpoolctl import threadpool_limits
    existed = args.output.exists()
    try:
        with threadpool_limits(limits=threads):
            report = run(args.data, args.output, settings)
    except Exception as error:
        if not existed and args.output.is_dir():
            (args.output / "failure.json").write_text(json.dumps({"error": type(error).__name__, "message": str(error)}, indent=2) + "\n", encoding="utf-8")
        raise
    print(json.dumps({"status": report["status"], "elapsed_seconds": report["elapsed_seconds"], "results": str(args.output / "results.json")}), flush=True)


if __name__ == "__main__":
    main()
