"""Run the offline TrendState study. No desktop endpoints, model files or full-history inputs."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
from importlib.metadata import version
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "engine"
sys.path.insert(0, str(ENGINE))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import pandas as pd  # noqa: E402

from btc_select.ml.validation import to_json_safe  # noqa: E402
from btc_select_studies.trend_state import data, features, metrics, replay, training, validation  # noqa: E402
from btc_select_studies.trend_state.policy import QUANTILES  # noqa: E402
from btc_select_studies.trend_state.prediction_metrics import prediction_summary  # noqa: E402


def sources():
    files = list(Path(data.__file__).parent.glob("*.py"))
    files.extend(
        ENGINE / "btc_select" / file
        for file in (
            "ml/features.py",
            "ml/validation.py",
            "runtime/candles.py",
            "strategies/ma_cross.py",
            "strategies/utils.py",
        )
    )
    files.append(Path(__file__).resolve())
    return {p.relative_to(ENGINE.parent).as_posix(): data.sha256(p) for p in sorted(files)}


def write_json(path, value):
    path.write_text(
        json.dumps(to_json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def summary_row(name, result, side):
    row = {key: value for key, value in result.items() if not isinstance(value, (dict, list))}
    match = result["matched"]
    row.update(
        {
            "policy": name,
            "side": side,
            "silent_quarters": " ".join(result["silent_quarters"]),
            "random_net": match["mean_net"],
            "random_excess": match["excess"],
            "mean_excess_bp": match["mean_excess_bp"],
            "lower_bp": match["paired_ci95_bp"][0],
            "upper_bp": match["paired_ci95_bp"][1],
            "funding_prefix_before": (result["funding"] or {}).get("before"),
            "funding_prefix_after": (result["funding"] or {}).get("after"),
        }
    )
    return row


def run(args):
    out = data.isolated(args.output)
    if not re.fullmatch(r"[A-Z0-9]+-USDT-SWAP", args.symbol):
        raise ValueError("Expected a single OKX USDT swap symbol")
    if out.exists():
        raise FileExistsError(f"Refusing to replace a previous study: {out}")
    raw, manifest = data.load_research(args.input)
    boundary = manifest["sealed_start"]
    x = features.features(raw, boundary)
    index = validation.outer_index(x, boundary)
    market = replay.open_returns(raw, index)
    rates, archives = pd.Series(dtype=float), {}
    if args.funding_root:
        rates, archives = data.funding_prefix(args.funding_root, args.symbol, index, boundary)

    config = {
        "symbol": args.symbol,
        "scope": "research_only",
        "input": manifest,
        "feature_columns": x.filter(regex="^%-").columns.tolist(),
        "feature_rows": len(x),
        "first": index[0],
        "end_exclusive": index[-1] + data.BAR,
        "steps": len(index),
        "funding_end": rates.index[-1] + data.BAR if len(rates) else None,
        "archives": archives,
        "horizons": features.HORIZONS,
        "atr_band": features.ATR_BAND,
        "params": training.PARAMS,
        "rounds": training.ROUNDS,
        "temperatures": training.TEMPERATURES,
        "quantiles": QUANTILES,
        "fee": replay.FEE,
        "slippage": replay.SLIPPAGE,
        "sources": sources(),
        "python": platform.python_version(),
        "packages": {
            p: version(p) for p in ("numpy", "pandas", "pyarrow", "ta-lib", "xgboost-cpu", "freqtrade")
        },
    }
    print(f"{args.symbol}: {len(index)} decisions, {len(rates)} with verified funding coverage", flush=True)
    states, forecasts, folds = validation.walk_forward(raw, x, boundary)
    if not states.index.equals(index) or states.isna().any().any():
        raise ValueError("Incomplete outer decision path")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "manifest.json", config)
    write_json(out / "folds.json", folds)
    states.to_csv(out / "states.csv")
    tape = pd.DataFrame(
        {
            "execution_open": raw.set_index("date").open.reindex(index),
            "market": market,
            "settlement_open": raw.set_index("date").open.reindex(index + data.BAR).to_numpy(),
            "funding_at_end": rates.reindex(index),
            "ma_score": x.loc[index, "%-ma24_96_atr"],
            "atr_pct": x.loc[index, "%-atr_pct_4h"],
        }
    )
    tape.to_csv(out / "market.csv")
    forecast_stats = {}
    for h, prediction in forecasts.items():
        forecast_stats[h] = prediction_summary(prediction, market, h)
        prediction.to_csv(out / f"forecast-{h}h.csv")
    write_json(out / "prediction.json", forecast_stats)
    paths, stats, legs = {}, {}, []
    summary, transitions = [], []
    for name, state in states.items():
        path = replay.replay(market, state)
        paths[name] = path
        stats[name], trades = metrics.decision_summary(path, tape.atr_pct, rates)
        if len(trades):
            legs.append(trades.assign(policy=name))
            transitions.append(replay.alerts(path).assign(policy=name))
        summary.append(summary_row(name, stats[name], "both"))
        for side, result in stats[name]["sides"].items():
            summary.append(summary_row(name, result, side))
        print(f"{name:16s}  {stats[name]['net']:+8.2%}  {stats[name]['alerts']:5d} alerts", flush=True)
    write_json(out / "decisions.json", stats)
    write_json(out / "comparisons.json", metrics.compare(paths))
    pd.DataFrame({name: path.net for name, path in paths.items()}).to_csv(out / "net.csv")
    pd.DataFrame(summary).set_index(["policy", "side"]).to_csv(out / "summary.csv")
    pd.concat(transitions).to_csv(out / "alerts.csv")
    pd.concat(legs, ignore_index=True).to_csv(out / "episodes.csv", index=False)
    write_json(out / "checksums.json", {p.name: data.sha256(p) for p in sorted(out.iterdir())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Stage-1 research export directory")
    parser.add_argument("--symbol", required=True, help="Contract of this single-symbol research export")
    parser.add_argument("--funding-root", type=Path, help="Parent of monthly OKX funding archive directories")
    parser.add_argument("--output", required=True, type=Path, help="New research directory")
    run(parser.parse_args())
