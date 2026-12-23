"""Reproduce R4 and test multi-timeframe yangEngulf on one physically isolated BTC archive."""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from btc_select.ml.validation import build_rolling_folds, to_json_safe  # noqa: E402
from btc_select_studies import deep_engulf as study  # noqa: E402
from btc_select_studies import deep_engulf_metrics as stats  # noqa: E402
from btc_select_studies.trend_state import data  # noqa: E402

SYMBOL = "BTC-USDT-SWAP"
ARCHIVE_HASH = "e0d9927565697743fe6a11e945d3856895435a9b8a8ec8d3c18aac53179c2c72"
INDICATOR = "examples/indicators/crypto-adapted-b2-signals.json"


def write(path, value):
    path.write_text(
        json.dumps(to_json_safe(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def hashes():
    files = [
        Path(__file__).resolve().relative_to(ROOT).as_posix(),
        INDICATOR,
        "engine/btc_select_studies/deep_engulf.py",
        "engine/btc_select_studies/deep_engulf_metrics.py",
        "engine/btc_select_studies/trend_state/data.py",
        "engine/btc_select_studies/trend_state/replay.py",
        "engine/btc_select_studies/trend_state/event_filters.py",
        "engine/btc_select/strategies/macd_deep_reversal.py",
        "engine/btc_select/strategies/loader.py",
        "engine/btc_select/strategies/price_action.py",
        "engine/btc_select/strategies/utils.py",
        "engine/btc_select/runtime/candles.py",
        "engine/btc_select/ml/features.py",
        "engine/btc_select/ml/signals.py",
        "engine/btc_select/ml/training.py",
        "engine/btc_select/ml/training_models.py",
        "engine/btc_select/ml/validation.py",
    ]
    return {name: data.sha256(ROOT / name) for name in files}


def screen(frame):
    base = frame.enter_long.eq(1)
    masks = {
        "base": base,
        **{tf: base & frame[col].eq(1) for tf, col in study.YANG.items()},
    }
    return {name: stats.summarize(frame, mask, base) for name, mask in masks.items()}


def evaluate(block):
    result = {}
    for tier in study.TIERS:
        masks = study.alert_masks(block, tier)
        baseline = masks["base"]
        valid = block.label_B.notna()
        summary = {}
        for name, mask in masks.items():
            pool = block.enter_long.eq(1)
            if name.startswith("gate_"):
                pool &= block.p_base.ge(tier / 100) & block.alert_eligible_B
            if name.startswith("post_"):
                pool = baseline
            item = stats.summarize(block, mask, pool, tier)
            item["retained"] = int((baseline & mask & valid).sum())
            item["new"] = int((~baseline & mask & valid).sum())
            item["lost_hits"] = int(block.loc[baseline & ~mask & valid, "label_B"].sum())
            summary[name] = item
            block[f"B{tier}_{name}"] = mask
        result[str(tier)] = summary
    return result


def run(args):
    output = data.isolated(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    raw, meta = data.load_research(data.isolated(args.input))
    if meta["sha256"] != ARCHIVE_HASH:
        raise ValueError("The study is pinned to the previously verified BTC archive")
    boundary = meta["sealed_start"]
    features, base = study.prepare(raw, boundary)
    market = study.label_market(raw, features)
    eligible = [f for f in build_rolling_folds(meta["start"], boundary) if "2y" in f["eligible_windows"]]
    first = eligible[0]["val_start"]
    funding, funding_files = pd.Series(dtype=float), {}
    if args.funding_root:
        grid = market.index[market.index >= first]
        funding, funding_files = data.funding_prefix(args.funding_root, SYMBOL, grid, boundary)
    trades = stats.executions(raw, market, funding)
    output.mkdir(parents=True)
    manifest = dict(
        continuous_columns=study.MARGINS,
        control_columns=study.CONTROLS,
        research_only=True,
        symbol=SYMBOL,
        input=meta,
        parameters=study.PARAMS,
        base_features=base,
        events=study.YANG,
        xgb=study.XGB,
        seed=study.SEED,
        reference=stats.SPEC,
        tiers=study.TIERS,
        window="2y",
        first_validation=first,
        execution_cost_per_side=stats.COST,
        draws=stats.DRAWS,
        funding_hashes=funding_files,
        funding_end=funding.index[-1] + data.BAR if len(funding) else None,
        python=platform.python_version(),
        hashes=hashes(),
        packages={
            p: version(p)
            for p in (
                "numpy",
                "pandas",
                "xgboost-cpu",
                "freqtrade",
                "TA-Lib",
                "datasieve",
                "scikit-learn",
                "scipy",
                "pyarrow",
            )
        },
    )
    write(output / "manifest.json", manifest)
    full = market.join(trades)
    full.loc[full.enter_long.eq(1)].to_csv(output / "candidates.csv")
    summary = {"full_candidates": screen(full)}
    for mode in ("archive", "past_only"):
        scored, audit = study.walk_forward(market, base, meta["start"], boundary, mode)
        # Suppress all out-of-fold outcomes, including the raw economic fields.
        block = scored.join(trades.loc[trades.index.isin(scored.index[scored.label_B.notna()])])
        if mode == "archive":
            summary["validation_candidates"] = screen(block)
        scores = study.predictions(block)
        result = evaluate(block)
        used = {tf: [f["models"][tf]["splits"].get(col, 0) for f in audit] for tf, col in study.YANG.items()}
        used["margins"] = [
            sum(f["models"]["margins"]["splits"].get(col, 0) for col in study.MARGINS) for f in audit
        ]
        summary[mode] = dict(prediction=scores, alerts=result, event_splits=used)
        block.loc[block.enter_long.eq(1)].to_csv(output / f"predictions-{mode}.csv")
        write(output / f"folds-{mode}.json", audit)
        print(
            mode,
            {tier: (x["base"]["hits"], x["base"]["n"]) for tier, x in result.items()},
        )
    # These reference figures are from the existing research-only R4 report.
    for tier, hits, n, avg in (
        ("50", 23, 45, 0.00370661925121697),
        ("55", 10, 19, 0.0049887430825200155),
    ):
        baseline = summary["archive"]["alerts"][tier]["base"]
        if (baseline["hits"], baseline["n"]) != (hits, n) or not np.isclose(
            baseline["label_mean"], avg, rtol=0, atol=1e-12
        ):
            raise RuntimeError(f"R4 B{tier} failed to reproduce")
    write(output / "summary.json", summary)
    write(
        output / "checksums.json",
        {p.name: data.sha256(p) for p in sorted(output.iterdir())},
    )


if __name__ == "__main__":
    logging.getLogger("datasieve.pipeline").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--funding-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
