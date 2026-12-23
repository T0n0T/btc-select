"""Run the long-side optimization study for Macd4hDeepReversal on the physically isolated BTC archive.

Evaluates:
1. Block A: Calibration & training window stability (archive purged OOF vs past-only holdout vs
   strictly chronological forward-chaining purged OOF, 2y vs full expanding, 1-seed vs 5-seed bag,
   R4 XGB vs shallow small-N XGB).
2. Block B: Continuous morphology & multi-timeframe absorption features + domain-core pruning
   paired with exact equal-width controls across key protocols.
3. Extended expanding-window robustness check across folds 2..11 (10 folds).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import pandas as pd  # noqa: E402

from btc_select.ml.validation import build_rolling_folds, to_json_safe  # noqa: E402
from btc_select_studies import deep_engulf as base_study  # noqa: E402
from btc_select_studies import deep_engulf_metrics as stats  # noqa: E402
from btc_select_studies import long_optimization as opt  # noqa: E402
from btc_select_studies.trend_state import data  # noqa: E402

SYMBOL = "BTC-USDT-SWAP"
ARCHIVE_HASH = "e0d9927565697743fe6a11e945d3856895435a9b8a8ec8d3c18aac53179c2c72"
FEATURE_PROTOCOLS = (
    "A0_archive_2y_purged_oof",
    "A3_past_full_fwd_platt",
    "A5_past_full_fwd_platt_bag5",
    "A6_past_full_shallow_prior_bag5",
    "A7_past_full_shallow_platt_bag5",
)


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(to_json_safe(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def code_hashes() -> dict[str, str]:
    files = [
        Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "engine/btc_select_studies/long_optimization.py",
        "engine/btc_select_studies/deep_engulf.py",
        "engine/btc_select_studies/deep_engulf_metrics.py",
        "engine/btc_select_studies/trend_state/data.py",
        "engine/btc_select_studies/trend_state/replay.py",
        "engine/btc_select/strategies/macd_deep_reversal.py",
        "engine/btc_select/ml/signals.py",
        "engine/btc_select/ml/training_models.py",
        "engine/btc_select/ml/validation.py",
    ]
    return {name: data.sha256(ROOT / name) for name in files}


def run(args: argparse.Namespace) -> None:
    output = data.isolated(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    raw, meta = data.load_research(data.isolated(args.input))
    if meta["sha256"] != ARCHIVE_HASH:
        raise ValueError("Input archive hash does not match verified pre-sealed BTC archive")
    boundary = meta["sealed_start"]

    frame, base_cols = opt.prepare_extended(raw, boundary)
    market = base_study.label_market(raw, frame)

    all_folds = build_rolling_folds(meta["start"], boundary)
    common_7_folds = tuple(f["fold_index"] for f in all_folds if "2y" in f["eligible_windows"])
    extended_10_folds = tuple(f["fold_index"] for f in all_folds if f["fold_index"] >= 2)
    first_val = all_folds[extended_10_folds[0]]["val_start"]

    funding, funding_files = pd.Series(dtype=float), {}
    if args.funding_root:
        grid = market.index[market.index >= first_val]
        funding, funding_files = data.funding_prefix(args.funding_root, SYMBOL, grid, boundary)
    trades = stats.executions(raw, market, funding)

    cols_map = opt.feature_sets(base_cols)
    model_names = list(cols_map.keys())
    output.mkdir(parents=True)

    manifest = {
        "study": "long_macd_deep_optimization",
        "research_only": True,
        "symbol": SYMBOL,
        "input": meta,
        "git_head": git_head(),
        "parameters": base_study.PARAMS,
        "common_7_folds": list(common_7_folds),
        "extended_10_folds": list(extended_10_folds),
        "feature_sets": cols_map,
        "xgb_r4": opt.XGB_R4,
        "xgb_shallow": opt.XGB_SHALLOW,
        "seeds_bag5": list(opt.SEEDS_BAG5),
        "execution_cost_per_side": stats.COST,
        "label_spec": stats.SPEC,
        "funding_hashes": funding_files,
        "funding_end": (funding.index[-1] + data.BAR) if len(funding) else None,
        "python": platform.python_version(),
        "hashes": code_hashes(),
        "packages": {
            p: version(p)
            for p in ("numpy", "pandas", "xgboost-cpu", "TA-Lib", "scikit-learn", "scipy", "pyarrow")
        },
    }
    write_json(output / "manifest.json", manifest)

    protocol_by_name = {p.name: p for p in opt.PROTOCOLS}
    block_a_summary: dict[str, object] = {}
    block_b_summary: dict[str, object] = {}

    # Block A: all 8 protocols on common 7 folds with F0_base33 (plus F0_ctrl4_37 & F1_engulf4h_37 for fast check).
    # For FEATURE_PROTOCOLS we run all 7 feature sets once so Block A and Block B share exact predictions.
    for proto in opt.PROTOCOLS:
        run_cols = cols_map if proto.name in FEATURE_PROTOCOLS else {"F0_base33": cols_map["F0_base33"]}
        names = list(run_cols.keys())
        scored, audit = opt.walk_forward_protocol(
            market,
            trades,
            run_cols,
            proto,
            meta["start"],
            boundary,
            fold_indices=common_7_folds,
        )
        preds = opt.evaluate_predictions(scored, names)
        tiers = opt.evaluate_tiers(scored, trades, names)
        block_a_summary[proto.name] = {
            "prediction": preds["F0_base33"],
            "prior": preds["prior"],
            "B50": tiers["B50"]["F0_base33"],
            "B55": tiers["B55"]["F0_base33"],
            "B60": tiers["B60"]["F0_base33"],
            "E_net_gt_0": tiers["E_net_gt_0"]["F0_base33"],
            "zero_split_folds": sum(1 for f in audit if f["models"]["F0_base33"].get("total_splits", 0) == 0),
        }
        if proto.name in FEATURE_PROTOCOLS:
            block_b_summary[proto.name] = {
                "prediction": preds,
                "tiers": tiers,
            }
            scored.loc[scored.enter_long.eq(1)].to_csv(output / f"predictions-7fold-{proto.name}.csv")
            write_json(output / f"folds-7fold-{proto.name}.json", audit)

        p0 = preds["F0_base33"]
        b55 = tiers["B55"]["F0_base33"]
        print(
            f"[7-fold {proto.name}] Brier={p0['brier']:.5f} AUC={p0['mean_fold_auc']:.3f} "
            f"zero_spread={p0['zero_spread_folds']} | B55={b55['hits']}/{b55['n']} "
            f"exec_net={b55['execution']['total_return']}"
        )

    # Extended 10-fold robustness check (folds 2..11) for expanding full-window strictly past-only protocols.
    extended_summary: dict[str, object] = {}
    for pname in (
        "A3_past_full_fwd_platt",
        "A5_past_full_fwd_platt_bag5",
        "A6_past_full_shallow_prior_bag5",
        "A7_past_full_shallow_platt_bag5",
    ):
        proto = protocol_by_name[pname]
        scored10, audit10 = opt.walk_forward_protocol(
            market,
            trades,
            cols_map,
            proto,
            meta["start"],
            boundary,
            fold_indices=extended_10_folds,
        )
        preds10 = opt.evaluate_predictions(scored10, model_names)
        tiers10 = opt.evaluate_tiers(scored10, trades, model_names)
        extended_summary[pname] = {"prediction": preds10, "tiers": tiers10}
        scored10.loc[scored10.enter_long.eq(1)].to_csv(output / f"predictions-10fold-{pname}.csv")
        write_json(output / f"folds-10fold-{pname}.json", audit10)
        p0 = preds10["F0_base33"]
        p1 = preds10["F1_engulf4h_37"]
        print(
            f"[10-fold {pname}] F0 Brier={p0['brier']:.5f} AUC={p0['mean_fold_auc']:.3f} | "
            f"F1 Brier={p1['brier']:.5f} AUC={p1['mean_fold_auc']:.3f}"
        )

    summary = {
        "block_a_7fold": block_a_summary,
        "block_b_7fold": block_b_summary,
        "extended_10fold": extended_summary,
    }
    write_json(output / "summary.json", summary)
    write_json(
        output / "checksums.json",
        {p.name: data.sha256(p) for p in sorted(output.iterdir())},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--funding-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
