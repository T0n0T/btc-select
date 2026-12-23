"""Run Stage A short-side feature-group ablation (E0, E0b, Ctrl, E1–E6) on fixed Ma144_1h + TP2.5/SL1.5/48h.

Strictly uses the physically isolated pre-sealed BTC archive (`< 2025-12-20T16:00:00Z`).
Never touches the 365-day sealed holdout, desktop training flow, or v2 model packages.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from btc_select.ml.validation import build_rolling_folds, to_json_safe  # noqa: E402
from btc_select_studies import exit_optimization as eopt  # noqa: E402
from btc_select_studies import short_structure_ablation as ssa  # noqa: E402
from btc_select_studies.trend_state import data  # noqa: E402
from btc_select_studies.trend_state.replay import COST  # noqa: E402

SYMBOL = "BTC-USDT-SWAP"
ARCHIVE_HASH = "e0d9927565697743fe6a11e945d3856895435a9b8a8ec8d3c18aac53179c2c72"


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


def _row_from_exp(exp_res: dict, policy: str) -> dict:
    pr = exp_res["prediction"]
    pol = exp_res["replays"][policy]
    rp = pol["replay"]
    mkt = pol["market_random"]
    cp = pol["candidate_pool_random"]
    tert = pr.get("reg_tertiles" if policy == "reg_inner" else "p_tertiles", {})
    return {
        "experiment": exp_res["experiment"],
        "n_features": exp_res["n_features"],
        "policy": policy,
        "brier": pr.get("brier"),
        "brier_prior": pr.get("brier_prior"),
        "mean_fold_auc": pr.get("mean_fold_auc"),
        "reg_ic_pooled": pr.get("reg_rank_ic_pooled"),
        "reg_ic_fold_mean": pr.get("reg_rank_ic_fold_mean"),
        "reg_ic_fold_med": pr.get("reg_rank_ic_fold_median"),
        "reg_ic_pos_folds": pr.get("reg_rank_ic_pos_folds"),
        "reg_ic_fold_n": pr.get("reg_rank_ic_fold_n"),
        "p_ic_fold_mean": pr.get("p_rank_ic_fold_mean"),
        "p_ic_pos_folds": pr.get("p_rank_ic_pos_folds"),
        "tert_spread_bp": tert.get("spread_high_minus_low_bp") if tert.get("ok") else None,
        "tert_mono": tert.get("strict_monotonic") if tert.get("ok") else None,
        "event_n": pol["event_n"],
        "rp_n": rp["n"],
        "win_rate": rp["hit_rate"],
        "avg_bp": rp["net_mean_bp"],
        "wo1_bp": rp["without_best_bp"],
        "wo3_bp": rp["without_best3_bp"],
        "net_total": rp["net_total"],
        "dbl_total": rp["double_cost_total"],
        "after_funding_bp": rp["after_funding_bp"],
        "max_dd": rp["max_drawdown"],
        "pf": rp["profit_factor"],
        "zero_q": len(rp["zero_quarters"]),
        "pos_q": rp["positive_quarters"],
        "mkt_ex_bp": mkt["excess_bp"] if mkt else None,
        "mkt_ci_lo": mkt["quarter_ci95_bp"][0] if (mkt and mkt["quarter_ci95_bp"]) else None,
        "mkt_ci_hi": mkt["quarter_ci95_bp"][1] if (mkt and mkt["quarter_ci95_bp"]) else None,
        "pool_ex_bp": cp["excess_bp"] if cp else None,
        "pool_ci_lo": cp["quarter_ci95_bp"][0] if (cp and cp["quarter_ci95_bp"]) else None,
        "pool_ci_hi": cp["quarter_ci95_bp"][1] if (cp and cp["quarter_ci95_bp"]) else None,
    }


def run(args: argparse.Namespace) -> None:
    output = data.isolated(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    raw, meta = data.load_research(data.isolated(args.input))
    if meta["sha256"] != ARCHIVE_HASH:
        raise ValueError("Archive hash mismatch")
    boundary = meta["sealed_start"]
    folds = build_rolling_folds(meta["start"], boundary)
    val_start, val_end = folds[0]["val_start"], folds[-1]["val_end"]

    funding, funding_files = pd.Series(dtype=float), {}
    if args.funding_root:
        grid_4h = pd.date_range(val_start.floor("4h"), boundary, freq="4h", inclusive="left", tz="UTC")
        funding, funding_files = data.funding_prefix(args.funding_root, SYMBOL, grid_4h, boundary)

    output.mkdir(parents=True)
    spec = ssa.get_target_exit_spec()

    print("Building physically clipped per-fold 1h tables (Core12 + CZSC 4h/1d + MACD state 1h/4h/1d)...")
    fold_bundles = ssa.build_fold_tables_ma144(raw, folds, boundary=boundary)
    final_tbl = fold_bundles[-1]["table"]
    outcomes_final = eopt.simulate_exit_outcomes(
        raw, final_tbl.index, final_tbl["atr_4h"].to_numpy(dtype=np.float64), spec, funding_4h=funding
    )

    all_new_cols = list(
        dict.fromkeys(
            [
                *ssa.CTRL_6,
                *ssa.CZSC_6,
                *ssa.MACD_HIST_AXIS_6,
                *ssa.MACD_WAVE_6,
                *ssa.MACD_DIV_6,
            ]
        )
    )
    coverage = ssa.compute_feature_coverage(final_tbl, val_start, val_end, ssa.CORE12 + all_new_cols)

    print("\n=== Stage A Short Feature-Group Ablation (Ma144_1h, Fixed TP2.5/SL1.5/48h, 12 Folds) ===")
    results: dict[str, dict] = {}
    rows: list[dict] = []
    for exp_name, cols in ssa.STAGE_A_EXPERIMENTS:
        res = ssa.run_stage_a_experiment(exp_name, cols, fold_bundles, outcomes_final, spec)
        results[exp_name] = res
        for pol in ("unfiltered", "reg_inner", "p_inner"):
            rows.append(_row_from_exp(res, pol))

        pr = res["prediction"]
        reg_rp = res["replays"]["reg_inner"]["replay"]
        mkt = res["replays"]["reg_inner"]["market_random"]
        ci = f"[{mkt['quarter_ci95_bp'][0]:+.1f}, {mkt['quarter_ci95_bp'][1]:+.1f}]" if mkt else "n/a"
        added_cols = [c for c in cols if c not in ssa.CORE12]
        added_sp = sum(res["reg_splits"].get(c, 0) for c in added_cols)
        print(
            f"  {exp_name:26s} (d={len(cols):2d}) | "
            f"IC_p={pr['reg_rank_ic_pooled']:+.3f} "
            f"IC_f={pr['reg_rank_ic_fold_mean']:+.3f} ({pr['reg_rank_ic_pos_folds']}/{pr['reg_rank_ic_fold_n']}+) | "
            f"reg: n={reg_rp['n']:2d} tot={reg_rp['net_total']*100:+5.1f}% 2x={reg_rp['double_cost_total']*100:+5.1f}% "
            f"wo3={(reg_rp['without_best3_bp'] or 0):+5.1f}bp DD={reg_rp['max_drawdown']*100:+5.1f}% "
            f"PF={(reg_rp['profit_factor'] or 0):.2f} mkt={ci} | new_sp={added_sp}"
        )

    pd.DataFrame(rows).to_csv(output / "stage_a_results.csv", index=False)
    write_json(output / "stage_a_summary.json", {"experiments": results, "feature_coverage": coverage})

    manifest = {
        "schema": "short-stage-a-structure-ablation-v1",
        "research_only": True,
        "sealed_holdout_touched": False,
        "symbol": SYMBOL,
        "candidate_event": ssa.EVENT_COL,
        "target_exit": spec.name,
        "cost_per_side": COST,
        "git_head": git_head(),
        "python": platform.python_version(),
        "packages": {
            "pandas": version("pandas"),
            "numpy": version("numpy"),
            "xgboost-cpu": version("xgboost-cpu") if _has_pkg("xgboost-cpu") else version("xgboost"),
            "czsc": version("czsc"),
        },
        "pre_sealed_archive_sha256": meta["sha256"],
        "funding_files_count": len(funding_files),
        "val_window": [val_start.isoformat(), val_end.isoformat()],
        "folds": len(folds),
    }
    write_json(output / "manifest.json", manifest)

    targets = ["manifest.json", "stage_a_results.csv", "stage_a_summary.json"]
    checksums = {name: data.sha256(output / name) for name in targets}
    write_json(output / "checksums.json", checksums)
    print(f"\nStage A complete: {output} ({len(checksums)} checksums)")


def _has_pkg(name: str) -> bool:
    try:
        version(name)
        return True
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage A short structure ablation.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--funding-root", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
