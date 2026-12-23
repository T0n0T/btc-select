"""Run Stage B Direction B: 4h structural breakdown & bear-continuation pools + feature-group ablation.

Strictly uses the physically isolated pre-sealed BTC archive (`< 2025-12-20T16:00:00Z`).
Fixed exit & cost: `S_tp25_sl15_48h` (TP 2.5 ATR / SL 1.5 ATR / 48h, 0.07%/side cost).
Never touches the 365-day sealed holdout, desktop training flow, v2 model packages, or frozen Long bundle.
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
from btc_select_studies import short_stage_b_breakdown as ssb  # noqa: E402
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


def _has_pkg(name: str) -> bool:
    try:
        version(name)
        return True
    except Exception:
        return False


def _row_from_exp(exp_res: dict, policy: str) -> dict:
    pr = exp_res["prediction"]
    pol = exp_res["replays"][policy]
    rp = pol["replay"]
    mkt = pol["market_random"]
    cp = pol["candidate_pool_random"]
    tert = pr.get("reg_tertiles" if policy == "reg_inner" else "p_tertiles", {})
    return {
        "pool_id": exp_res["pool_id"],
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
    spec = next(s for s in eopt.SHORT_EXIT_SPECS if s.name == ssb.TARGET_EXIT_NAME)

    print("Building physically clipped per-fold 4h tables (CZSC 4h/1d + MACD state 4h/1d + breakdown factors)...")
    fold_bundles = ssb.build_fold_tables_4h(raw, folds, boundary=boundary)
    final_tbl = fold_bundles[-1]["table"]
    outcomes_final = eopt.simulate_exit_outcomes(
        raw, final_tbl.index, final_tbl["atr_4h"].to_numpy(dtype=np.float64), spec, funding_4h=funding
    )

    # Step 1: Rule-level baseline check across ALL 7 pools (no ML)
    print("\n=== STEP 1: Rule-Level 4h Breakdown Pools (Fixed TP2.5/SL1.5/48h, 12 Folds) ===")
    pool_rules: dict[str, dict] = {}
    rule_rows: list[dict] = []
    for pool_id, ev_col in ssb.POOL_CATALOG:
        res = eopt.summarize_exit_replay(
            outcomes_final,
            final_tbl[ev_col].astype(bool),
            spec=spec,
            timeframe="4h",
            val_start=val_start,
            val_end=val_end,
            compute_random=(pool_id != "B0_all_4h"),
        )
        pool_rules[pool_id] = res
        rp = res["replay"]
        mkt = res["market_random"]
        ci = f"[{mkt['quarter_ci95_bp'][0]:+.1f}, {mkt['quarter_ci95_bp'][1]:+.1f}]" if mkt else "n/a"
        print(
            f"  {pool_id:28s} | ev={res['event_n']:3d} rp={rp['n']:3d} win={rp['hit_rate']*100:4.1f}% "
            f"avg={rp['net_mean_bp']:+6.1f}bp tot={rp['net_total']*100:+6.1f}% 2x={rp['double_cost_total']*100:+6.1f}% "
            f"DD={rp['max_drawdown']*100:+5.1f}% PF={(rp['profit_factor'] or 0):.2f} mkt_ex={ci}"
        )
        rule_rows.append(
            {
                "pool_id": pool_id,
                "event_n": res["event_n"],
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
            }
        )

    # Step 2: ML Feature-Group Ablation on all 6 structural breakdown pools
    print("\n=== STEP 2: ML Feature-Group Ablation (6 Pools × 8 Groups = 48 Runs, reg_inner) ===")
    pool_map = dict(ssb.POOL_CATALOG)
    ml_results: dict[str, dict] = {}
    ml_rows: list[dict] = []
    for pool_id in ssb.ML_POOL_IDS:
        ev_col = pool_map[pool_id]
        print(f"\n--- Pool: {pool_id} ---")
        for exp_name, cols in ssb.STAGE_B_EXPERIMENTS:
            key = f"{pool_id}__{exp_name}"
            res = ssb.run_stage_b_pool_experiment(pool_id, ev_col, exp_name, cols, fold_bundles, outcomes_final, spec)
            ml_results[key] = res
            for pol in ("reg_inner", "p_inner"):
                ml_rows.append(_row_from_exp(res, pol))

            pr = res["prediction"]
            rp = res["replays"]["reg_inner"]["replay"]
            mkt = res["replays"]["reg_inner"]["market_random"]
            ic_f = pr.get("reg_rank_ic_fold_mean")
            ic_f_s = f"{ic_f:+.3f}" if ic_f is not None else "  n/a"
            ci = (
                f"[{mkt['quarter_ci95_bp'][0]:+.1f}, {mkt['quarter_ci95_bp'][1]:+.1f}]"
                if (mkt and mkt.get("quarter_ci95_bp"))
                else "n/a"
            )
            tot_s = f"{rp['net_total']*100:+5.1f}%" if rp["n"] else "   n/a"
            dbl_s = f"{rp['double_cost_total']*100:+5.1f}%" if rp["n"] else "   n/a"
            wo3_s = f"{rp['without_best3_bp']:+5.1f}" if rp["without_best3_bp"] is not None else "  n/a"
            print(
                f"  {exp_name:22s} (d={len(cols):2d}) | "
                f"IC_f={ic_f_s} ({pr.get('reg_rank_ic_pos_folds', 0)}/{pr.get('reg_rank_ic_fold_n', 0)}+) | "
                f"n={rp['n']:3d} tot={tot_s} 2x={dbl_s} wo3={wo3_s}bp "
                f"PF={(rp['profit_factor'] or 0):.2f} zq={len(rp['zero_quarters'])} mkt={ci}"
            )

    pd.DataFrame(rule_rows).to_csv(output / "stage_b_pool_rules.csv", index=False)
    pd.DataFrame(ml_rows).to_csv(output / "stage_b_ml_ablation.csv", index=False)
    write_json(output / "stage_b_summary.json", {"pool_rules": pool_rules, "ml_ablation": ml_results})

    manifest = {
        "schema": "short-stage-b-breakdown-v1",
        "research_only": True,
        "sealed_holdout_touched": False,
        "symbol": SYMBOL,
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

    targets = ["manifest.json", "stage_b_pool_rules.csv", "stage_b_ml_ablation.csv", "stage_b_summary.json"]
    checksums = {name: data.sha256(output / name) for name in targets}
    write_json(output / "checksums.json", checksums)
    print(f"\nStage B complete: {output} ({len(checksums)} checksums)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage B 4h breakdown short ablation.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--funding-root", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
