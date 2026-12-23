"""Run Stage 1 (Rule Sell Events + Stop Loss) and Stage 2 (Independent Past-Only S Models + TrendState Artifact).

Strictly research-only on the physically separated pre-sealed BTC-USDT-SWAP 15m archive.
Never touches the 365-day sealed holdout, desktop data directories, or v2 model packages.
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
import xgboost as xgb  # noqa: E402

from btc_select.ml.training_models import _MonotonicPlattCalibrator  # noqa: E402
from btc_select.ml.validation import build_rolling_folds, to_json_safe  # noqa: E402
from btc_select_studies import short_sell_metrics as smet  # noqa: E402
from btc_select_studies import short_sell_study as sstudy  # noqa: E402
from btc_select_studies.trend_state import data  # noqa: E402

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


def code_hashes() -> dict[str, str]:
    files = [
        Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "examples/indicators/crypto-adapted-b2-signals.json",
        "engine/btc_select_studies/short_sell_study.py",
        "engine/btc_select_studies/short_sell_metrics.py",
        "engine/btc_select_studies/long_optimization.py",
        "engine/btc_select_studies/trend_state/data.py",
        "engine/btc_select_studies/trend_state/replay.py",
        "engine/btc_select_studies/trend_state/event_filters.py",
        "engine/btc_select/strategies/loader.py",
        "engine/btc_select/strategies/ma144.py",
        "engine/btc_select/strategies/ma_cross.py",
        "engine/btc_select/strategies/price_action.py",
        "engine/btc_select/strategies/macd_deep_reversal.py",
    ]
    return {name: data.sha256(ROOT / name) for name in files}


def export_trendstate_s_component_artifact(
    out_dir: Path,
    raw_15m: pd.DataFrame,
    spec: sstudy.SModelSpec,
    boundary: pd.Timestamp,
    meta: dict,
    *,
    funding_4h: pd.Series,
    repro_command: str,
    chosen_p_threshold: float,
    chosen_reg_threshold: float,
) -> dict:
    """Export a self-contained research-only TrendState S-component artifact (NOT a desktop v2 bundle)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    max_h = pd.Timedelta(hours=spec.horizon_hours)
    needed_repo = ("Ma144MacdReversal",) if spec.event_col == "ev_repo_Ma144_S" else ()
    tbl = sstudy.build_timeframe_tables(
        raw_15m, boundary, symbol="BTC", timeframes=(spec.timeframe,), repo_strategies=needed_repo
    )[spec.timeframe]
    oc = smet.simulate_short_outcomes(
        raw_15m,
        tbl.index,
        tbl["atr_4h"].to_numpy(dtype=np.float64),
        sl_atr=spec.sl_atr,
        horizon_hours=spec.horizon_hours,
        funding_4h=funding_4h,
    )
    cols = sstudy.s_feature_columns(tbl)
    mask = (
        tbl[spec.event_col].astype(bool)
        & np.isfinite(tbl[cols].to_numpy(dtype=np.float64)).all(axis=1)
        & ((tbl.index + max_h) < boundary)
        & oc["label_S"].notna()
    )
    train_df = tbl.loc[mask, cols].join(oc.loc[mask, ["label_S", "net", "end"]])
    xgb_params = dict(sstudy.S_DENSE_XGB_PARAMS if spec.mode == "dense_continuous" else sstudy.S_XGB_PARAMS)

    oof_df, oof_blocks = sstudy._forward_oof_short(
        train_df, cols, xgb_params, purge_td=max_h, seeds=sstudy.S_MODEL_SEEDS
    )
    X_raw = train_df[cols].to_numpy(dtype=np.float64)
    X_tr = np.where(np.isfinite(X_raw), X_raw, 0.0)
    y_bin = (train_df["label_S"].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
    y_net = train_df["net"].to_numpy(dtype=np.float64)

    lo, hi = X_tr.min(axis=0), X_tr.max(axis=0)
    span = hi - lo
    keep = span > 0.0
    kept_cols = [c for c, k in zip(cols, keep, strict=True) if k]
    X_s = 2.0 * (X_tr[:, keep] - lo[keep]) / span[keep] - 1.0

    clf_files = []
    reg_files = []
    for seed in sstudy.S_MODEL_SEEDS:
        clf = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            n_jobs=1,
            random_state=int(seed),
            **xgb_params,
        )
        clf.fit(X_s, y_bin)
        cf = f"classifier_seed{seed}.json"
        clf.get_booster().save_model(str(out_dir / cf))
        clf_files.append(cf)

        reg = xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            device="cpu",
            n_jobs=1,
            random_state=int(seed),
            **xgb_params,
        )
        reg.fit(X_s, y_net)
        rf = f"regressor_seed{seed}.json"
        reg.get_booster().save_model(str(out_dir / rf))
        reg_files.append(rf)

    cal = _MonotonicPlattCalibrator().fit_from_probs(
        oof_df["raw_p"].to_numpy(float), oof_df["y_bin"].to_numpy(int)
    )
    mean_win = float(y_net[y_bin == 1].mean())
    mean_loss = float(y_net[y_bin == 0].mean())

    artifact_spec = {
        "schema_version": "trendstate-s-component-research-v1",
        "research_only": True,
        "desktop_v2_compatible": False,
        "role_in_trendstate": (
            "Independent directional short (S) predictor component; cannot represent full UP/FLAT/DOWN "
            "state alone and must be combined with B predictor + unified hysteresis/utility decision layer."
        ),
        "symbol": SYMBOL,
        "side": "S",
        "spec": {
            "name": spec.name,
            "timeframe": spec.timeframe,
            "event_col": spec.event_col,
            "mode": spec.mode,
            "decision_clock": f"UTC {spec.timeframe} close",
            "execution_clock": "Next executable 15m bar open",
            "trendstate_4h_clock_note": (
                "Direct 4h clock match"
                if spec.timeframe == "4h"
                else f"Sub-4h ({spec.timeframe}) event trigger; TrendState integration requires 15m/1h event bus or explicit aggregation contract."
            ),
        },
        "label_and_stop_rule": {
            "direction": "short (-1)",
            "atr_reference": "completed 4h ATR14 available at decision_ts",
            "stop_loss_atr": spec.sl_atr,
            "take_profit_atr": None,
            "horizon_hours": spec.horizon_hours,
            "gap_through_rule": "If 15m open >= stop_price, fill at worse open (stop_gap)",
            "intrabar_stop_rule": "If 15m high >= stop_price, fill at stop_price (stop)",
            "timeout_rule": "Close of last 15m bar in holding horizon",
            "binary_target": "1 if net_short > 0 else 0",
            "regression_target": "net_short = (entry - exit)/entry - 2 * cost_per_side",
        },
        "cost_assumptions": {
            "fee_per_side": 0.0005,
            "slippage_per_side": 0.0002,
            "total_per_side": smet.COST,
            "open_close_round_trip": 2.0 * smet.COST,
            "direct_reversal_cost": 2.0 * smet.COST,
            "funding_included_in_label": False,
            "double_cost_unit_note": "If TrendState utility deducts switch cost separately, pass gross expected return instead of net to avoid double-counting.",
        },
        "feature_order": cols,
        "scaler": {
            "kind": "minmax_minus1_plus1_train_only",
            "kept_features": kept_cols,
            "min": lo[keep].tolist(),
            "max": hi[keep].tolist(),
        },
        "models": {
            "seeds": list(sstudy.S_MODEL_SEEDS),
            "xgb_params": xgb_params,
            "classifier_files": clf_files,
            "regressor_files": reg_files,
        },
        "calibrator": {
            "kind": "monotonic_platt_forward_purged_oof",
            "slope": float(cal.slope),
            "intercept": float(cal.intercept),
            "oof_samples": int(len(oof_df)),
            "oof_blocks": oof_blocks,
            "mean_win_net_hist": mean_win,
            "mean_loss_net_hist": mean_loss,
        },
        "thresholds": {
            "p_short_threshold_median_inner": float(chosen_p_threshold),
            "reg_net_threshold_median_inner": float(chosen_reg_threshold),
        },
        "training_data_range": {
            "research_start": meta["start"],
            "research_end_exclusive": boundary,
            "sealed_holdout_touched": False,
            "train_samples_settled": int(len(train_df)),
            "train_positives": int(y_bin.sum()),
            "latest_settled_train_ts": train_df.index.max() + max_h,
            "input_archive_sha256": meta["sha256"],
        },
        "code_version": {
            "git_head": git_head(),
            "file_hashes": code_hashes(),
            "python": platform.python_version(),
        },
        "repro_command": repro_command,
    }
    write_json(out_dir / "component_manifest.json", artifact_spec)
    return artifact_spec


def run(args: argparse.Namespace) -> None:
    output = data.isolated(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    raw, meta = data.load_research(data.isolated(args.input))
    if meta["sha256"] != ARCHIVE_HASH:
        raise ValueError("Input archive hash does not match verified pre-sealed BTC archive")
    boundary = meta["sealed_start"]

    all_folds = build_rolling_folds(meta["start"], boundary)
    folds_12 = all_folds  # 2023-01-05 .. 2025-12-20
    folds_7 = [f for f in all_folds if "2y" in f["eligible_windows"]]  # 2024-03-30 .. 2025-12-20
    first_val = folds_12[0]["val_start"]

    funding, funding_files = pd.Series(dtype=float), {}
    if args.funding_root:
        grid_4h = pd.date_range(first_val.floor("4h"), boundary, freq="4h", inclusive="left", tz="UTC")
        funding, funding_files = data.funding_prefix(args.funding_root, SYMBOL, grid_4h, boundary)

    # Build full pre-sealed tables for Stage 1 rule inventory + outcome simulation
    # (Point-in-time causality verified in test_short_sell_study.py; Stage 2 also physically crops per fold!)
    tables = sstudy.build_timeframe_tables(raw, boundary, symbol="BTC")

    output.mkdir(parents=True)
    repro_cmd = (
        f"engine/.venv/bin/python scripts/research-short-sell-study.py "
        f"--input {args.input} "
        + (f"--funding-root {args.funding_root} " if args.funding_root else "")
        + f"--output {args.output}"
    )
    manifest = {
        "study": "short_sell_event_and_stop_loss",
        "research_only": True,
        "symbol": SYMBOL,
        "input": meta,
        "git_head": git_head(),
        "sl_grid_atr4h": list(smet.SL_GRID),
        "horizon_grid_hours": list(smet.HORIZON_GRID),
        "cost_per_side": smet.COST,
        "folds_12": [{"fold": f["fold_index"], "start": f["val_start"], "end": f["val_end"]} for f in folds_12],
        "folds_7_common": [f["fold_index"] for f in folds_7],
        "funding_hashes": funding_files,
        "funding_end": (funding.index[-1] + data.BAR) if len(funding) else None,
        "python": platform.python_version(),
        "hashes": code_hashes(),
        "packages": {
            p: version(p)
            for p in ("numpy", "pandas", "xgboost-cpu", "TA-Lib", "scikit-learn", "scipy", "pyarrow")
        },
        "repro_command": repro_cmd,
    }
    write_json(output / "manifest.json", manifest)

    # Precompute outcomes per (timeframe, horizon, sl) once for Stage 1 fast exact evaluation
    outcomes_cache: dict[tuple[str, int, float | None], pd.DataFrame] = {}
    for tf in ("15m", "1h", "4h"):
        tbl = tables[tf]
        atr = tbl["atr_4h"].to_numpy(dtype=np.float64)
        for h_hrs in smet.HORIZON_GRID:
            for sl in smet.SL_GRID:
                outcomes_cache[(tf, h_hrs, sl)] = smet.simulate_short_outcomes(
                    raw, tbl.index, atr, sl_atr=sl, horizon_hours=h_hrs, funding_4h=funding
                )

    # --- STAGE 1: Rule Events + Stop-Loss Grid across 12 folds (and 7 common folds) ---
    catalog = sstudy.candidate_catalog()
    val12_start, val12_end = folds_12[0]["val_start"], folds_12[-1]["val_end"]
    bounds_12 = [(f["fold_index"], f["val_start"], f["val_end"]) for f in folds_12]
    val7_start, val7_end = folds_7[0]["val_start"], folds_7[-1]["val_end"]
    bounds_7 = [(f["fold_index"], f["val_start"], f["val_end"]) for f in folds_7]

    stage1_grid: dict[str, dict[str, object]] = {}
    stage1_infold_sl: dict[str, dict[str, object]] = {}
    stage1_rows: list[dict[str, object]] = []

    print("=== STAGE 1: Short Sell Event + Stop Loss Rule Evaluation (12 Folds: 2023-01..2025-12) ===")
    for cid, tf, ev_col in catalog:
        tbl = tables[tf]
        sig_mask = tbl[ev_col].astype(bool)
        stage1_grid[cid] = {}
        stage1_infold_sl[cid] = {}

        for h_hrs in smet.HORIZON_GRID:
            h_key = f"{h_hrs}h"
            stage1_grid[cid][h_key] = {}
            by_sl = {sl: outcomes_cache[(tf, h_hrs, sl)] for sl in smet.SL_GRID}

            for sl in smet.SL_GRID:
                sl_key = "no_sl" if sl is None else f"sl_{sl:g}atr"
                # Compute full matched random baselines for fixed SL=1.5, SL=2.0, and no_sl on non-B0 candidates
                do_rand = (not cid.startswith("B0_")) and (sl in (None, 1.5, 2.0))
                res12 = smet.summarize_short_candidate(
                    by_sl[sl],
                    sig_mask,
                    raw,
                    timeframe=tf,
                    horizon_hours=h_hrs,
                    val_start=val12_start,
                    val_end=val12_end,
                    fold_bounds=bounds_12,
                    compute_random=do_rand,
                )
                res7 = smet.summarize_short_candidate(
                    by_sl[sl],
                    sig_mask,
                    raw,
                    timeframe=tf,
                    horizon_hours=h_hrs,
                    val_start=val7_start,
                    val_end=val7_end,
                    fold_bounds=bounds_7,
                    compute_random=False,
                )
                stage1_grid[cid][h_key][sl_key] = {"folds_12": res12, "folds_7": res7}
                rp = res12["replay"]
                ev = res12["event_level"]
                r1 = rp["matched_random"]["r1_same_sl_random"] if rp["matched_random"] else None
                r2 = rp["matched_random"]["r2_e6_shuffled_15m"] if rp["matched_random"] else None
                stage1_rows.append(
                    {
                        "candidate": cid,
                        "tf": tf,
                        "horizon_h": h_hrs,
                        "sl": sl_key,
                        "ev_n": ev["n"],
                        "ev_hit_rate": ev["hit_rate"],
                        "ev_net_mean_bp": ev["net_mean"] * 1e4 if ev["net_mean"] is not None else None,
                        "rp_n": rp["n"],
                        "rp_skipped_ovlp": res12["counts"]["skipped_overlap"],
                        "rp_hit_rate": rp["hit_rate"],
                        "rp_stop_rate": rp["stop_rate"],
                        "rp_med_hold_h": rp["median_hold_hours"],
                        "rp_exposure": rp["exposure_fraction"],
                        "rp_gross_tot": rp["gross_total"],
                        "rp_net_tot": rp["net_total"],
                        "rp_net_mean_bp": rp["net_mean"] * 1e4 if rp["net_mean"] is not None else None,
                        "rp_pf": rp["profit_factor"],
                        "rp_dd": rp["max_drawdown"],
                        "rp_worst": rp["worst_trade"],
                        "rp_dbl_tot": rp["double_cost_total"],
                        "rp_af_fund_bp": rp["after_funding_mean"] * 1e4 if rp["after_funding_mean"] is not None else None,
                        "rp_zero_q": len(rp["zero_alert_quarters"]),
                        "rp_pos_q": rp["positive_quarters"],
                        "r1_excess_bp": r1["excess_trade_mean_bp"] if r1 else None,
                        "r1_ci_lo": r1["quarter_ci95_bp"][0] if (r1 and r1["quarter_ci95_bp"]) else None,
                        "r1_ci_hi": r1["quarter_ci95_bp"][1] if (r1 and r1["quarter_ci95_bp"]) else None,
                        "r2_excess_tot": r2["excess_total"] if r2 else None,
                        "f7_rp_n": res7["replay"]["n"],
                        "f7_rp_net_tot": res7["replay"]["net_total"],
                    }
                )

            # Strictly in-fold SL selection on past settled training window
            if not cid.startswith("B0_"):
                infold_res = sstudy.walk_forward_infold_sl_selection(
                    tbl, by_sl, ev_col, raw, timeframe=tf, horizon_hours=h_hrs, folds=folds_12
                )
                stage1_infold_sl[cid][h_key] = infold_res

        # Print compact summary for SL=1.5 ATR and SL=2.0 ATR at 24h & 72h
        for h_hrs, sl in ((24, 1.5), (72, 2.0)):
            rp = stage1_grid[cid][f"{h_hrs}h"][f"sl_{sl:g}atr"]["folds_12"]["replay"]
            tot_s = f"{rp['net_total']*100:+6.1f}%" if rp["net_total"] is not None else "   n/a"
            hr_s = f"{rp['hit_rate']*100:4.1f}%" if rp["hit_rate"] is not None else " n/a"
            sr_s = f"{rp['stop_rate']*100:4.1f}%" if rp["stop_rate"] is not None else " n/a"
            print(f"  {cid:32s} {h_hrs:2d}h SL={sl:.1f} | n={rp['n']:4d} hit={hr_s} stop={sr_s} net={tot_s}")

    pd.DataFrame(stage1_rows).to_csv(output / "stage1_rule_grid.csv", index=False)
    write_json(output / "stage1_rules.json", {"grid": stage1_grid, "infold_sl_selection": stage1_infold_sl})

    # --- STAGE 2: Independent Past-Only S Models (Hard Event Gating vs Dense Continuous Input) ---
    # Pre-registered matrix covering 15m/1h/4h hard-gated sell events AND dense continuous 4h/1h baselines.
    s_specs = (
        sstudy.SModelSpec("S_hard_json_sell_4h_24h_sl15", "4h", "ev_json_sell", "hard_gated", 1.5, 24),
        sstudy.SModelSpec("S_hard_json_sell_4h_72h_sl20", "4h", "ev_json_sell", "hard_gated", 2.0, 72),
        sstudy.SModelSpec("S_hard_json_sell_1h_24h_sl15", "1h", "ev_json_sell", "hard_gated", 1.5, 24),
        sstudy.SModelSpec("S_hard_json_sell_1h_72h_sl20", "1h", "ev_json_sell", "hard_gated", 2.0, 72),
        sstudy.SModelSpec("S_hard_json_sell_15m_24h_sl15", "15m", "ev_json_sell", "hard_gated", 1.5, 24),
        sstudy.SModelSpec("S_hard_macd_high_4h_24h_sl15", "4h", "ev_macd_high_rev", "hard_gated", 1.5, 24),
        sstudy.SModelSpec("S_hard_macd_high_4h_72h_sl20", "4h", "ev_macd_high_rev", "hard_gated", 2.0, 72),
        sstudy.SModelSpec("S_hard_ma144_1h_72h_sl20", "1h", "ev_repo_Ma144_S", "hard_gated", 2.0, 72),
        sstudy.SModelSpec("S_dense_4h_cont_24h_sl15", "4h", "ev_all_bars", "dense_continuous", 1.5, 24),
        sstudy.SModelSpec("S_dense_4h_cont_72h_sl20", "4h", "ev_all_bars", "dense_continuous", 2.0, 72),
        sstudy.SModelSpec("S_dense_1h_cont_24h_sl15", "1h", "ev_all_bars", "dense_continuous", 1.5, 24),
    )

    stage2_summary: dict[str, object] = {}
    stage2_rows: list[dict[str, object]] = []
    print("\n=== STAGE 2: Independent Strictly Past-Only S Models (12 Folds, Physically Cropped Per Fold) ===")
    for spec in s_specs:
        res = sstudy.run_s_model_walk_forward(raw, spec, folds_12, funding, symbol="BTC")
        scored = res.pop("scored")
        scored.to_csv(output / f"s_model_preds-{spec.name}.csv")
        stage2_summary[spec.name] = res

        pr = res["prediction"]
        rp_u = res["replays"]["unfiltered_event"]["replay"]
        rp_pi = res["replays"]["p_inner_selected"]["replay"]
        rp_p50 = res["replays"]["p_ge_050"]["replay"]
        rp_ri = res["replays"]["reg_inner_selected"]["replay"]

        def fmt_rp(rp: dict) -> str:
            if not rp["n"]:
                return "n=0"
            t = rp["net_total"]
            return f"n={rp['n']:3d} hit={rp['hit_rate']*100:4.1f}% net={t*100:+6.1f}%"

        brier_s = f"{pr.get('brier'):.5f}" if pr.get("brier") is not None else "n/a"
        prior_s = f"{pr.get('brier_prior'):.5f}" if pr.get("brier_prior") is not None else "n/a"
        auc_s = f"{pr.get('mean_fold_auc'):.3f}" if pr.get("mean_fold_auc") is not None else "n/a"
        print(
            f"  {spec.name:32s} | Br={brier_s}(pr={prior_s}) AUC={auc_s} | "
            f"unfilt:{fmt_rp(rp_u):22s} | P_in:{fmt_rp(rp_pi):22s} | R_in:{fmt_rp(rp_ri)}"
        )

        for variant_key, rp_obj in (
            ("unfiltered_event", rp_u),
            ("p_inner_selected", rp_pi),
            ("p_ge_050", rp_p50),
            ("reg_inner_selected", rp_ri),
        ):
            r1 = rp_obj["matched_random"]["r1_same_sl_random"] if rp_obj["matched_random"] else None
            r2 = rp_obj["matched_random"]["r2_e6_shuffled_15m"] if rp_obj["matched_random"] else None
            stage2_rows.append(
                {
                    "model": spec.name,
                    "tf": spec.timeframe,
                    "mode": spec.mode,
                    "horizon_h": spec.horizon_hours,
                    "sl_atr": spec.sl_atr,
                    "variant": variant_key,
                    "brier": pr.get("brier"),
                    "brier_prior": pr.get("brier_prior"),
                    "mean_fold_auc": pr.get("mean_fold_auc"),
                    "p_rank_ic": pr.get("p_rank_ic"),
                    "reg_rank_ic": pr.get("reg_rank_ic"),
                    "n_trades": rp_obj["n"],
                    "hit_rate": rp_obj["hit_rate"],
                    "stop_rate": rp_obj["stop_rate"],
                    "med_hold_h": rp_obj["median_hold_hours"],
                    "net_total": rp_obj["net_total"],
                    "net_mean_bp": rp_obj["net_mean"] * 1e4 if rp_obj["net_mean"] is not None else None,
                    "pf": rp_obj["profit_factor"],
                    "dd": rp_obj["max_drawdown"],
                    "worst": rp_obj["worst_trade"],
                    "dbl_total": rp_obj["double_cost_total"],
                    "af_fund_bp": rp_obj["after_funding_mean"] * 1e4 if rp_obj["after_funding_mean"] is not None else None,
                    "zero_q": len(rp_obj["zero_alert_quarters"]),
                    "pos_q": rp_obj["positive_quarters"],
                    "r1_excess_bp": r1["excess_trade_mean_bp"] if r1 else None,
                    "r1_ci_lo": r1["quarter_ci95_bp"][0] if (r1 and r1["quarter_ci95_bp"]) else None,
                    "r1_ci_hi": r1["quarter_ci95_bp"][1] if (r1 and r1["quarter_ci95_bp"]) else None,
                    "r2_excess_tot": r2["excess_total"] if r2 else None,
                }
            )

    pd.DataFrame(stage2_rows).to_csv(output / "stage2_s_models.csv", index=False)
    write_json(output / "stage2_s_models.json", stage2_summary)

    # Export a reference TrendState-compatible standalone S component artifact (4h clock direct match)
    # strictly as a schema/contract proof (explicitly marked research_only, NOT recommended unless evidence warrants).
    ref_spec = s_specs[0]  # S_hard_json_sell_4h_24h_sl15 (4h direct clock)
    trained_folds = [f for f in stage2_summary[ref_spec.name]["folds"] if f["status"] == "trained"]
    med_p = float(np.median([f["chosen_p_threshold"] for f in trained_folds])) if trained_folds else 0.50
    med_r = float(np.median([f["chosen_reg_threshold"] for f in trained_folds])) if trained_folds else 0.0
    export_trendstate_s_component_artifact(
        output / "trendstate_s_component_reference",
        raw,
        ref_spec,
        boundary,
        meta,
        funding_4h=funding,
        repro_command=repro_cmd,
        chosen_p_threshold=med_p,
        chosen_reg_threshold=med_r,
    )

    write_json(
        output / "checksums.json",
        {
            p.relative_to(output).as_posix(): data.sha256(p)
            for p in sorted(output.rglob("*"))
            if p.is_file() and p.name != "checksums.json"
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--funding-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
