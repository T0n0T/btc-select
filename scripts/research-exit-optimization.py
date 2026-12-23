"""Run dual-side (Long & Short) exit-rule optimization on the physically isolated BTC archive.

Part 1 — Long Side (Macd4hDeepReversal + F4_core12_only, 10 strictly past-only rolling folds):
  1A. Decoupled execution exit spectrum on frozen 72h F4_core12 entries (12 exits including
      fixed TP/SL, 7d No-TP, 50% partial TP + 7d rest, delayed +3 ATR ratchet, trailing stop)
      + strictly in-fold past-only exit selection.
  1B. Matched-label walk-forward retraining under target exit labels (72h TP2.5, 120h TP4.0,
      168h TP5.0, 168h No-TP, 168h Scale50, 168h Ratchet) for BOTH 5-seed bag and v2-compatible
      single-seed models, each evaluated with exact same-rule matched random controls.

Part 2 — Short Side (12 strictly past-only rolling folds):
  2A. Short exit spectrum (12 exits: 8h/12h/24h/48h/72h/168h with quick TP, wide TP, 50% partial TP,
      +1.5 ATR breakeven ratchet, trailing stop, No-TP) across representative short candidates
      (B0_4h, B0_1h, JSON_sell_1h, JSON_sell_4h, Ma144_1h, SwingBreakout_4h, MACD_high_4h)
      + strictly in-fold past-only exit selection.
  2B. Matched-label retraining of compact 12-feature MACD+KDJ Short S models (S_core12) across
      key short exit labels (TP1.5/SL1.5/24h, TP2.5/SL1.5/48h, Scale50/48h, Ratchet/48h, NoTP/72h).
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

from btc_select.ml.signals import first_qualified  # noqa: E402
from btc_select.ml.validation import build_rolling_folds, to_json_safe  # noqa: E402
from btc_select_studies import exit_optimization as eopt  # noqa: E402
from btc_select_studies import long_optimization as lopt  # noqa: E402
from btc_select_studies import short_sell_study as sstudy  # noqa: E402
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


def code_hashes() -> dict[str, str]:
    files = [
        Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "engine/btc_select_studies/exit_optimization.py",
        "engine/btc_select_studies/long_optimization.py",
        "engine/btc_select_studies/short_sell_study.py",
        "engine/btc_select_studies/short_sell_metrics.py",
        "engine/btc_select_studies/trend_state/data.py",
        "engine/btc_select_studies/trend_state/replay.py",
        "engine/btc_select/strategies/macd_deep_reversal.py",
    ]
    return {name: data.sha256(ROOT / name) for name in files}


def _row_from_summary(prefix: dict, res: dict) -> dict:
    rp = res["replay"]
    mkt = res["market_random"]
    cp = res["candidate_pool_random"]
    return {
        **prefix,
        "event_n": res["event_n"],
        "event_mean_bp": res["event_mean_bp"],
        "mkt_pool_bp": res["market_pool_mean_bp"],
        "mkt_ex_bp": mkt["excess_bp"] if mkt else None,
        "mkt_ci_lo": mkt["quarter_ci95_bp"][0] if (mkt and mkt["quarter_ci95_bp"]) else None,
        "mkt_ci_hi": mkt["quarter_ci95_bp"][1] if (mkt and mkt["quarter_ci95_bp"]) else None,
        "pool_ex_bp": cp["excess_bp"] if cp else None,
        "pool_ci_lo": cp["quarter_ci95_bp"][0] if (cp and cp["quarter_ci95_bp"]) else None,
        "pool_ci_hi": cp["quarter_ci95_bp"][1] if (cp and cp["quarter_ci95_bp"]) else None,
        "rp_n": rp["n"],
        "rp_skip": res["counts"]["skipped_overlap"],
        "rp_win_rate": rp["hit_rate"],
        "rp_avg_bp": rp["net_mean_bp"],
        "rp_tot": rp["net_total"],
        "rp_dd": rp["max_drawdown"],
        "rp_pf": rp["profit_factor"],
        "rp_rr": rp["rr"],
        "rp_wo_best_bp": rp["without_best_bp"],
        "rp_dbl_tot": rp["double_cost_total"],
        "rp_af_fund_bp": rp["after_funding_bp"],
        "rp_med_h": rp["med_hold_hours"],
        "rp_stop_rate": rp["stop_rate"],
        "rp_take_rate": rp["take_rate"],
        "rp_ratchet_rate": rp["ratchet_rate"],
        "rp_zero_q": len(rp["zero_quarters"]),
        "rp_pos_q": rp["positive_quarters"],
    }


def run(args: argparse.Namespace) -> None:
    output = data.isolated(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    raw, meta = data.load_research(data.isolated(args.input))
    if meta["sha256"] != ARCHIVE_HASH:
        raise ValueError("Archive hash mismatch")
    boundary = meta["sealed_start"]

    all_folds = build_rolling_folds(meta["start"], boundary)
    folds_10 = [f for f in all_folds if f["fold_index"] >= 2]  # Long 10 folds (2023-07..2025-12)
    folds_12 = all_folds  # Short 12 folds (2023-01..2025-12)
    first_val = folds_12[0]["val_start"]

    funding, funding_files = pd.Series(dtype=float), {}
    if args.funding_root:
        grid_4h = pd.date_range(first_val.floor("4h"), boundary, freq="4h", inclusive="left", tz="UTC")
        funding, funding_files = data.funding_prefix(args.funding_root, SYMBOL, grid_4h, boundary)

    output.mkdir(parents=True)
    repro_cmd = (
        f"engine/.venv/bin/python scripts/research-exit-optimization.py "
        f"--input {args.input} "
        + (f"--funding-root {args.funding_root} " if args.funding_root else "")
        + f"--output {args.output}"
    )

    # =========================================================================
    # PART 1: LONG SIDE (Macd4hDeepReversal + F4_core12_only)
    # =========================================================================
    frame_4h, _ = lopt.prepare_extended(raw, boundary)
    val10_start, val10_end = folds_10[0]["val_start"], folds_10[-1]["val_end"]
    long_specs = {s.name: s for s in eopt.LONG_EXIT_SPECS}
    long_outcomes = {
        s.name: eopt.simulate_exit_outcomes(
            raw, frame_4h.index, frame_4h["atr_4h"].to_numpy(float), s, funding_4h=funding
        )
        for s in eopt.LONG_EXIT_SPECS
    }

    # 1A: Decoupled execution exit spectrum on frozen 72h F4_core12_only predictions
    base_72h_a6 = eopt.walk_forward_retrain_long_for_exit(
        frame_4h, long_outcomes["L_cur_tp25_sl20_72h"], long_specs["L_cur_tp25_sl20_72h"], folds_10,
        calibration="forward_oof_prior", seeds=lopt.SEEDS_BAG5,
    )
    base_72h_a7 = eopt.walk_forward_retrain_long_for_exit(
        frame_4h, long_outcomes["L_cur_tp25_sl20_72h"], long_specs["L_cur_tp25_sl20_72h"], folds_10,
        calibration="forward_oof_platt", seeds=lopt.SEEDS_BAG5,
    )

    frozen_masks = {
        "All_deep_cands": frame_4h["enter_long"].eq(1),
        "Frozen72h_A6_B55": first_qualified(base_72h_a6["scored"], "B", base_72h_a6["scored"]["p_B"].ge(0.55)).reindex(
            frame_4h.index, fill_value=False
        ),
        "Frozen72h_A7_B55": first_qualified(base_72h_a7["scored"], "B", base_72h_a7["scored"]["p_B"].ge(0.55)).reindex(
            frame_4h.index, fill_value=False
        ),
    }

    long_decoupled: dict[str, dict[str, object]] = {}
    long_decoupled_rows: list[dict] = []
    print("=== PART 1A: Long Decoupled Exit Spectrum (Frozen 72h F4_core12 Entries, 10 Folds) ===")
    for s in eopt.LONG_EXIT_SPECS:
        long_decoupled[s.name] = {}
        for mname, mmask in frozen_masks.items():
            res = eopt.summarize_exit_replay(
                long_outcomes[s.name],
                mmask,
                spec=s,
                timeframe="4h",
                val_start=val10_start,
                val_end=val10_end,
                pool_mask=frame_4h["enter_long"].eq(1) if mname != "All_deep_cands" else None,
                compute_random=True,
            )
            long_decoupled[s.name][mname] = res
            long_decoupled_rows.append(_row_from_summary({"entry_set": mname, "exit": s.name}, res))
        r7 = long_decoupled[s.name]["Frozen72h_A7_B55"]["replay"]
        r6 = long_decoupled[s.name]["Frozen72h_A6_B55"]["replay"]
        m7 = long_decoupled[s.name]["Frozen72h_A7_B55"]["market_random"]
        print(
            f"  {s.name:26s} | A7_B55: n={r7['n']:2d} tot={r7['net_total']*100:+6.1f}% DD={r7['max_drawdown']*100:5.1f}% "
            f"PF={r7['profit_factor']:.2f} mkt_ex={m7['excess_bp']:+6.1f}bp | "
            f"A6_B55: n={r6['n']:2d} tot={r6['net_total']*100:+6.1f}% PF={r6['profit_factor']:.2f}"
        )

    # Strictly causal in-fold Long exit selection on unfiltered deep-water candidates (zero outer selection!)
    long_infold_exit = eopt.walk_forward_infold_exit_selection(
        long_outcomes, long_specs, frame_4h["enter_long"].eq(1), pool_names=eopt.LONG_INFOLD_EXIT_POOL, folds=folds_10
    )
    print(
        f"  [In-fold causal Long exit selection on All_deep] n={long_infold_exit['replay']['n']} "
        f"tot={long_infold_exit['replay']['net_total']*100:+.1f}% DD={long_infold_exit['replay']['max_drawdown']*100:.1f}% "
        f"chosen={[x['chosen_exit'] for x in long_infold_exit['chosen_by_fold']]}"
    )

    # 1B: Matched-label strictly past-only walk-forward retraining (Bag5 AND v2-compatible Single-Seed!)
    retrain_long_exits = (
        "L_cur_tp25_sl20_72h",
        "L_tp40_sl20_120h",
        "L_tp50_sl20_168h",
        "L_notp_sl20_168h",
        "L_scale50_tp25_rest168h",
        "L_ratchet_30_lock05_168h",
    )
    long_retrained: dict[str, object] = {}
    long_retrained_rows: list[dict] = []
    print("\n=== PART 1B: Long Matched-Label Retraining (F4_core12_only, 10 Folds) ===")
    for ename in retrain_long_exits:
        sp = long_specs[ename]
        for cal_tag, cal_mode, seeds in (
            ("A6_prior_bag5", "forward_oof_prior", lopt.SEEDS_BAG5),
            ("A7_platt_bag5", "forward_oof_platt", lopt.SEEDS_BAG5),
            ("V2_prior_seed42", "forward_oof_prior", (42,)),
            ("V2_platt_seed42", "forward_oof_platt", (42,)),
        ):
            key = f"{ename}__{cal_tag}"
            res = eopt.walk_forward_retrain_long_for_exit(
                frame_4h, long_outcomes[ename], sp, folds_10, calibration=cal_mode, seeds=seeds
            )
            res.pop("scored")
            long_retrained[key] = res
            pr = res["prediction"]
            for tier_name, tdata in res["tiers"].items():
                long_retrained_rows.append(
                    _row_from_summary(
                        {
                            "exit": ename,
                            "protocol": cal_tag,
                            "tier": tier_name,
                            "brier": pr["brier"],
                            "brier_prior": pr["brier_prior"],
                            "mean_fold_auc": pr["mean_fold_auc"],
                        },
                        tdata,
                    )
                )
            b55 = res["tiers"]["B55"]["replay"]
            m55 = res["tiers"]["B55"]["market_random"]
            dp55 = res["tiers"]["B55"]["candidate_pool_random"]
            tot_s = f"{b55['net_total']*100:+6.1f}%" if b55["net_total"] is not None else "   n/a"
            pf_s = f"{b55['profit_factor']:.2f}" if b55["profit_factor"] is not None else " n/a"
            mex_s = f"{m55['excess_bp']:+6.1f}bp" if m55 else "   n/a"
            dex_s = f"{dp55['excess_bp']:+5.1f}bp" if dp55 else "  n/a"
            print(
                f"  {ename:24s} {cal_tag:15s} | Br={pr['brier']:.4f}(pr={pr['brier_prior']:.4f}) AUC={pr['mean_fold_auc']:.3f} | "
                f"B55 n={b55['n']:2d} tot={tot_s} PF={pf_s} mkt={mex_s} deep={dex_s}"
            )

    pd.DataFrame(long_decoupled_rows).to_csv(output / "long_decoupled_exits.csv", index=False)
    pd.DataFrame(long_retrained_rows).to_csv(output / "long_retrained_exits.csv", index=False)
    write_json(
        output / "long_exit_summary.json",
        {"decoupled": long_decoupled, "infold_selection": long_infold_exit, "retrained": long_retrained},
    )

    # =========================================================================
    # PART 2: SHORT SIDE (Exit Spectrum + In-Fold Selection + Compact S_core12 Retraining)
    # =========================================================================
    tables = sstudy.build_timeframe_tables(
        raw,
        boundary,
        symbol="BTC",
        timeframes=("1h", "4h"),
        repo_strategies=("Ma144MacdReversal", "SwingBreakoutRetest", "MaCross4h"),
    )
    val12_start, val12_end = folds_12[0]["val_start"], folds_12[-1]["val_end"]
    short_specs = {s.name: s for s in eopt.SHORT_EXIT_SPECS}
    short_outcomes: dict[tuple[str, str], pd.DataFrame] = {}
    for tf in ("1h", "4h"):
        tbl = tables[tf]
        atr = tbl["atr_4h"].to_numpy(float)
        for s in eopt.SHORT_EXIT_SPECS:
            short_outcomes[(tf, s.name)] = eopt.simulate_exit_outcomes(
                raw, tbl.index, atr, s, funding_4h=funding
            )

    short_cands = (
        ("B0_all_4h", "4h", "ev_all_bars"),
        ("B0_all_1h", "1h", "ev_all_bars"),
        ("S1_json_sell_1h", "1h", "ev_json_sell"),
        ("S1_json_sell_4h", "4h", "ev_json_sell"),
        ("S2_repo_Ma144_1h", "1h", "ev_repo_Ma144_S"),
        ("S2_repo_SwingBreakout_4h", "4h", "ev_repo_SwingBreakoutRetest_S"),
        ("S2_repo_MaCross4h_4h", "4h", "ev_repo_MaCross4h_S"),
        ("S3_macd_high_rev_4h", "4h", "ev_macd_high_rev"),
    )

    short_grid: dict[str, dict[str, object]] = {}
    short_infold: dict[str, object] = {}
    short_grid_rows: list[dict] = []
    print("\n=== PART 2A: Short Exit Spectrum (12 Folds: 2023-01..2025-12) ===")
    for cid, tf, ev_col in short_cands:
        tbl = tables[tf]
        sig_mask = tbl[ev_col].astype(bool)
        short_grid[cid] = {}
        best_line = None
        for s in eopt.SHORT_EXIT_SPECS:
            res = eopt.summarize_exit_replay(
                short_outcomes[(tf, s.name)],
                sig_mask,
                spec=s,
                timeframe=tf,
                val_start=val12_start,
                val_end=val12_end,
                compute_random=(not cid.startswith("B0_")),
            )
            short_grid[cid][s.name] = res
            short_grid_rows.append(_row_from_summary({"candidate": cid, "tf": tf, "exit": s.name}, res))
            rp = res["replay"]
            if best_line is None or (rp["net_mean_bp"] or -1e9) > (best_line[1]["net_mean_bp"] or -1e9):
                best_line = (s.name, rp, res["market_random"])

        if not cid.startswith("B0_"):
            oc_map = {s.name: short_outcomes[(tf, s.name)] for s in eopt.SHORT_EXIT_SPECS}
            short_infold[cid] = eopt.walk_forward_infold_exit_selection(
                oc_map, short_specs, sig_mask, pool_names=eopt.SHORT_INFOLD_EXIT_POOL, folds=folds_12
            )
            inf_rp = short_infold[cid]["replay"]
            inf_s = f"infold={inf_rp['net_total']*100:+5.1f}%"
        else:
            inf_s = "infold=  n/a"

        bname, brp, bmkt = best_line
        ex_s = f"ex={bmkt['excess_bp']:+5.1f}bp" if bmkt else "ex=  n/a"
        print(
            f"  {cid:26s} | best={bname:24s} n={brp['n']:3d} avg={brp['net_mean_bp']:+5.1f}bp "
            f"tot={brp['net_total']*100:+6.1f}% DD={brp['max_drawdown']*100:5.1f}% {ex_s} | {inf_s}"
        )

    # 2B: Compact 12-feature MACD+KDJ Short S model retraining under top short-exit labels
    short_retrain_targets = (
        ("S1_json_sell_1h", "1h", "ev_json_sell"),
        ("S1_json_sell_4h", "4h", "ev_json_sell"),
        ("S2_repo_Ma144_1h", "1h", "ev_repo_Ma144_S"),
        ("S2_repo_SwingBreakout_4h", "4h", "ev_repo_SwingBreakoutRetest_S"),
    )
    short_retrain_exits = (
        "S_tp15_sl15_24h",
        "S_tp25_sl15_48h",
        "S_scale50_tp15_rest48h",
        "S_ratchet_15_be_48h",
        "S_cur_notp_sl20_72h",
    )
    short_retrained: dict[str, object] = {}
    short_retrained_rows: list[dict] = []
    print("\n=== PART 2B: Compact 12-Feature MACD+KDJ Short S Retraining Across Exits (12 Folds) ===")
    for cid, tf, ev_col in short_retrain_targets:
        tbl = tables[tf]
        for ename in short_retrain_exits:
            key = f"{cid}__{ename}"
            res = eopt.walk_forward_retrain_short_compact(
                tbl, short_outcomes[(tf, ename)], ev_col, short_specs[ename], tf, folds_12
            )
            short_retrained[key] = res
            pr = res["prediction"]
            for vkey, vdata in res["replays"].items():
                short_retrained_rows.append(
                    _row_from_summary(
                        {
                            "candidate": cid,
                            "tf": tf,
                            "exit": ename,
                            "variant": vkey,
                            "brier": pr.get("brier"),
                            "brier_prior": pr.get("brier_prior"),
                            "mean_fold_auc": pr.get("mean_fold_auc"),
                            "p_rank_ic": pr.get("p_rank_ic"),
                            "reg_rank_ic": pr.get("reg_rank_ic"),
                        },
                        vdata,
                    )
                )
            ri = res["replays"]["reg_inner"]["replay"]
            pi = res["replays"]["p_inner"]["replay"]
            auc_s = f"{pr.get('mean_fold_auc'):.3f}" if pr.get("mean_fold_auc") is not None else " n/a"
            ptot = f"{pi['net_total']*100:+5.1f}%" if pi["net_total"] is not None else "  n/a"
            rtot = f"{ri['net_total']*100:+5.1f}%" if ri["net_total"] is not None else "  n/a"
            print(
                f"  {key:48s} | AUC={auc_s} | P_in: n={pi['n']:3d} tot={ptot} | R_in: n={ri['n']:3d} tot={rtot}"
            )

    pd.DataFrame(short_grid_rows).to_csv(output / "short_exit_grid.csv", index=False)
    pd.DataFrame(short_retrained_rows).to_csv(output / "short_retrained_exits.csv", index=False)
    write_json(
        output / "short_exit_summary.json",
        {"grid": short_grid, "infold_selection": short_infold, "retrained_core12": short_retrained},
    )

    manifest = {
        "study": "dual_side_exit_optimization",
        "research_only": True,
        "symbol": SYMBOL,
        "input": meta,
        "git_head": git_head(),
        "cost_per_side": COST,
        "long_core12": lopt.CORE12_COLS,
        "short_core12": eopt.SHORT_CORE12_COLS,
        "long_folds": [f["fold_index"] for f in folds_10],
        "short_folds": [f["fold_index"] for f in folds_12],
        "funding_hashes": funding_files,
        "funding_end": (funding.index[-1] + data.BAR) if len(funding) else None,
        "python": platform.python_version(),
        "hashes": code_hashes(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "xgboost-cpu", "TA-Lib", "scipy", "pyarrow")},
        "repro_command": repro_cmd,
    }
    write_json(output / "manifest.json", manifest)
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
