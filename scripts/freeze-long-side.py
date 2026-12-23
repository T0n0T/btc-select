"""Freeze the BTC-USDT-SWAP Long-side rule and entry model strictly before the 365-day sealed holdout.

Materializes an immutable, checksum-locked research freeze bundle (refusing to overwrite an
existing directory):
  - freeze.json                                 (full cryptographic freeze manifest)
  - agent_experiment_config.json                (btc-select-ctl / v2 compatible config, 14bp cost)
  - agent_experiment_config_default_wave.json   (compatible with default atr-tp25-sl20-72h-v1 study)
  - paper-initialization.json & paper-ledger.jsonl (0 prospective events at freeze time)
  - frozen_model/inference.json & model_seed_42..46.json (native XGBoost JSON, zero pickle/joblib)
  - checksums.json                              (SHA-256 of every generated file)

NEVER reads or inspects the 365-day sealed holdout (`>= 2025-12-20T16:00:00Z`), NEVER modifies
desktop training or user data directories, and NEVER activates any model.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from btc_select.ml.validation import to_json_safe  # noqa: E402
from btc_select_studies import long_freeze as lfreeze  # noqa: E402
from btc_select_studies.trend_state import data  # noqa: E402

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


def source_hashes() -> dict[str, str]:
    files = [
        "scripts/freeze-long-side.py",
        "engine/btc_select_studies/long_freeze.py",
        "engine/btc_select_studies/exit_optimization.py",
        "engine/btc_select_studies/long_optimization.py",
        "engine/btc_select_studies/deep_engulf.py",
        "engine/btc_select_studies/trend_state/data.py",
        "engine/btc_select_studies/trend_state/replay.py",
        "engine/btc_select/strategies/macd_deep_reversal.py",
        "engine/btc_select/ml/signals.py",
        "engine/btc_select/ml/experiment_config.py",
        "engine/btc_select/ml/training_models.py",
    ]
    return {name: data.sha256(ROOT / name) for name in files}


def package_versions() -> dict[str, str]:
    pkgs = ["pandas", "numpy", "pyarrow", "ta-lib", "xgboost-cpu", "scikit-learn", "scipy", "freqtrade"]
    out: dict[str, str] = {}
    for name in pkgs:
        try:
            out[name] = version(name)
        except Exception:
            if name == "xgboost-cpu":
                try:
                    out["xgboost"] = version("xgboost")
                except Exception:
                    out[name] = "unavailable"
            else:
                out[name] = "unavailable"
    return out


def run(args: argparse.Namespace) -> None:
    output = data.isolated(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing freeze directory: {output}")

    raw, meta = data.load_research(data.isolated(args.input))
    if meta["sha256"] != ARCHIVE_HASH:
        raise ValueError(f"Pre-sealed archive hash mismatch: {meta['sha256']} != {ARCHIVE_HASH}")
    boundary = meta["sealed_start"]

    # Fit strictly on pre-sealed settled candidates (< boundary - 72h)
    bundle = lfreeze.fit_frozen_long_bundle(raw, boundary)
    agent_cfg_14bp = lfreeze.build_agent_experiment_config(slippage_bps=2.0)
    agent_cfg_wave = lfreeze.build_agent_experiment_config(slippage_bps=0.0)
    prefix_digest = lfreeze.data_prefix_digest(raw)

    output.mkdir(parents=True)
    model_dir = output / "frozen_model"
    model_hashes = lfreeze.save_frozen_bundle(bundle, model_dir)
    parity = lfreeze.verify_frozen_bundle(model_dir)

    write_json(output / "agent_experiment_config.json", agent_cfg_14bp)
    write_json(output / "agent_experiment_config_default_wave.json", agent_cfg_wave)

    frozen_at = datetime.now(UTC).isoformat()
    ledger_path = output / "paper-ledger.jsonl"
    ledger_path.write_text("", encoding="utf-8")

    paper_init = {
        "schema": "btc-select-long-paper-init-v1",
        "freeze_id": lfreeze.FROZEN_LONG_ID,
        "frozen_at_utc": frozen_at,
        "data_end_exclusive_utc": boundary.isoformat(),
        "eligible_signals": 0,
        "appended_events": 0,
        "ledger_relative_path": "paper-ledger.jsonl",
        "scope": (
            "Prospective Long-only paper observation ledger initialized at pre-sealed boundary; "
            "0 post-freeze events recorded. Never auto-activates desktop models or places orders."
        ),
    }
    write_json(output / "paper-initialization.json", paper_init)

    freeze_manifest = {
        "schema": lfreeze.FROZEN_LONG_SCHEMA,
        "freeze_id": lfreeze.FROZEN_LONG_ID,
        "frozen_at_utc": frozen_at,
        "git_head": git_head(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(),
        "research_only": True,
        "desktop_activatable": False,
        "sealed_holdout_touched": False,
        "short_side_status": "FROZEN_OFF_RESEARCH_ONLY",
        "symbol": lfreeze.FROZEN_SYMBOL,
        "data_end_exclusive_utc": boundary.isoformat(),
        "pre_sealed_archive_sha256": meta["sha256"],
        "data_prefix": prefix_digest,
        "selection_rationale": (
            "Selected L_notp_sl20_168h (7d time exit + 2.0 ATR hard stop, no fixed TP) decoupled "
            "from the 72h TP2.5/SL2.0 entry classifier (Macd4hDeepReversal + F4_core12_only + "
            "A7 forward_oof Platt 5-seed bag, B55 tier). L_notp_sl20_168h has minimal degrees of "
            "freedom (2 exit parameters), won 10/10 folds unanimously under strictly past-only in-fold "
            "selection, lifted A7_B55 from +45.3% (PF 1.73) to +140.5% (PF 2.30, 2x cost +125.7%, "
            "DD -12.9%, 0 zero-alert quarters, mkt excess +219.8 bp [+95.9, +366.0]), and replicated "
            "on v2 single-seed V2_platt_seed42 (+38.0% -> +107.7%, PF 2.06)."
        ),
        "entry_spec": {
            "strategy": lfreeze.FROZEN_STRATEGY,
            "strategy_params": dict(lfreeze.FROZEN_STRATEGY_PARAMS),
            "feature_columns": list(lfreeze.FROZEN_FEATURES),
            "train_label_spec": bundle["train_label_spec"],
            "model_primary_research": {
                "protocol": "A7_past_full_shallow_platt_bag5",
                "window": "full",
                "xgb_params": dict(lfreeze.FROZEN_XGB_PARAMS),
                "seeds": list(lfreeze.FROZEN_SEEDS),
                "calibration": bundle["calibration"],
                "alert_rule": bundle["alert_rule"],
            },
            "model_v2_desktop_companion": {
                "protocol": "V2_platt_seed42",
                "config_file_14bp": "agent_experiment_config.json",
                "config_file_default_wave": "agent_experiment_config_default_wave.json",
                "companion_calibration": bundle["v2_single_seed_companion"],
            },
        },
        "execution_exit_spec": {
            **bundle["exec_exit_spec"],
            "position_mode": "single_position_non_overlapping_1x_nominal",
            "entry_fill": "next_15m_bar_open_after_utc_4h_close",
            "stop_priority": "gap_open_then_intraday_low_conservative",
            "taker_fee_per_side": 0.0005,
            "adverse_slippage_per_side": 0.0002,
            "round_trip_cost": 0.0014,
            "funding_rule": "evaluated_separately_long_pays_positive_funding",
        },
        "training_audit": bundle["training_audit"],
        "parity_check": parity,
        "exploratory_evidence_summary_10fold_pre_sealed": {
            "source_study": "docs/research/exit-opt-bs-20261223/README.md",
            "val_window": "2023-07-04T16:00:00Z..2025-12-20T16:00:00Z (10 rolling folds)",
            "A7_B55_decoupled_168h_notp": {
                "n_trades": 46,
                "win_rate": 0.4783,
                "net_mean_bp": 216.5,
                "without_best1_bp": 156.8,
                "without_best3_bp": 85.9,
                "after_funding_bp": 207.3,
                "net_total_pct": 140.5,
                "double_cost_total_pct": 125.7,
                "max_drawdown_pct": -12.9,
                "profit_factor": 2.30,
                "zero_alert_quarters": 0,
                "positive_quarters": "7/10",
                "market_random_excess_bp": 219.8,
                "market_random_ci95_bp": [95.9, 366.0],
            },
            "V2_platt_seed42_B55_decoupled_168h_notp": {
                "n_trades": 45,
                "net_total_pct": 107.7,
                "double_cost_total_pct": 95.2,
                "max_drawdown_pct": -17.2,
                "profit_factor": 2.06,
                "market_random_excess_bp": 200.5,
                "market_random_ci95_bp": [59.0, 358.1],
            },
        },
        "non_retuning_rules": [
            "Do not retune strategy_params, feature_columns, xgb_params, B55 threshold, or 168h exit on pre-sealed history.",
            "Evaluate the 365-day sealed holdout (>= 2025-12-20T16:00:00Z) AT MOST ONCE under this exact frozen bundle.",
            "Do not retrain the entry classifier on 168h labels; keep the 72h entry label decoupled from the 168h execution exit.",
            "Do not use sealed holdout outcomes to switch back to ratchet/scale50/TP rules and claim unbiased acceptance.",
            "Any future model activation in BTC Select remains a manual human decision.",
        ],
        "limitations": [
            "Pre-sealed 2022-2025 evidence is exploratory; true out-of-sample proof requires one-shot sealed evaluation and post-freeze forward observation.",
            "F4_core12 filtering advantage over unfiltered deep candidates comes primarily from cross-quarter regime timing rather than within-quarter ranking.",
            "Desktop BTC Select currently executes advise_entry only and does not execute 168h exit tracking automatically.",
            "Short side remains frozen OFF due to lack of statistically significant net edge.",
        ],
        "source_sha256": source_hashes(),
        "frozen_model_sha256": {f"frozen_model/{k}": v for k, v in model_hashes.items()},
    }
    write_json(output / "freeze.json", freeze_manifest)

    checksum_targets = [
        "freeze.json",
        "agent_experiment_config.json",
        "agent_experiment_config_default_wave.json",
        "paper-initialization.json",
        "paper-ledger.jsonl",
        "frozen_model/inference.json",
        *(f"frozen_model/model_seed_{s}.json" for s in lfreeze.FROZEN_SEEDS),
    ]
    checksums = {rel: data.sha256(output / rel) for rel in checksum_targets}
    write_json(output / "checksums.json", checksums)

    tr_audit = bundle["training_audit"]
    cal_info = bundle["calibration"]
    print(f"FROZEN LONG BUNDLE CREATED: {output}")
    print(f"  freeze_id: {lfreeze.FROZEN_LONG_ID}")
    print(f"  pre-sealed boundary: {tr_audit['boundary_utc']}")
    print(
        f"  settled train candidates: n={tr_audit['train_n']} "
        f"(pos={tr_audit['train_pos']}, rate={tr_audit['train_base_rate']:.3f}, "
        f"latest_settlement={tr_audit['latest_train_settlement_utc']})"
    )
    print(
        f"  forward OOF Platt: slope={cal_info['slope']:.4f}, intercept={cal_info['intercept']:.4f}, "
        f"oof_n={cal_info['oof_n']} ({len(cal_info['oof_blocks'])} blocks)"
    )
    print(f"  native JSON parity max_err: {parity}")
    print(f"  checksums written: {len(checksums)} files")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create immutable pre-sealed Long freeze bundle.")
    parser.add_argument("--input", required=True, type=Path, help="Isolated pre-sealed research archive directory.")
    parser.add_argument("--output", required=True, type=Path, help="New non-existent output directory for freeze bundle.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
