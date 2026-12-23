"""Immutable Long-side freeze specification, native JSON model export, and causal inference.

Frozen specification (`macd4h-deep-core12-72hfit-168hnotp-v1`):
- Entry strategy: built-in `Macd4hDeepReversal` with frozen R4 gate parameters.
- Features: 12 domain-core native strategy columns (`F4_core12_only`), zero extra dependencies.
- Entry classifier training target: 72h ATR barrier (`tp_atr=2.5, sl_atr=2.0, cost=0.07%/side`).
- Entry model: `full` expanding window, `XGB_SHALLOW` (`max_depth=2, n_estimators=90, lr=0.05,
  min_child_weight=3, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0`), 5-seed bag
  (`42..46`), strictly past-only forward-chaining purged OOF monotonic Platt calibration.
- Alert rule: `p_B >= 0.55` (`B55`) with desktop trend-segment deduplication (`first_qualified`).
- Decoupled execution exit rule: `L_notp_sl20_168h` (next 15m open entry, 1x nominal, fixed
  hard stop `entry - 2.0 * ATR_4h`, NO fixed take-profit, 168h / 7-day time exit, single-position
  non-overlapping replay, `0.07%/side` fee+slippage, funding accounted separately).

Strictly research-only: never reads sealed holdout (`>= sealed_start`), never writes user desktop
data directory, never registers or activates desktop models, and never alters v2 model packages.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import talib
import xgboost as xgb
from scipy.special import expit, logit

from btc_select.ml.experiment_config import resolve_config
from btc_select.ml.signals import first_qualified
from btc_select.ml.training_models import _MonotonicPlattCalibrator
from btc_select.runtime.candles import STEP, aggregate
from btc_select.strategies.loader import analyze

from . import deep_engulf as base_study
from . import exit_optimization as eopt
from . import long_optimization as lopt
from .trend_state.data import BAR, validate_history
from .trend_state.replay import COST

FROZEN_LONG_SCHEMA = "btc-select-long-freeze-v1"
FROZEN_LONG_ID = "macd4h-deep-core12-72hfit-168hnotp-v1"
FROZEN_SYMBOL = "BTC-USDT-SWAP"
FROZEN_STRATEGY = "Macd4hDeepReversal"
FROZEN_STRATEGY_PARAMS: dict[str, int] = dict(base_study.PARAMS)
FROZEN_FEATURES: tuple[str, ...] = tuple(lopt.CORE12_COLS)
FROZEN_XGB_PARAMS: dict[str, Any] = dict(lopt.XGB_SHALLOW)
FROZEN_SEEDS: tuple[int, ...] = tuple(lopt.SEEDS_BAG5)
FROZEN_CALIBRATION = "forward_oof_platt"
FROZEN_ALERT_TIER = "B55"
FROZEN_PROB_THRESHOLD = 0.55
FROZEN_TRAIN_EXIT_NAME = "L_cur_tp25_sl20_72h"
FROZEN_EXEC_EXIT_NAME = "L_notp_sl20_168h"
FROZEN_COST_PER_SIDE = float(COST)  # 0.0005 taker fee + 0.0002 adverse slippage
PARITY_ATOL = 1e-6


def get_frozen_train_spec() -> eopt.ExitSpec:
    return next(s for s in eopt.LONG_EXIT_SPECS if s.name == FROZEN_TRAIN_EXIT_NAME)


def get_frozen_exec_spec() -> eopt.ExitSpec:
    return next(s for s in eopt.LONG_EXIT_SPECS if s.name == FROZEN_EXEC_EXIT_NAME)


def data_prefix_digest(raw_15m: pd.DataFrame) -> dict[str, Any]:
    """Content digest of little-endian UTC ns dates + row-major float64 OHLCV."""
    dates = pd.to_datetime(raw_15m["date"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
    ohlcv = np.ascontiguousarray(
        raw_15m[["open", "high", "low", "close", "volume"]].to_numpy(dtype="<f8")
    )
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(dates, dtype="<i8").tobytes())
    h.update(ohlcv.tobytes())
    return {
        "rows": int(len(raw_15m)),
        "start_utc": pd.Timestamp(raw_15m["date"].iloc[0]).isoformat() if len(raw_15m) else None,
        "last_bar_open_utc": pd.Timestamp(raw_15m["date"].iloc[-1]).isoformat() if len(raw_15m) else None,
        "data_end_exclusive_utc": (
            (pd.Timestamp(raw_15m["date"].iloc[-1]) + STEP).isoformat() if len(raw_15m) else None
        ),
        "content_sha256": h.hexdigest(),
        "definition": "SHA256 of little-endian UTC nanosecond dates followed by row-major float64 open/high/low/close/volume",
    }


def build_agent_experiment_config(*, slippage_bps: float = 2.0) -> dict[str, Any]:
    """Return a strictly validated btc-select-ctl / training.py compatible v2 experiment config.

    Note: desktop / v2 training uses single-seed binary:logistic XGBoost + monotonic Platt
    on the frozen 72h training label (`F4_core12_only`, `XGB_SHALLOW`, `windows=["full"]`, zero
    Optuna search). The decoupled 168h execution exit (`L_notp_sl20_168h`) is applied downstream
    in execution/risk management and does not alter the entry classifier training label.
    """
    raw_cfg: dict[str, Any] = {
        "schema_version": 1,
        "strategy": FROZEN_STRATEGY,
        "label": {
            "kind": "atr_barrier",
            "tp_atr": 2.5,
            "sl_atr": 2.0,
            "horizon_hours": 72,
            "fee_bps": 10.0,
            "slippage_bps": float(slippage_bps),
        },
        "features": {
            "czsc": False,
            "include": list(FROZEN_FEATURES),
            "exclude": [],
            "ablation": "off",
        },
        "history_days": "full",
        "windows": ["full"],
        "strategy_params": dict(FROZEN_STRATEGY_PARAMS),
        "xgb": {
            "B": dict(FROZEN_XGB_PARAMS),
            "S": dict(FROZEN_XGB_PARAMS),
        },
        "search": {
            "strategy_trials": 0,
            "xgb_trials": {"B": 0, "S": 0},
            "seed": 42,
        },
        "resources": {
            "threads": 1,
            "max_runtime_seconds": 1800,
            "max_disk_bytes": 536_870_912,
        },
    }
    return resolve_config(raw_cfg, strategy=FROZEN_STRATEGY)


def prepare_frozen_4h_frame(raw_15m: pd.DataFrame, boundary: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compute strictly causal 4h-close strategy frame containing the 12 frozen native features + ATR_4h."""
    clipped = raw_15m.copy()
    if boundary is not None:
        clipped = validate_history(clipped, boundary)
    else:
        clipped["date"] = pd.to_datetime(clipped["date"], utc=True)
        clipped = clipped.sort_values("date").reset_index(drop=True)

    analyzed = analyze(
        clipped,
        "BTC",
        FROZEN_STRATEGY,
        use_czsc=False,
        params=FROZEN_STRATEGY_PARAMS,
    )
    exact = (analyzed["date"] + STEP).dt.floor("4h").eq(analyzed["date"] + STEP)
    if analyzed["enter_short"].any() or analyzed.loc[~exact, "enter_long"].any():
        raise ValueError("Frozen Macd4hDeepReversal invariant violated: unexpected short or off-4h signal")
    if (analyzed["alert_eligible_B"].ne(analyzed["alert_eligible_B"].shift(fill_value=False)) & ~exact).any():
        raise ValueError("Eligibility changed between UTC 4h closes")

    frame_4h = analyzed.loc[exact].copy()
    frame_4h.index = pd.DatetimeIndex(frame_4h["date"] + STEP, name="decision")

    four = aggregate(clipped, "4h")
    atr4 = pd.Series(
        talib.ATR(
            four["high"].to_numpy(dtype=np.float64),
            four["low"].to_numpy(dtype=np.float64),
            four["close"].to_numpy(dtype=np.float64),
            timeperiod=14,
        ),
        index=pd.DatetimeIndex(four["date"] + BAR, name="decision"),
    )
    frame_4h["atr_4h"] = atr4.reindex(frame_4h.index).to_numpy(dtype=np.float64)

    missing = [col for col in FROZEN_FEATURES if col not in frame_4h.columns]
    if missing:
        raise ValueError(f"Missing frozen feature column(s): {missing}")
    return frame_4h


def _fit_bag_with_boosters(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    xgb_params: dict[str, Any],
    seeds: tuple[int, ...],
) -> tuple[list[tuple[int, xgb.Booster]], np.ndarray, np.ndarray, np.ndarray, dict[int, int]]:
    """Fit deterministic multi-seed CPU XGBoost binary classifiers and return native boosters + scaler."""
    X_tr = np.where(np.isfinite(X_fit), X_fit, 0.0).astype(np.float64)
    lo = X_tr.min(axis=0)
    hi = X_tr.max(axis=0)
    span = hi - lo
    keep = span > 0.0
    if not np.any(keep):
        raise ValueError("All frozen feature columns are constant in training window")

    X_tr_s = 2.0 * (X_tr[:, keep] - lo[keep]) / span[keep] - 1.0
    boosters: list[tuple[int, xgb.Booster]] = []
    split_counts: dict[int, int] = {}
    kept_indices = np.flatnonzero(keep)

    for seed in seeds:
        clf = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            n_jobs=1,
            random_state=int(seed),
            **xgb_params,
        )
        clf.fit(X_tr_s, y_fit)
        bst = clf.get_booster()
        boosters.append((int(seed), bst))
        for key, cnt in bst.get_score(importance_type="weight").items():
            idx = int(key[1:])
            orig = int(kept_indices[idx])
            split_counts[orig] = split_counts.get(orig, 0) + int(cnt)

    return boosters, keep, lo, hi, split_counts


def _predict_with_boosters(
    boosters: list[tuple[int, xgb.Booster]],
    keep: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    X: np.ndarray,
) -> np.ndarray:
    X_clean = np.where(np.isfinite(X), X, 0.0).astype(np.float64)
    span = hi - lo
    X_s = 2.0 * (X_clean[:, keep] - lo[keep]) / span[keep] - 1.0
    dmat = xgb.DMatrix(X_s)
    probs = np.zeros(len(X_s), dtype=np.float64)
    for _, bst in boosters:
        probs += bst.predict(dmat).astype(np.float64)
    probs /= float(len(boosters))
    return probs


def _platt_transform(raw_p: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    p = np.clip(np.asarray(raw_p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.clip(expit(float(slope) * logit(p) + float(intercept)), 0.0, 1.0)


def fit_frozen_long_bundle(
    raw_pre_sealed: pd.DataFrame,
    boundary: pd.Timestamp,
    *,
    seeds: tuple[int, ...] = FROZEN_SEEDS,
) -> dict[str, Any]:
    """Fit the immutable pre-sealed Long entry bundle strictly on settled rows (< boundary - 72h)."""
    frame_4h = prepare_frozen_4h_frame(raw_pre_sealed, boundary)
    train_spec = get_frozen_train_spec()
    purge_td = pd.Timedelta(hours=train_spec.horizon_hours)

    outcomes_72h = eopt.simulate_exit_outcomes(
        raw_pre_sealed,
        frame_4h.index,
        frame_4h["atr_4h"].to_numpy(dtype=np.float64),
        train_spec,
        cost_per_side=FROZEN_COST_PER_SIDE,
    )

    cols = list(FROZEN_FEATURES)
    finite_ok = np.isfinite(frame_4h[cols].to_numpy(dtype=np.float64)).all(axis=1)
    tr_mask = (
        frame_4h["enter_long"].eq(1)
        & finite_ok
        & (frame_4h.index < boundary)
        & ((frame_4h.index + purge_td) < boundary)
        & outcomes_72h["label"].notna()
    )
    train_df = frame_4h.loc[tr_mask].copy()
    train_df["label_B"] = outcomes_72h.loc[tr_mask, "label"].to_numpy(dtype=np.float64)
    train_df["ret_B"] = outcomes_72h.loc[tr_mask, "net"].to_numpy(dtype=np.float64)

    n_train = len(train_df)
    if n_train < 24:
        raise ValueError(f"Insufficient settled pre-sealed training candidates: {n_train}")

    y_bin = (train_df["label_B"].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
    n_pos = int(y_bin.sum())
    if n_pos < 4 or (n_train - n_pos) < 4:
        raise ValueError(f"Insufficient class balance in training window: pos={n_pos}, n={n_train}")

    latest_decision = pd.Timestamp(train_df.index.max())
    latest_settlement = latest_decision + purge_td
    if latest_settlement >= boundary:
        raise ValueError(f"Purge invariant violated: {latest_settlement} >= {boundary}")

    # Strictly past-only forward-chaining purged OOF calibration
    oof_p, oof_y, block_audit = lopt._forward_purged_oof_probs(
        train_df,
        cols,
        FROZEN_XGB_PARAMS,
        seeds,
        purge_td=purge_td,
    )
    if len(oof_p) < 8 or int(oof_y.sum()) < 2 or int((1 - oof_y).sum()) < 2:
        raise ValueError(f"Insufficient forward OOF calibration samples: n={len(oof_p)}")

    cal = _MonotonicPlattCalibrator().fit_from_probs(oof_p, oof_y)

    # Fit single-seed (seed=42) companion calibrator for v2 parity tracking
    oof_p42, oof_y42, _ = lopt._forward_purged_oof_probs(
        train_df,
        cols,
        FROZEN_XGB_PARAMS,
        (42,),
        purge_td=purge_td,
    )
    cal_v2 = _MonotonicPlattCalibrator().fit_from_probs(oof_p42, oof_y42)

    X_fit = train_df[cols].to_numpy(dtype=np.float64)
    boosters, keep, lo, hi, split_counts = _fit_bag_with_boosters(
        X_fit, y_bin, FROZEN_XGB_PARAMS, seeds
    )

    # Deterministic verification vectors from the last min(10, n_train) settled candidates
    n_ver = min(10, n_train)
    ver_df = train_df.iloc[-n_ver:]
    X_ver = ver_df[cols].to_numpy(dtype=np.float64)
    raw_ver = _predict_with_boosters(boosters, keep, lo, hi, X_ver)
    cal_ver = _platt_transform(raw_ver, cal.slope, cal.intercept)

    raw_ver_s42 = _predict_with_boosters([boosters[0]], keep, lo, hi, X_ver)
    cal_ver_s42 = _platt_transform(raw_ver_s42, cal_v2.slope, cal_v2.intercept)

    feature_splits = {cols[idx]: int(cnt) for idx, cnt in sorted(split_counts.items())}

    return {
        "schema": FROZEN_LONG_SCHEMA,
        "freeze_id": FROZEN_LONG_ID,
        "research_only": True,
        "desktop_activatable": False,
        "strategy": FROZEN_STRATEGY,
        "strategy_params": dict(FROZEN_STRATEGY_PARAMS),
        "feature_columns": cols,
        "xgb_params": dict(FROZEN_XGB_PARAMS),
        "seeds": list(seeds),
        "calibration": {
            "method": FROZEN_CALIBRATION,
            "slope": float(cal.slope),
            "intercept": float(cal.intercept),
            "oof_n": int(len(oof_p)),
            "oof_pos": int(oof_y.sum()),
            "oof_blocks": [
                {
                    "block": int(b["block"]),
                    "fit_n": int(b["fit_n"]),
                    "pred_n": int(b["pred_n"]),
                    "latest_fit_settlement": pd.Timestamp(b["latest_fit_settlement"]).isoformat(),
                    "block_start": pd.Timestamp(b["block_start"]).isoformat(),
                }
                for b in block_audit
            ],
        },
        "v2_single_seed_companion": {
            "seed": 42,
            "calibration_method": FROZEN_CALIBRATION,
            "slope": float(cal_v2.slope),
            "intercept": float(cal_v2.intercept),
            "oof_n": int(len(oof_p42)),
        },
        "scaler": {
            "keep_mask": [bool(x) for x in keep.tolist()],
            "lo": [float(x) for x in lo.tolist()],
            "hi": [float(x) for x in hi.tolist()],
        },
        "training_audit": {
            "boundary_utc": pd.Timestamp(boundary).isoformat(),
            "train_n": int(n_train),
            "train_pos": int(n_pos),
            "train_base_rate": float(n_pos / n_train),
            "first_train_decision_utc": pd.Timestamp(train_df.index.min()).isoformat(),
            "latest_train_decision_utc": latest_decision.isoformat(),
            "latest_train_settlement_utc": latest_settlement.isoformat(),
            "purge_hours": int(train_spec.horizon_hours),
            "feature_splits_total": feature_splits,
        },
        "train_label_spec": asdict(train_spec),
        "exec_exit_spec": asdict(get_frozen_exec_spec()),
        "alert_rule": {
            "side": "B",
            "tier": FROZEN_ALERT_TIER,
            "prob_threshold": float(FROZEN_PROB_THRESHOLD),
            "dedup": "first_qualified_per_alert_eligible_B_segment",
        },
        "verification": {
            "atol": PARITY_ATOL,
            "timestamps_utc": [pd.Timestamp(ts).isoformat() for ts in ver_df.index],
            "features": [[float(v) for v in row] for row in X_ver.tolist()],
            "raw_prob_bag": [float(x) for x in raw_ver.tolist()],
            "cal_prob_bag": [float(x) for x in cal_ver.tolist()],
            "alert_B55_bag": [bool(x >= FROZEN_PROB_THRESHOLD) for x in cal_ver.tolist()],
            "raw_prob_seed42": [float(x) for x in raw_ver_s42.tolist()],
            "cal_prob_seed42": [float(x) for x in cal_ver_s42.tolist()],
        },
        "_boosters": boosters,
    }


def save_frozen_bundle(bundle: dict[str, Any], bundle_dir: Path) -> dict[str, str]:
    """Save native XGBoost JSON boosters and inference metadata without pickle/joblib."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    boosters: list[tuple[int, xgb.Booster]] = bundle["_boosters"]

    booster_files: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}
    for seed, bst in boosters:
        fname = f"model_seed_{seed}.json"
        fpath = bundle_dir / fname
        bst.save_model(str(fpath))
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        booster_files.append({"seed": int(seed), "file": fname, "sha256": digest})
        file_hashes[fname] = digest

    payload = {k: v for k, v in bundle.items() if k != "_boosters"}
    payload["boosters"] = booster_files
    inf_path = bundle_dir / "inference.json"
    inf_path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    file_hashes["inference.json"] = hashlib.sha256(inf_path.read_bytes()).hexdigest()
    return file_hashes


def load_frozen_bundle(bundle_dir: Path) -> tuple[dict[str, Any], list[tuple[int, xgb.Booster]]]:
    """Load native XGBoost JSON boosters and verify booster SHA-256 digests."""
    inf_path = bundle_dir / "inference.json"
    meta = json.loads(inf_path.read_text(encoding="utf-8"))
    boosters: list[tuple[int, xgb.Booster]] = []
    for entry in meta["boosters"]:
        fpath = bundle_dir / entry["file"]
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"Booster checksum mismatch for {entry['file']}")
        bst = xgb.Booster()
        bst.load_model(str(fpath))
        boosters.append((int(entry["seed"]), bst))
    return meta, boosters


def predict_frozen_probs(
    bundle_dir: Path,
    X: np.ndarray,
    *,
    single_seed_v2: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(raw_probs, calibrated_probs)` from a saved frozen native JSON bundle."""
    meta, boosters = load_frozen_bundle(bundle_dir)
    keep = np.asarray(meta["scaler"]["keep_mask"], dtype=bool)
    lo = np.asarray(meta["scaler"]["lo"], dtype=np.float64)
    hi = np.asarray(meta["scaler"]["hi"], dtype=np.float64)
    if single_seed_v2:
        s42 = [b for b in boosters if b[0] == 42]
        if not s42:
            raise ValueError("Seed 42 booster not found in bundle")
        raw_p = _predict_with_boosters(s42, keep, lo, hi, X)
        cal_cfg = meta["v2_single_seed_companion"]
    else:
        raw_p = _predict_with_boosters(boosters, keep, lo, hi, X)
        cal_cfg = meta["calibration"]
    cal_p = _platt_transform(raw_p, float(cal_cfg["slope"]), float(cal_cfg["intercept"]))
    return raw_p, cal_p


def verify_frozen_bundle(bundle_dir: Path) -> dict[str, float]:
    """Verify native JSON reload parity against stored verification vectors within 1e-6."""
    meta, _ = load_frozen_bundle(bundle_dir)
    ver = meta["verification"]
    atol = float(ver["atol"])
    X = np.asarray(ver["features"], dtype=np.float64)

    raw_bag, cal_bag = predict_frozen_probs(bundle_dir, X, single_seed_v2=False)
    err_raw = float(np.max(np.abs(raw_bag - np.asarray(ver["raw_prob_bag"], dtype=np.float64))))
    err_cal = float(np.max(np.abs(cal_bag - np.asarray(ver["cal_prob_bag"], dtype=np.float64))))
    if err_raw > atol or err_cal > atol:
        raise AssertionError(f"Frozen bag parity failed: err_raw={err_raw}, err_cal={err_cal}")

    raw_42, cal_42 = predict_frozen_probs(bundle_dir, X, single_seed_v2=True)
    err_raw_42 = float(np.max(np.abs(raw_42 - np.asarray(ver["raw_prob_seed42"], dtype=np.float64))))
    err_cal_42 = float(np.max(np.abs(cal_42 - np.asarray(ver["cal_prob_seed42"], dtype=np.float64))))
    if err_raw_42 > atol or err_cal_42 > atol:
        raise AssertionError(f"Frozen seed42 parity failed: err_raw={err_raw_42}, err_cal={err_cal_42}")

    return {
        "max_abs_err_raw_bag": err_raw,
        "max_abs_err_cal_bag": err_cal,
        "max_abs_err_raw_seed42": err_raw_42,
        "max_abs_err_cal_seed42": err_cal_42,
    }


def score_frozen_long_frame(
    raw_15m: pd.DataFrame,
    bundle_dir: Path,
    *,
    single_seed_v2: bool = False,
) -> pd.DataFrame:
    """Strictly causal end-to-end scoring of 15m OHLCV into UTC 4h B55 alerts (no future peeking)."""
    frame_4h = prepare_frozen_4h_frame(raw_15m, boundary=None)
    meta, _ = load_frozen_bundle(bundle_dir)
    cols = list(meta["feature_columns"])
    threshold = float(meta["alert_rule"]["prob_threshold"])

    cand = frame_4h["enter_long"].eq(1) & np.isfinite(frame_4h[cols].to_numpy(dtype=np.float64)).all(axis=1)
    raw_p = np.full(len(frame_4h), np.nan, dtype=np.float64)
    cal_p = np.full(len(frame_4h), np.nan, dtype=np.float64)
    if cand.any():
        X_cand = frame_4h.loc[cand, cols].to_numpy(dtype=np.float64)
        rp, cp = predict_frozen_probs(bundle_dir, X_cand, single_seed_v2=single_seed_v2)
        pos = np.flatnonzero(cand.to_numpy(dtype=bool))
        raw_p[pos] = rp
        cal_p[pos] = cp

    out = frame_4h[["date", "close", "atr_4h", "trend", "enter_long", "alert_eligible_B", *cols]].copy()
    out["raw_p_B"] = raw_p
    out["p_B"] = cal_p
    out["alert_B55"] = first_qualified(out, "B", out["p_B"].ge(threshold)).to_numpy(dtype=bool)
    return out
