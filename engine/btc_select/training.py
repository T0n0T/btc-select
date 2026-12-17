"""FreqAI CPU XGBoost training, sigmoid calibration, rolling validation, and inference."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import optuna
import pandas as pd
import sklearn
import xgboost
from freqtrade import __version__ as FREQTRADE_VERSION
from freqtrade.freqai.data_drawer import FreqaiDataDrawer
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.prediction_models.XGBoostClassifier import XGBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from .signals import LABEL_VERSION, evaluate, with_labels
from .strategy import analyze, param_space
from .validation import (
    DEFAULT_TIER,
    MIN_CAL_SAMPLES,
    MIN_CLASS_SAMPLES_CAL,
    MIN_CLASS_SAMPLES_FIT,
    MIN_FIT_SAMPLES,
    ONE_YEAR,
    THREE_MONTHS,
    WINDOW_SPECS,
    build_rolling_folds,
    compute_brier,
    empty_metrics,
    merge_and_evaluate,
    normalize_ohlcv_frame,
    score_joint_metrics,
    score_side_metrics,
    split_research_and_sealed,
    summarize_window_eligibility,
    to_json_safe,
    window_train_bounds,
)

SCHEMA_VERSION = 1
MODEL_ENGINE_VERSION = "freqai-xgb-sigmoid-v1"
MANIFEST_FILENAME = "manifest.json"
REPORT_FILENAME = "report.json"

SIDE_CONFIG: dict[str, dict[str, str]] = {
    "B": {"signal_col": "enter_long", "label_col": "label_B"},
    "S": {"signal_col": "enter_short", "label_col": "label_S"},
}

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 120,
    "max_depth": 4,
    "learning_rate": 0.06,
    "min_child_weight": 3,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 2.0,
}


class _FreqAIXGBAdapter(BaseEstimator, ClassifierMixin):
    """Picklable scikit-learn classifier adapter over a FreqAI XGBoostClassifier."""

    def __init__(
        self,
        freqai_model: Any = None,
        dk: Any = None,
        feature_cols: list[str] | None = None,
    ) -> None:
        self.freqai_model = freqai_model
        self.dk = dk
        self.feature_cols = list(feature_cols or [])
        self.classes_ = np.array([0, 1], dtype=np.int64)

    def __getstate__(self) -> dict[str, Any]:
        # IFreqaiModel.__getstate__ returns {}; persist FreqAI artifacts via FreqaiDataDrawer.
        return {
            "feature_cols": list(self.feature_cols),
            "classes_": self.classes_,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.feature_cols = list(state.get("feature_cols", []))
        self.classes_ = np.asarray(state.get("classes_", [0, 1]), dtype=np.int64)
        self.freqai_model = None
        self.dk = None

    def fit(self, X: Any, y: Any = None) -> "_FreqAIXGBAdapter":
        return self

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.freqai_model is None or self.dk is None:
            raise RuntimeError("FreqAI model and DataKitchen must be attached before inference.")
        if isinstance(X, pd.DataFrame):
            df_in = X[self.feature_cols].copy()
        else:
            df_in = pd.DataFrame(np.asarray(X, dtype=np.float64), columns=self.feature_cols)
        pred_df, _ = self.freqai_model.predict(df_in, self.dk)
        if "1" in pred_df.columns:
            p1 = pred_df["1"].to_numpy(dtype=np.float64)
        elif 1 in pred_df.columns:
            p1 = pred_df[1].to_numpy(dtype=np.float64)
        else:
            raise ValueError(f"Positive class probability missing in FreqAI output: {list(pred_df.columns)}")
        p1 = np.clip(np.nan_to_num(p1, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])


def _freqai_pair(symbol: str) -> str:
    """Normalize symbol into FreqAI's expected 'BASE/QUOTE' format."""
    if "/" in symbol:
        parts = symbol.split("/", 1)
        return f"{parts[0]}/{parts[1]}"
    for sep in ("-", "_"):
        if sep in symbol:
            parts = symbol.split(sep, 1)
            return f"{parts[0]}/{parts[1]}"
    if symbol.endswith("USDT") and len(symbol) > 4:
        return f"{symbol[:-4]}/USDT"
    return f"{symbol}/USDT"


def _build_freqai_config(
    user_data_dir: Path,
    pair: str,
    identifier: str,
    threads: int,
    xgb_params: dict[str, Any],
) -> dict[str, Any]:
    """Build CPU-only FreqAI configuration for XGBoostClassifier."""
    worker_threads = max(1, int(threads))
    training_params = {
        "n_estimators": int(xgb_params["n_estimators"]),
        "max_depth": int(xgb_params["max_depth"]),
        "learning_rate": float(xgb_params["learning_rate"]),
        "min_child_weight": int(xgb_params["min_child_weight"]),
        "subsample": float(xgb_params["subsample"]),
        "colsample_bytree": float(xgb_params["colsample_bytree"]),
        "reg_lambda": float(xgb_params["reg_lambda"]),
        "n_jobs": worker_threads,
        "tree_method": "hist",
        "device": "cpu",
        "random_state": 42,
        "eval_metric": "logloss",
    }
    return {
        "timeframe": "15m",
        "user_data_dir": Path(user_data_dir).resolve(),
        "exchange": {"pair_whitelist": [pair]},
        "freqai": {
            "enabled": True,
            "identifier": identifier,
            "write_metrics_to_disk": False,
            "purge_old_models": 0,
            "save_backtest_models": False,
            "activate_tensorboard": False,
            "continual_learning": False,
            "conv_width": 1,
            "fit_live_predictions_candles": 0,
            "model_save_type": "joblib",
            "data_kitchen_thread_count": worker_threads,
            "feature_parameters": {
                "include_timeframes": ["15m"],
                "include_corr_pairlist": [],
                "indicator_periods_candles": [10],
                "include_shifted_candles": 0,
                "buffer_train_data_candles": 0,
                "label_period_candles": 96,
                "DI_threshold": 0,
                "weight_factor": 0,
                "principal_component_analysis": False,
                "use_SVM_to_remove_outliers": False,
                "use_DBSCAN_to_remove_outliers": False,
                "noise_standard_deviation": 0,
                "shuffle_after_split": False,
            },
            "data_split_parameters": {
                "test_size": 0,
                "shuffle": False,
            },
            "model_training_parameters": training_params,
        },
    }


def _feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric %-prefixed FreqAI feature column names in deterministic order."""
    cols: list[str] = []
    for col in df.columns:
        if isinstance(col, str) and col.startswith("%") and not col.startswith("%%"):
            if pd.api.types.is_numeric_dtype(df[col]):
                cols.append(col)
    return cols


def _extract_candidates(
    df: pd.DataFrame,
    side: str,
    feature_cols: list[str],
    *,
    require_labels: bool,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Extract candidate rows and a boolean positional mask into df."""
    cfg = SIDE_CONFIG[side]
    signal_col = cfg["signal_col"]
    label_col = cfg["label_col"]

    if df.empty or signal_col not in df.columns:
        return df.iloc[0:0].copy(), np.zeros(len(df), dtype=bool)

    mask = df[signal_col].eq(1)
    if require_labels:
        if label_col not in df.columns:
            return df.iloc[0:0].copy(), np.zeros(len(df), dtype=bool)
        mask &= df[label_col].notna()

    cand = df.loc[mask].copy()
    if cand.empty or not feature_cols:
        return cand.iloc[0:0].copy(), np.zeros(len(df), dtype=bool)

    feat_block = cand[feature_cols].astype(np.float64).replace([np.inf, -np.inf], np.nan)
    cand[feature_cols] = feat_block

    if require_labels:
        cand = cand.loc[feat_block.notna().all(axis=1)]

    pos_mask = np.zeros(len(df), dtype=bool)
    if not cand.empty:
        positions = df.index.get_indexer(cand.index)
        pos_mask[positions[positions >= 0]] = True
    return cand, pos_mask


def _score_candidates_with_bundle(
    df: pd.DataFrame,
    side: str,
    bundle: dict[str, Any] | None,
) -> np.ndarray:
    """Compute calibrated probabilities for candidate rows of one side; NaN elsewhere."""
    probs = np.full(len(df), np.nan, dtype=np.float64)
    if bundle is None or df.empty:
        return probs

    feature_cols: list[str] = bundle["feature_cols"]
    if not all(col in df.columns for col in feature_cols):
        return probs

    cand, pos_mask = _extract_candidates(df, side, feature_cols, require_labels=False)
    if cand.empty:
        return probs

    X = cand[feature_cols].to_numpy(dtype=np.float64)
    calibrator: CalibratedClassifierCV = bundle["calibrator"]
    raw = calibrator.predict_proba(X)
    classes = list(calibrator.classes_)
    pos_idx = classes.index(1) if 1 in classes else -1
    p1 = np.clip(np.asarray(raw[:, pos_idx], dtype=np.float64), 0.0, 1.0)
    probs[pos_mask] = p1
    return probs


def _fit_and_calibrate_side(
    fit_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    *,
    side: str,
    pair: str,
    feature_cols: list[str],
    xgb_params: dict[str, Any],
    threads: int,
    work_dir: Path,
    save_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Fit FreqAI XGBoostClassifier on fit_df and sigmoid-calibrate on separate cal_df."""
    label_col = SIDE_CONFIG[side]["label_col"]
    fit_cand, _ = _extract_candidates(fit_df, side, feature_cols, require_labels=True)
    cal_cand, _ = _extract_candidates(cal_df, side, feature_cols, require_labels=True)

    n_fit = int(len(fit_cand))
    pos_fit = int((fit_cand[label_col] >= 0.5).sum()) if n_fit else 0
    neg_fit = n_fit - pos_fit

    n_cal = int(len(cal_cand))
    pos_cal = int((cal_cand[label_col] >= 0.5).sum()) if n_cal else 0
    neg_cal = n_cal - pos_cal

    base_info: dict[str, Any] = {
        "status": "insufficient",
        "reason": "",
        "fit_samples": n_fit,
        "fit_positives": pos_fit,
        "calibration_samples": n_cal,
        "calibration_positives": pos_cal,
        "brier_raw": None,
        "brier_calibrated": None,
    }

    if not feature_cols:
        base_info["reason"] = f"No numeric %-prefixed FreqAI features available for side {side}."
        return None, base_info

    if n_fit < MIN_FIT_SAMPLES or pos_fit < MIN_CLASS_SAMPLES_FIT or neg_fit < MIN_CLASS_SAMPLES_FIT:
        base_info["reason"] = (
            f"Insufficient {side} fit samples (total={n_fit}, pos={pos_fit}, neg={neg_fit}; "
            f"required total>={MIN_FIT_SAMPLES}, each_class>={MIN_CLASS_SAMPLES_FIT})."
        )
        return None, base_info

    if n_cal < MIN_CAL_SAMPLES or pos_cal < MIN_CLASS_SAMPLES_CAL or neg_cal < MIN_CLASS_SAMPLES_CAL:
        base_info["reason"] = (
            f"Insufficient {side} calibration samples (total={n_cal}, pos={pos_cal}, neg={neg_cal}; "
            f"required total>={MIN_CAL_SAMPLES}, each_class>={MIN_CLASS_SAMPLES_CAL})."
        )
        return None, base_info

    fit_input = pd.DataFrame({"date": fit_cand["date"].reset_index(drop=True)})
    for col in feature_cols:
        fit_input[col] = fit_cand[col].to_numpy(dtype=np.float64)
    fit_input["&-target"] = pd.Series(
        np.where(fit_cand[label_col].to_numpy(dtype=np.float64) >= 0.5, "1", "0"),
        dtype=object,
    )

    user_data_dir = save_dir / "freqai" if save_dir is not None else work_dir / f"freqai_{side}"
    user_data_dir.mkdir(parents=True, exist_ok=True)
    identifier = f"side_{side}"
    config = _build_freqai_config(user_data_dir, pair, identifier, threads, xgb_params)

    timestamp_id = int(fit_cand["date"].iloc[-1].timestamp())
    freqai_model = XGBoostClassifier(config)
    freqai_model.live = True
    dk = FreqaiDataKitchen(config, live=True, pair=pair)
    dk.set_paths(pair, timestamp_id)
    dk.set_new_model_names(pair, timestamp_id)
    dk.find_features(fit_input)
    dk.find_labels(fit_input)
    dk.get_unique_classes_from_labels(fit_input)

    try:
        xgb_model = freqai_model.train(fit_input, pair, dk)
    except Exception as exc:
        base_info["reason"] = f"FreqAI XGBoostClassifier training failed for {side}: {exc}"
        return None, base_info

    freqai_model.model = xgb_model
    adapter = _FreqAIXGBAdapter(freqai_model=freqai_model, dk=dk, feature_cols=feature_cols)

    X_cal = cal_cand[feature_cols].to_numpy(dtype=np.float64)
    y_cal = (cal_cand[label_col].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)

    raw_cal_prob = adapter.predict_proba(X_cal)[:, 1]
    brier_raw = compute_brier(y_cal.astype(np.float64), raw_cal_prob)

    n_cv = max(2, min(5, pos_cal, neg_cal))
    calibrator = CalibratedClassifierCV(
        FrozenEstimator(adapter),
        method="sigmoid",
        cv=n_cv,
    )
    calibrator.fit(X_cal, y_cal)

    cal_prob = np.clip(calibrator.predict_proba(X_cal)[:, 1], 0.0, 1.0)
    brier_cal = compute_brier(y_cal.astype(np.float64), cal_prob)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        freqai_model.dd.set_pair_dict_info({"pair": pair})
        freqai_model.dd.pair_dict[pair]["trained_timestamp"] = timestamp_id
        freqai_model.dd.save_data(xgb_model, pair, dk)
        bundle_payload = {
            "calibrator": calibrator,
            "feature_cols": list(feature_cols),
            "pair": pair,
            "side": side,
            "identifier": identifier,
            "model_filename": dk.model_filename,
            "sub_dir": dk.data_path.name,
            "xgb_params": dict(xgb_params),
        }
        tmp_path = save_dir / "calibrator.joblib.tmp"
        joblib.dump(bundle_payload, tmp_path)
        os.replace(tmp_path, save_dir / "calibrator.joblib")

    bundle = {
        "calibrator": calibrator,
        "feature_cols": list(feature_cols),
        "freqai_model": freqai_model,
        "dk": dk,
    }
    base_info.update(
        {
            "status": "trained",
            "reason": "",
            "brier_raw": brier_raw,
            "brier_calibrated": brier_cal,
        }
    )
    return bundle, base_info


def _evaluate_rolling_side_on_folds(
    analyzed_research: pd.DataFrame,
    folds: list[dict[str, Any]],
    *,
    side: str,
    window_name: str,
    pair: str,
    feature_cols: list[str],
    xgb_params: dict[str, Any],
    threads: int,
    research_start: pd.Timestamp,
) -> dict[str, Any]:
    """Run chronological rolling validation for one side across given folds."""
    scored_slices: list[pd.DataFrame] = []
    fold_records: list[dict[str, Any]] = []
    all_val_y: list[np.ndarray] = []
    all_val_p: list[np.ndarray] = []
    label_col = SIDE_CONFIG[side]["label_col"]
    signal_col = SIDE_CONFIG[side]["signal_col"]

    with tempfile.TemporaryDirectory(prefix="btc_select_fold_") as tmp_root:
        tmp_dir = Path(tmp_root)
        for fold in folds:
            val_start = fold["val_start"]
            val_end = fold["val_end"]
            train_start, cal_start, _ = window_train_bounds(research_start, val_start, window_name)

            fit_raw = analyzed_research.loc[
                (analyzed_research["date"] >= train_start) & (analyzed_research["date"] < cal_start)
            ].reset_index(drop=True)
            cal_raw = analyzed_research.loc[
                (analyzed_research["date"] >= cal_start) & (analyzed_research["date"] < val_start)
            ].reset_index(drop=True)
            val_raw = analyzed_research.loc[
                (analyzed_research["date"] >= val_start) & (analyzed_research["date"] < val_end)
            ].reset_index(drop=True)

            # Label each bounded slice separately so 24h future outcomes purge at every boundary.
            fit_labeled = with_labels(fit_raw)
            cal_labeled = with_labels(cal_raw)
            val_labeled = with_labels(val_raw)

            bundle, fit_info = _fit_and_calibrate_side(
                fit_labeled,
                cal_labeled,
                side=side,
                pair=pair,
                feature_cols=feature_cols,
                xgb_params=xgb_params,
                threads=threads,
                work_dir=tmp_dir / f"fold_{fold['fold_index']}",
                save_dir=None,
            )

            val_probs = _score_candidates_with_bundle(val_labeled, side, bundle)
            val_scored = val_labeled.copy()
            val_scored["prob_B"] = val_probs if side == "B" else np.nan
            val_scored["prob_S"] = val_probs if side == "S" else np.nan

            fold_eval = evaluate(val_scored)[side]
            scored_slices.append(
                val_scored[
                    ["date", "trend", "enter_long", "enter_short", "prob_B", "prob_S", "label_B", "label_S"]
                ]
            )

            val_cand_mask = val_scored[signal_col].eq(1) & val_scored[label_col].notna()
            val_cand_count = int(val_scored[signal_col].eq(1).sum())
            val_labeled_cand = int(val_cand_mask.sum())
            if bundle is not None and val_labeled_cand > 0:
                y_sub = val_scored.loc[val_cand_mask, label_col].to_numpy(dtype=np.float64)
                p_sub = val_scored.loc[val_cand_mask, "prob_" + side].to_numpy(dtype=np.float64)
                finite = np.isfinite(y_sub) & np.isfinite(p_sub)
                if np.any(finite):
                    all_val_y.append(y_sub[finite])
                    all_val_p.append(p_sub[finite])

            fold_records.append(
                {
                    "fold_index": fold["fold_index"],
                    "train_start": train_start,
                    "train_end": val_start,
                    "fit_start": train_start,
                    "fit_end": cal_start,
                    "cal_start": cal_start,
                    "cal_end": val_start,
                    "val_start": val_start,
                    "val_end": val_end,
                    "window": window_name,
                    "status": fit_info["status"],
                    "reason": fit_info["reason"],
                    "fit_samples": fit_info["fit_samples"],
                    "cal_samples": fit_info["calibration_samples"],
                    "val_candidates": val_cand_count,
                    "val_labeled_candidates": val_labeled_cand,
                    "metrics": fold_eval,
                }
            )

    agg_metrics = merge_and_evaluate(scored_slices, evaluate)[side]
    brier = compute_brier(np.concatenate(all_val_y), np.concatenate(all_val_p)) if all_val_y else None
    return {
        "metrics": agg_metrics,
        "brier": brier,
        "fold_records": fold_records,
    }


def _suggest_xgb_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample conservative CPU XGBoost hyperparameters for an Optuna trial."""
    return {
        "n_estimators": trial.suggest_int("xgb__n_estimators", 60, 180, step=30),
        "max_depth": trial.suggest_int("xgb__max_depth", 3, 6),
        "learning_rate": trial.suggest_float("xgb__learning_rate", 0.03, 0.15, log=True),
        "min_child_weight": trial.suggest_int("xgb__min_child_weight", 1, 8),
        "subsample": trial.suggest_float("xgb__subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("xgb__colsample_bytree", 0.7, 1.0),
        "reg_lambda": trial.suggest_float("xgb__reg_lambda", 1.0, 5.0),
    }


def _run_rolling_pair(
    analyzed_research: pd.DataFrame,
    folds: list[dict[str, Any]],
    *,
    window_b: str,
    window_s: str,
    pair: str,
    xgb_b: dict[str, Any],
    xgb_s: dict[str, Any],
    threads: int,
    research_start: pd.Timestamp,
) -> dict[str, Any]:
    """Evaluate both B and S independently across the same folds."""
    feature_cols = _feature_columns(analyzed_research)
    res_b = _evaluate_rolling_side_on_folds(
        analyzed_research,
        folds,
        side="B",
        window_name=window_b,
        pair=pair,
        feature_cols=feature_cols,
        xgb_params=xgb_b,
        threads=threads,
        research_start=research_start,
    )
    res_s = _evaluate_rolling_side_on_folds(
        analyzed_research,
        folds,
        side="S",
        window_name=window_s,
        pair=pair,
        feature_cols=feature_cols,
        xgb_params=xgb_s,
        threads=threads,
        research_start=research_start,
    )
    return {
        "metrics": {"B": res_b["metrics"], "S": res_s["metrics"]},
        "brier": {"B": res_b["brier"], "S": res_s["brier"]},
        "B": res_b,
        "S": res_s,
        "feature_cols": feature_cols,
    }


def _side_viable_in_folds(folds_records: list[dict[str, Any]]) -> bool:
    return any(rec["status"] == "trained" for rec in folds_records)


def _analyze_cached(
    cache: dict[tuple[bool, tuple[tuple[str, int], ...]], pd.DataFrame],
    frame: pd.DataFrame,
    symbol: str,
    strategy: str,
    *,
    use_czsc: bool,
    params: dict[str, int] | None,
) -> pd.DataFrame:
    """Memoize strategy.analyze calls within a single train() run by (use_czsc, params)."""
    key = (bool(use_czsc), tuple(sorted((params or {}).items())))
    if key not in cache:
        if len(cache) >= 2:
            cache.pop(next(iter(cache)))
        cache[key] = analyze(frame, symbol, strategy, use_czsc=use_czsc, params=params)
    return cache[key]


def _run_optuna_strategy_search(
    research_df: pd.DataFrame,
    optuna_folds: list[dict[str, Any]],
    *,
    symbol: str,
    pair: str,
    strategy: str,
    space: dict[str, tuple[int, int]],
    n_trials: int,
    worker_threads: int,
    research_start: pd.Timestamp,
    progress: Callable[[float, str], None] | None,
    analyze_cache: dict[tuple[bool, tuple[tuple[str, int], ...]], pd.DataFrame],
) -> tuple[dict[str, int], float | None, int]:
    """Optimize strategy param_space on rolling validation folds using Spec 5.3 objective."""
    if n_trials <= 0 or not space:
        return {}, None, 0

    _emit_progress(progress, 0.08, f"Starting Optuna tuning ({n_trials} trials)")
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    mid_params = {
        f"strategy__{name}": int((int(low) + max(int(low), int(high))) // 2)
        for name, (low, high) in space.items()
    }
    study.enqueue_trial(mid_params)
    completed = 0

    def _objective(trial: optuna.Trial) -> float:
        nonlocal completed
        sampled = {
            name: trial.suggest_int(f"strategy__{name}", int(low), max(int(low), int(high)))
            for name, (low, high) in space.items()
        }
        analyzed_trial = _analyze_cached(
            analyze_cache,
            research_df,
            symbol,
            strategy,
            use_czsc=True,
            params=sampled,
        )
        res_pair = _run_rolling_pair(
            analyzed_trial,
            optuna_folds,
            window_b="1y",
            window_s="1y",
            pair=pair,
            xgb_b=DEFAULT_XGB_PARAMS,
            xgb_s=DEFAULT_XGB_PARAMS,
            threads=worker_threads,
            research_start=research_start,
        )
        viable = tuple(
            side for side in ("B", "S") if _side_viable_in_folds(res_pair[side]["fold_records"])
        ) or ("B", "S")
        val_score = score_joint_metrics(
            res_pair["metrics"],
            active_sides=viable,
            num_folds=len(optuna_folds),
            brier_by_side=res_pair["brier"],
            tier=DEFAULT_TIER,
        )
        completed += 1
        frac = 0.08 + 0.37 * (completed / max(1, n_trials))
        _emit_progress(progress, frac, f"Optuna trial {completed}/{n_trials}")
        return val_score

    study.optimize(_objective, n_trials=n_trials, n_jobs=1)
    best_trial = study.best_trial
    best_params = {
        name: int(best_trial.params[f"strategy__{name}"])
        for name in space
        if f"strategy__{name}" in best_trial.params
    }
    return best_params, float(best_trial.value), completed


def _compare_windows(
    analyzed_on: pd.DataFrame,
    common_folds: list[dict[str, Any]],
    eligibility: dict[str, dict[str, Any]],
    *,
    pair: str,
    worker_threads: int,
    research_start: pd.Timestamp,
) -> tuple[dict[str, dict[str, Any]], dict[str, str | None]]:
    """Compare 1y, 2y, 3y, full history windows on the exact same common folds."""
    window_cmp: dict[str, dict[str, Any]] = {}
    scores_by_side: dict[str, dict[str, float]] = {"B": {}, "S": {}}

    for win_name in WINDOW_SPECS:
        elig = eligibility[win_name]
        if elig["status"] == "skipped":
            window_cmp[win_name] = {
                "status": "skipped",
                "reason": elig["reason"],
                "required_days": elig["required_days"],
                "eligible_folds": 0,
                "common_folds_evaluated": 0,
                "common_metrics": empty_metrics(),
                "calibration_brier": {"B": None, "S": None},
            }
            continue

        res_common = _run_rolling_pair(
            analyzed_on,
            common_folds,
            window_b=win_name,
            window_s=win_name,
            pair=pair,
            xgb_b=DEFAULT_XGB_PARAMS,
            xgb_s=DEFAULT_XGB_PARAMS,
            threads=worker_threads,
            research_start=research_start,
        )
        window_cmp[win_name] = {
            "status": "evaluated",
            "reason": "",
            "required_days": elig["required_days"],
            "eligible_folds": len(elig["eligible_fold_indices"]),
            "common_folds_evaluated": len(common_folds),
            "common_metrics": res_common["metrics"],
            "calibration_brier": res_common["brier"],
        }
        for side in ("B", "S"):
            if _side_viable_in_folds(res_common[side]["fold_records"]):
                scores_by_side[side][win_name] = score_side_metrics(
                    res_common["metrics"][side],
                    num_folds=len(common_folds),
                    brier=res_common["brier"][side],
                    tier=DEFAULT_TIER,
                )

    chosen_window: dict[str, str | None] = {}
    eligible_names = [w for w, info in eligibility.items() if info["status"] == "eligible"]
    for side in ("B", "S"):
        cand_scores = scores_by_side[side]
        if cand_scores:
            chosen_window[side] = max(cand_scores, key=lambda w: cand_scores[w])
        else:
            chosen_window[side] = eligible_names[0] if eligible_names else "1y"
    return window_cmp, chosen_window


def _compare_czsc(
    analyzed_on: pd.DataFrame,
    analyzed_off: pd.DataFrame,
    common_folds: list[dict[str, Any]],
    chosen_window: dict[str, str | None],
    *,
    pair: str,
    worker_threads: int,
    research_start: pd.Timestamp,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Compare CZSC on vs off across the exact same common rolling folds."""
    czsc_cmp: dict[str, dict[str, Any]] = {}
    czsc_scores: dict[str, float] = {}
    win_b = chosen_window["B"] or "1y"
    win_s = chosen_window["S"] or "1y"

    for key, use_flag, df_analyzed in (("on", True, analyzed_on), ("off", False, analyzed_off)):
        res = _run_rolling_pair(
            df_analyzed,
            common_folds,
            window_b=win_b,
            window_s=win_s,
            pair=pair,
            xgb_b=DEFAULT_XGB_PARAMS,
            xgb_s=DEFAULT_XGB_PARAMS,
            threads=worker_threads,
            research_start=research_start,
        )
        viable = tuple(s for s in ("B", "S") if _side_viable_in_folds(res[s]["fold_records"])) or ("B", "S")
        czsc_scores[key] = score_joint_metrics(
            res["metrics"],
            active_sides=viable,
            num_folds=len(common_folds),
            brier_by_side=res["brier"],
            tier=DEFAULT_TIER,
        )
        czsc_cmp[key] = {
            "status": "evaluated",
            "use_czsc": use_flag,
            "folds_evaluated": len(common_folds),
            "metrics": res["metrics"],
            "candidates": {
                "B": int(df_analyzed["enter_long"].eq(1).sum()),
                "S": int(df_analyzed["enter_short"].eq(1).sum()),
            },
            "alerts_70": {
                "B": int(res["metrics"]["B"][DEFAULT_TIER]["total"]),
                "S": int(res["metrics"]["S"][DEFAULT_TIER]["total"]),
            },
            "calibration_brier": res["brier"],
            "feature_count": len(_feature_columns(df_analyzed)),
        }

    chosen_use_czsc = czsc_scores["on"] >= czsc_scores["off"] - 1e-6
    return czsc_cmp, chosen_use_czsc


def _refine_xgb_per_side(
    analyzed_research: pd.DataFrame,
    folds: list[dict[str, Any]],
    eligibility: dict[str, dict[str, Any]],
    chosen_window: dict[str, str | None],
    *,
    pair: str,
    feature_cols: list[str],
    n_trials: int,
    has_strategy_space: bool,
    worker_threads: int,
    research_start: pd.Timestamp,
    progress: Callable[[float, str], None] | None,
) -> dict[str, dict[str, Any]]:
    """Run independent per-side Optuna XGBoost hyperparameter refinement."""
    xgb_by_side: dict[str, dict[str, Any]] = {
        "B": dict(DEFAULT_XGB_PARAMS),
        "S": dict(DEFAULT_XGB_PARAMS),
    }
    if not (n_trials >= 2 or (n_trials >= 1 and not has_strategy_space)):
        return xgb_by_side

    side_trials = max(1, min(n_trials, 5))
    for idx_side, side in enumerate(("B", "S")):
        _emit_progress(progress, 0.72 + 0.04 * idx_side, f"Refining XGBoost params for side {side}")
        win_side = chosen_window[side] or "1y"
        elig_ids = set(eligibility[win_side]["eligible_fold_indices"])
        eval_folds = [f for f in folds if f["fold_index"] in elig_ids][-4:]
        if not eval_folds:
            continue

        side_study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=100 + idx_side),
        )
        side_study.enqueue_trial({f"xgb__{k}": v for k, v in DEFAULT_XGB_PARAMS.items()})

        def _side_objective(
            trial: optuna.Trial,
            s: str = side,
            f_list: list[dict[str, Any]] = eval_folds,
            w: str = win_side,
        ) -> float:
            cand_xgb = _suggest_xgb_params(trial)
            res_s = _evaluate_rolling_side_on_folds(
                analyzed_research,
                f_list,
                side=s,
                window_name=w,
                pair=pair,
                feature_cols=feature_cols,
                xgb_params=cand_xgb,
                threads=worker_threads,
                research_start=research_start,
            )
            if not _side_viable_in_folds(res_s["fold_records"]):
                return -500.0
            return score_side_metrics(
                res_s["metrics"],
                num_folds=len(f_list),
                brier=res_s["brier"],
                tier=DEFAULT_TIER,
            )

        side_study.optimize(_side_objective, n_trials=side_trials, n_jobs=1)
        if side_study.best_value > -500.0:
            bp = side_study.best_params
            xgb_by_side[side] = {
                "n_estimators": int(bp["xgb__n_estimators"]),
                "max_depth": int(bp["xgb__max_depth"]),
                "learning_rate": float(bp["xgb__learning_rate"]),
                "min_child_weight": int(bp["xgb__min_child_weight"]),
                "subsample": float(bp["xgb__subsample"]),
                "colsample_bytree": float(bp["xgb__colsample_bytree"]),
                "reg_lambda": float(bp["xgb__reg_lambda"]),
            }
    return xgb_by_side


def _collect_rolling_folds(
    analyzed_research: pd.DataFrame,
    folds: list[dict[str, Any]],
    common_fold_ids: list[int],
    eligibility: dict[str, dict[str, Any]],
    chosen_window: dict[str, str | None],
    xgb_by_side: dict[str, dict[str, Any]],
    *,
    pair: str,
    feature_cols: list[str],
    chosen_use_czsc: bool,
    best_params: dict[str, int],
    worker_threads: int,
    research_start: pd.Timestamp,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect full chronological fold records and aggregated rolling metrics."""
    rolling_by_side: dict[str, dict[str, Any]] = {}
    for side in ("B", "S"):
        w_side = chosen_window[side] or "1y"
        elig_ids = set(eligibility[w_side]["eligible_fold_indices"])
        side_folds = [f for f in folds if f["fold_index"] in elig_ids]
        rolling_by_side[side] = _evaluate_rolling_side_on_folds(
            analyzed_research,
            side_folds,
            side=side,
            window_name=w_side,
            pair=pair,
            feature_cols=feature_cols,
            xgb_params=xgb_by_side[side],
            threads=worker_threads,
            research_start=research_start,
        )

    fold_map: dict[int, dict[str, Any]] = {
        f["fold_index"]: {
            "fold_index": f["fold_index"],
            "val_start": f["val_start"],
            "val_end": f["val_end"],
            "is_common_fold": f["fold_index"] in common_fold_ids,
            "use_czsc": chosen_use_czsc,
            "params": best_params,
            "purge_hours": 24,
            "sides": {},
        }
        for f in folds
    }
    for side in ("B", "S"):
        for rec in rolling_by_side[side]["fold_records"]:
            fold_map[rec["fold_index"]]["sides"][side] = rec

    ordered_folds = [fold_map[idx] for idx in sorted(fold_map)]
    rolling_metrics = {"B": rolling_by_side["B"]["metrics"], "S": rolling_by_side["S"]["metrics"]}
    return ordered_folds, rolling_metrics


def _fit_final_models(
    analyzed_research: pd.DataFrame,
    chosen_window: dict[str, str | None],
    xgb_by_side: dict[str, dict[str, Any]],
    *,
    pair: str,
    feature_cols: list[str],
    output_dir: Path,
    research_start: pd.Timestamp,
    sealed_start: pd.Timestamp,
    worker_threads: int,
) -> tuple[dict[str, dict[str, Any] | None], dict[str, dict[str, Any]]]:
    """Fit and calibrate final per-side models strictly on pre-sealed research history."""
    final_bundles: dict[str, dict[str, Any] | None] = {}
    sides_info: dict[str, dict[str, Any]] = {}

    for side in ("B", "S"):
        w_side = chosen_window[side] or "1y"
        train_start, cal_start, _ = window_train_bounds(research_start, sealed_start, w_side)
        fit_raw = analyzed_research.loc[
            (analyzed_research["date"] >= train_start) & (analyzed_research["date"] < cal_start)
        ].reset_index(drop=True)
        cal_raw = analyzed_research.loc[
            (analyzed_research["date"] >= cal_start) & (analyzed_research["date"] < sealed_start)
        ].reset_index(drop=True)

        fit_labeled = with_labels(fit_raw)
        cal_labeled = with_labels(cal_raw)
        side_dir = output_dir / f"side_{side}"

        with tempfile.TemporaryDirectory(prefix=f"btc_select_tmp_{side}_") as tmp_dir:
            bundle, fit_info = _fit_and_calibrate_side(
                fit_labeled,
                cal_labeled,
                side=side,
                pair=pair,
                feature_cols=feature_cols,
                xgb_params=xgb_by_side[side],
                threads=worker_threads,
                work_dir=Path(tmp_dir),
                save_dir=side_dir,
            )

        final_bundles[side] = bundle
        sides_info[side] = {
            "status": fit_info["status"],
            "reason": fit_info["reason"],
            "available_range": [train_start, sealed_start],
            "fit_range": [train_start, cal_start],
            "cal_range": [cal_start, sealed_start],
            "fit_samples": fit_info["fit_samples"],
            "fit_positives": fit_info["fit_positives"],
            "calibration_samples": fit_info["calibration_samples"],
            "calibration_positives": fit_info["calibration_positives"],
            "sealed_candidates": 0,
            "sealed_labeled_candidates": 0,
            "chosen_window": w_side,
            "feature_count": len(feature_cols),
            "features": list(feature_cols),
            "model_file": f"side_{side}/calibrator.joblib" if bundle is not None else None,
            "calibration": {
                "method": "sigmoid",
                "brier_raw": fit_info["brier_raw"],
                "brier_calibrated": fit_info["brier_calibrated"],
            },
        }
    return final_bundles, sides_info


def _evaluate_sealed_holdout(
    clean_frame: pd.DataFrame,
    final_bundles: dict[str, dict[str, Any] | None],
    sides_info: dict[str, dict[str, Any]],
    *,
    symbol: str,
    strategy: str,
    chosen_use_czsc: bool,
    params_arg: dict[str, int] | None,
    sealed_start: pd.Timestamp,
) -> dict[str, Any]:
    """Evaluate frozen candidate models once on the untouched 1-year sealed test set."""
    full_analyzed = analyze(clean_frame, symbol, strategy, use_czsc=chosen_use_czsc, params=params_arg)
    sealed_analyzed = full_analyzed.loc[full_analyzed["date"] >= sealed_start].reset_index(drop=True)
    sealed_labeled = with_labels(sealed_analyzed)
    sealed_scored = sealed_labeled.copy()

    for side in ("B", "S"):
        sealed_scored["prob_" + side] = _score_candidates_with_bundle(
            sealed_labeled, side, final_bundles[side]
        )
        sig_col = SIDE_CONFIG[side]["signal_col"]
        lbl_col = SIDE_CONFIG[side]["label_col"]
        sides_info[side]["sealed_candidates"] = int(sealed_scored[sig_col].eq(1).sum())
        sides_info[side]["sealed_labeled_candidates"] = int(
            (sealed_scored[sig_col].eq(1) & sealed_scored[lbl_col].notna()).sum()
        )

    return evaluate(sealed_scored)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically with strict NaN rejection."""
    text = json.dumps(to_json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _runtime_versions() -> dict[str, str]:
    """Capture locked dependency versions recorded in model artifacts and reports."""
    try:
        import czsc

        czsc_ver = getattr(czsc, "__version__", "unknown")
    except Exception:
        czsc_ver = "unknown"
    return {
        "freqtrade": str(FREQTRADE_VERSION),
        "xgboost": str(xgboost.__version__),
        "sklearn": str(sklearn.__version__),
        "optuna": str(optuna.__version__),
        "czsc": str(czsc_ver),
        "pandas": str(pd.__version__),
    }


def _emit_progress(progress: Callable[[float, str], None] | None, pct: float, message: str) -> None:
    if progress is not None:
        progress(float(max(0.0, min(1.0, pct))), message)


def _insufficient_report(
    *,
    symbol: str,
    strategy: str,
    output: Path,
    split: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    """Persist and return an honest empty report when history is insufficient."""
    metrics = empty_metrics()
    sides_info = {
        side: {
            "status": "insufficient",
            "reason": reason,
            "available_range": [split["data_start"], split["data_end"]],
            "fit_samples": 0,
            "fit_positives": 0,
            "calibration_samples": 0,
            "calibration_positives": 0,
            "sealed_candidates": 0,
            "sealed_labeled_candidates": 0,
            "chosen_window": None,
            "feature_count": 0,
            "features": [],
            "model_file": None,
            "calibration": {"method": "sigmoid", "brier_raw": None, "brier_calibrated": None},
        }
        for side in ("B", "S")
    }
    window_cmp = {
        w: {
            "status": "skipped",
            "reason": reason,
            "required_days": int(span.days) if span is not None else 365,
            "eligible_folds": 0,
            "common_folds_evaluated": 0,
            "common_metrics": empty_metrics(),
            "calibration_brier": {"B": None, "S": None},
        }
        for w, span in WINDOW_SPECS.items()
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": LABEL_VERSION,
        "symbol": symbol,
        "strategy": strategy,
        "use_czsc": True,
        "params": {},
        "sides": sides_info,
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": LABEL_VERSION,
        "versions": _runtime_versions(),
        "symbol": symbol,
        "strategy": strategy,
        "use_czsc": True,
        "params": {},
        "metrics": metrics,
        "details": reason,
        "data_range": {
            "start": split["data_start"],
            "end": split["data_end"],
            "total_bars": int(len(split["research"]) + len(split["sealed"])),
            "research_start": split["research_start"],
            "research_end": split["research_end"],
            "research_bars": int(len(split["research"])),
            "sealed_start": split["sealed_start"],
            "sealed_end": split["sealed_end"],
            "sealed_bars": int(len(split["sealed"])),
            "purge_hours": 24,
        },
        "selection": {
            "chosen_use_czsc": True,
            "chosen_window": {"B": None, "S": None},
            "best_params": {},
            "xgb_params": {"B": dict(DEFAULT_XGB_PARAMS), "S": dict(DEFAULT_XGB_PARAMS)},
            "optuna_trials_requested": 0,
            "optuna_trials_completed": 0,
            "optuna_best_value": None,
        },
        "sides": sides_info,
        "folds": [],
        "rolling_validation": {
            "total_folds": 0,
            "common_fold_indices": [],
            "metrics": empty_metrics(),
            "window_comparison": window_cmp,
            "czsc_comparison": {
                "on": {
                    "status": "skipped",
                    "reason": reason,
                    "use_czsc": True,
                    "folds_evaluated": 0,
                    "metrics": empty_metrics(),
                },
                "off": {
                    "status": "skipped",
                    "reason": reason,
                    "use_czsc": False,
                    "folds_evaluated": 0,
                    "metrics": empty_metrics(),
                },
            },
        },
        "sealed_test": {
            "status": "skipped",
            "reason": reason,
            "start": split["sealed_start"],
            "end": split["sealed_end"],
            "bars": int(len(split["sealed"])),
            "candidates": {"B": 0, "S": 0},
            "labeled_candidates": {"B": 0, "S": 0},
            "metrics": metrics,
        },
    }
    _atomic_write_json(output / MANIFEST_FILENAME, manifest)
    _atomic_write_json(output / REPORT_FILENAME, report)
    return to_json_safe(report)


def _build_details_summary(
    *,
    symbol: str,
    chosen_use_czsc: bool,
    chosen_window: dict[str, str | None],
    sides_info: dict[str, dict[str, Any]],
    sealed_metrics: dict[str, dict[str, dict[str, Any]]],
    window_cmp: dict[str, dict[str, Any]],
) -> str:
    skipped_wins = [w for w, info in window_cmp.items() if info["status"] == "skipped"]
    win_desc = f"B={chosen_window['B'] or 'none'}, S={chosen_window['S'] or 'none'}"
    if skipped_wins:
        win_desc += f" (skipped: {','.join(skipped_wins)})"

    side_parts: list[str] = []
    for side in ("B", "S"):
        info = sides_info[side]
        m70 = sealed_metrics[side][DEFAULT_TIER]
        if info["status"] != "trained":
            side_parts.append(f"{side}: insufficient ({info['reason']})")
        else:
            status_tag = "PASS" if m70["passed"] else "FAIL"
            side_parts.append(
                f"{side}: {m70['hits']}/{m70['total']} ({m70['rate'] * 100:.1f}%, "
                f"CI [{m70['low'] * 100:.1f}%, {m70['high'] * 100:.1f}%], {status_tag})"
            )

    return (
        f"{symbol} | czsc={'on' if chosen_use_czsc else 'off'} | windows={win_desc} | "
        f"sealed 70%: " + "; ".join(side_parts)
    )


def train(
    frame: pd.DataFrame,
    symbol: str,
    strategy: str,
    output: Path,
    trials: int,
    threads: int,
    progress: Callable[[float, str], None],
) -> dict[str, Any]:
    """Run rolling validation, Optuna tuning, CZSC/window comparison, and final 1y sealed test."""
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    pair = _freqai_pair(symbol)
    worker_threads = max(1, int(threads))
    n_trials = max(0, int(trials))

    _emit_progress(progress, 0.02, "Normalizing OHLCV and reserving past 1-year sealed set")
    clean_frame = normalize_ohlcv_frame(frame)
    split = split_research_and_sealed(clean_frame, sealed_span=ONE_YEAR)

    research_df: pd.DataFrame = split["research"]
    sealed_df: pd.DataFrame = split["sealed"]
    research_start = split["research_start"]
    sealed_start = split["sealed_start"]

    folds = (
        build_rolling_folds(research_start, sealed_start, min_train=ONE_YEAR, val_span=THREE_MONTHS)
        if not research_df.empty and not sealed_df.empty
        else []
    )

    if clean_frame.empty or research_df.empty or sealed_df.empty or not folds:
        avail_days = (
            (clean_frame["date"].iloc[-1] - clean_frame["date"].iloc[0]).total_seconds() / 86400.0
            if not clean_frame.empty
            else 0.0
        )
        req_days = float((ONE_YEAR + ONE_YEAR + THREE_MONTHS).days)
        missing_days = max(0.0, req_days - avail_days)
        reason = (
            f"Insufficient history for rolling validation (min 1y train + 3mo val) plus 1y sealed test: "
            f"available {avail_days:.1f}d ({len(clean_frame)} bars) < required {req_days:.0f}d "
            f"(missing ~{missing_days:.1f}d / {int(round(missing_days * 96))} 15m bars)."
        )
        report = _insufficient_report(
            symbol=symbol, strategy=strategy, output=output_dir, split=split, reason=reason
        )
        _emit_progress(progress, 1.0, reason)
        return report

    eligibility, common_fold_ids = summarize_window_eligibility(folds, research_start, sealed_start)
    common_folds = [f for f in folds if f["fold_index"] in common_fold_ids]
    optuna_folds = common_folds if len(common_folds) >= 2 else folds[-min(4, len(folds)) :]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space = param_space(strategy)
    analyze_cache: dict[tuple[bool, tuple[tuple[str, int], ...]], pd.DataFrame] = {}
    best_params, optuna_best_value, completed_trials = _run_optuna_strategy_search(
        research_df,
        optuna_folds,
        symbol=symbol,
        pair=pair,
        strategy=strategy,
        space=space,
        n_trials=n_trials,
        worker_threads=worker_threads,
        research_start=research_start,
        progress=progress,
        analyze_cache=analyze_cache,
    )

    _emit_progress(progress, 0.50, "Comparing 1y/2y/3y/full history windows on common folds")
    params_arg = best_params if best_params else None
    analyzed_on = _analyze_cached(
        analyze_cache, research_df, symbol, strategy, use_czsc=True, params=params_arg
    )
    analyzed_off = _analyze_cached(
        analyze_cache, research_df, symbol, strategy, use_czsc=False, params=params_arg
    )

    window_cmp, chosen_window = _compare_windows(
        analyzed_on,
        common_folds,
        eligibility,
        pair=pair,
        worker_threads=worker_threads,
        research_start=research_start,
    )

    _emit_progress(progress, 0.65, "Comparing CZSC on/off on common rolling folds")
    czsc_cmp, chosen_use_czsc = _compare_czsc(
        analyzed_on,
        analyzed_off,
        common_folds,
        chosen_window,
        pair=pair,
        worker_threads=worker_threads,
        research_start=research_start,
    )

    chosen_research_analyzed = analyzed_on if chosen_use_czsc else analyzed_off
    chosen_feature_cols = _feature_columns(chosen_research_analyzed)

    xgb_by_side = _refine_xgb_per_side(
        chosen_research_analyzed,
        folds,
        eligibility,
        chosen_window,
        pair=pair,
        feature_cols=chosen_feature_cols,
        n_trials=n_trials,
        has_strategy_space=bool(space),
        worker_threads=worker_threads,
        research_start=research_start,
        progress=progress,
    )

    _emit_progress(progress, 0.80, "Collecting full rolling fold metrics")
    ordered_folds, rolling_metrics = _collect_rolling_folds(
        chosen_research_analyzed,
        folds,
        common_fold_ids,
        eligibility,
        chosen_window,
        xgb_by_side,
        pair=pair,
        feature_cols=chosen_feature_cols,
        chosen_use_czsc=chosen_use_czsc,
        best_params=best_params,
        worker_threads=worker_threads,
        research_start=research_start,
    )

    _emit_progress(progress, 0.86, "Fitting final calibrated models on pre-sealed research history")
    final_bundles, sides_info = _fit_final_models(
        chosen_research_analyzed,
        chosen_window,
        xgb_by_side,
        pair=pair,
        feature_cols=chosen_feature_cols,
        output_dir=output_dir,
        research_start=research_start,
        sealed_start=sealed_start,
        worker_threads=worker_threads,
    )

    _emit_progress(progress, 0.93, "Evaluating frozen models on untouched 1-year sealed holdout")
    sealed_metrics = _evaluate_sealed_holdout(
        clean_frame,
        final_bundles,
        sides_info,
        symbol=symbol,
        strategy=strategy,
        chosen_use_czsc=chosen_use_czsc,
        params_arg=params_arg,
        sealed_start=sealed_start,
    )

    details = _build_details_summary(
        symbol=symbol,
        chosen_use_czsc=chosen_use_czsc,
        chosen_window=chosen_window,
        sides_info=sides_info,
        sealed_metrics=sealed_metrics,
        window_cmp=window_cmp,
    )

    versions = _runtime_versions()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output_dir.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": LABEL_VERSION,
        "versions": versions,
        "symbol": symbol,
        "pair": pair,
        "strategy": strategy,
        "use_czsc": chosen_use_czsc,
        "params": best_params,
        "sides": {
            side: {
                "status": sides_info[side]["status"],
                "reason": sides_info[side]["reason"],
                "model_file": sides_info[side]["model_file"],
                "features": sides_info[side]["features"],
                "chosen_window": sides_info[side]["chosen_window"],
            }
            for side in ("B", "S")
        },
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output_dir.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": LABEL_VERSION,
        "versions": versions,
        "symbol": symbol,
        "strategy": strategy,
        "use_czsc": chosen_use_czsc,
        "params": best_params,
        "metrics": sealed_metrics,
        "details": details,
        "data_range": {
            "start": split["data_start"],
            "end": split["data_end"],
            "total_bars": int(len(clean_frame)),
            "research_start": split["research_start"],
            "research_end": split["research_end"],
            "research_bars": int(len(research_df)),
            "sealed_start": sealed_start,
            "sealed_end": split["sealed_end"],
            "sealed_bars": int(len(sealed_df)),
            "purge_hours": 24,
        },
        "selection": {
            "chosen_use_czsc": chosen_use_czsc,
            "chosen_window": chosen_window,
            "best_params": best_params,
            "xgb_params": xgb_by_side,
            "optuna_trials_requested": n_trials,
            "optuna_trials_completed": completed_trials,
            "optuna_best_value": optuna_best_value,
        },
        "sides": sides_info,
        "folds": ordered_folds,
        "rolling_validation": {
            "total_folds": len(folds),
            "common_fold_indices": common_fold_ids,
            "metrics": rolling_metrics,
            "window_comparison": window_cmp,
            "czsc_comparison": czsc_cmp,
        },
        "sealed_test": {
            "status": "evaluated",
            "reason": "",
            "start": sealed_start,
            "end": split["sealed_end"],
            "bars": int(len(sealed_df)),
            "candidates": {
                "B": sides_info["B"]["sealed_candidates"],
                "S": sides_info["S"]["sealed_candidates"],
            },
            "labeled_candidates": {
                "B": sides_info["B"]["sealed_labeled_candidates"],
                "S": sides_info["S"]["sealed_labeled_candidates"],
            },
            "metrics": sealed_metrics,
        },
    }

    _atomic_write_json(output_dir / MANIFEST_FILENAME, manifest)
    _atomic_write_json(output_dir / REPORT_FILENAME, report)
    _emit_progress(progress, 1.0, "Training and sealed validation complete")
    return to_json_safe(report)


def _load_side_bundle(output_dir: Path, side: str, side_meta: dict[str, Any]) -> dict[str, Any] | None:
    """Reload persisted FreqAI XGBoostClassifier and sklearn sigmoid calibrator for one side."""
    if side_meta.get("status") != "trained" or not side_meta.get("model_file"):
        return None

    cal_path = output_dir / str(side_meta["model_file"])
    if not cal_path.is_file():
        return None

    payload = joblib.load(cal_path)
    calibrator: CalibratedClassifierCV = payload["calibrator"]
    pair: str = payload["pair"]
    identifier: str = payload["identifier"]
    xgb_params: dict[str, Any] = payload.get("xgb_params", DEFAULT_XGB_PARAMS)

    user_data_dir = cal_path.parent / "freqai"
    if not user_data_dir.is_dir():
        return None

    config = _build_freqai_config(user_data_dir, pair, identifier, threads=1, xgb_params=xgb_params)
    full_path = FreqaiDataKitchen.get_full_models_path(config)
    if not full_path.is_dir():
        return None
    dd = FreqaiDataDrawer(full_path, config)
    dk = FreqaiDataKitchen(config, live=True, pair=pair)

    if pair in dd.pair_dict:
        expected_sub = full_path / str(payload["sub_dir"])
        if expected_sub.is_dir():
            dd.pair_dict[pair]["data_path"] = str(expected_sub)
            dd.pair_dict[pair]["model_filename"] = str(payload["model_filename"])

    loaded_model = dd.load_data(pair, dk)
    if loaded_model is None:
        return None

    freqai_model = object.__new__(XGBoostClassifier)
    freqai_model.config = config
    freqai_model.freqai_info = config["freqai"]
    freqai_model.model_training_parameters = config["freqai"]["model_training_parameters"]
    freqai_model.CONV_WIDTH = 1
    freqai_model.live = True
    freqai_model.dd = dd
    freqai_model.model = loaded_model

    for cal_clf in calibrator.calibrated_classifiers_:
        est = cal_clf.estimator
        target = est.estimator if isinstance(est, FrozenEstimator) else est
        if isinstance(target, _FreqAIXGBAdapter):
            target.freqai_model = freqai_model
            target.dk = dk

    return {
        "calibrator": calibrator,
        "feature_cols": list(payload["feature_cols"]),
        "freqai_model": freqai_model,
        "dk": dk,
    }


def predict(
    frame: pd.DataFrame,
    symbol: str,
    strategy: str,
    output: Path,
) -> pd.DataFrame:
    """Analyze frame and score B/S candidates using saved versioned models in output."""
    output_dir = Path(output)
    manifest_path = output_dir / MANIFEST_FILENAME

    if not manifest_path.is_file():
        analyzed = analyze(frame, symbol, strategy, use_czsc=True, params=None).copy()
        analyzed["prob_B"] = np.nan
        analyzed["prob_S"] = np.nan
        return analyzed

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    use_czsc = bool(manifest.get("use_czsc", True))
    params = manifest.get("params") or None

    analyzed = analyze(frame, symbol, strategy, use_czsc=use_czsc, params=params).copy()
    sides_meta = manifest.get("sides", {})

    for side in ("B", "S"):
        bundle = _load_side_bundle(output_dir, side, sides_meta.get(side, {}))
        analyzed["prob_" + side] = _score_candidates_with_bundle(analyzed, side, bundle)

    return analyzed
