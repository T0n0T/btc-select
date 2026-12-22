"""FreqAI CPU XGBoost training, sigmoid calibration, rolling validation, and inference."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import numpy as np
import optuna
import pandas as pd
import sklearn
import xgboost
from freqtrade import __version__ as FREQTRADE_VERSION
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.prediction_models.XGBoostClassifier import XGBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin

from . import experiment_config
from .experiment_config import (
    DEFAULT_XGB_PARAMS,
    LEGACY_XGB_SEARCH_RANGES,
    WAVE_DEFAULT_XGB_PARAMS,
    WAVE_XGB_SEARCH_RANGES,
    XGB_PARAM_ORDER,
    XGB_PARAM_SPECS,
)
from .portable_model import INFERENCE_FILE, PortableClassifier, save_portable_side
from .signals import (
    LABEL_VERSION,
    apply_wave_acceptance,
    evaluate,
    label_spec,
    resolve_label_spec,
    with_labels,
)
from .strategy import (
    analyze,
    classify_feature_group,
    declared_int_params,
    default_params,
    is_czsc_feature,
    param_space,
    strategy_label_mode,
)
from .validation import (
    DEFAULT_TIER,
    MIN_CAL_SAMPLES,
    MIN_CLASS_SAMPLES_CAL,
    MIN_CLASS_SAMPLES_FIT,
    MIN_FIT_SAMPLES,
    ONE_YEAR,
    STEP,
    THREE_MONTHS,
    TIERS,
    WAVE_DEFAULT_TIER,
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
    training_history,
    validate_history_days,
    window_train_bounds,
)

SCHEMA_VERSION = 1
CHECKPOINT_SCHEMA_VERSION = 1
MODEL_ENGINE_VERSION = "freqai-xgb-portable-v1"
MANIFEST_FILENAME = "manifest.json"
REPORT_FILENAME = "report.json"
CHECKPOINT_FILENAME = "checkpoint.json"
OPTUNA_DB_FILENAME = "optuna.sqlite3"

SIDE_CONFIG: dict[str, dict[str, str]] = {
    "B": {"signal_col": "enter_long", "label_col": "label_B"},
    "S": {"signal_col": "enter_short", "label_col": "label_S"},
}

XGB_SAMPLER_SEED_OFFSET = 58  # With seed=42 this preserves legacy refine sampler seeds 100/101.
_ORIGINAL_PARAM_SPACE = param_space


def _training_strategy_info(strategy: str) -> dict[str, Any]:
    """Strategy metadata used by config resolution without depending on Desktop/Jobs."""
    space = param_space(strategy)
    try:
        defaults = default_params(strategy)
    except Exception:
        defaults = {}
    patched_space = param_space is not _ORIGINAL_PARAM_SPACE
    try:
        declared = {} if patched_space else declared_int_params(strategy)
    except Exception:
        declared = {}
    label_version = strategy_label_mode(strategy)
    acceptance_mode = str(label_spec(label_version)["acceptance_mode"])
    params: dict[str, dict[str, Any]] = {}
    for name in sorted(space):
        low, high = space[name]
        default = defaults.get(name)
        if default is None:
            default = (int(low) + int(high)) // 2
        params[name] = {
            "kind": "int",
            "low": int(low),
            "high": int(high),
            "default": int(default),
            "optimize": True,
        }
    for name, entry in declared.items():
        if name not in params:
            params[name] = {
                "kind": "int",
                "low": int(entry["low"]),
                "high": int(entry["high"]),
                "default": int(entry["default"]),
                "optimize": bool(entry.get("optimize", True)),
            }
    return {
        "label_version": label_version,
        "acceptance_mode": acceptance_mode,
        "params": params,
    }


def _legacy_raw_config(
    strategy: str,
    trials: int,
    threads: int,
    *,
    label: dict[str, Any] | None = None,
    features: dict[str, Any] | None = None,
    history_days: int | str | None = None,
) -> dict[str, Any]:
    """Translate desktop/legacy train(trials, threads) calls into the canonical config schema."""
    space = param_space(strategy)
    n_trials = max(0, int(trials))
    if n_trials >= 2:
        side_trials = min(n_trials, 5)
    elif n_trials >= 1 and not space:
        side_trials = 1
    else:
        side_trials = 0
    default_label_mode = strategy_label_mode(strategy)
    effective_label = resolve_label_spec(default_label_mode, label)
    xgb_ranges = (
        WAVE_XGB_SEARCH_RANGES
        if effective_label["acceptance_mode"] == "wave"
        else LEGACY_XGB_SEARCH_RANGES
    )
    raw: dict[str, Any] = {
        "schema_version": experiment_config.SCHEMA_VERSION,
        "strategy": strategy,
        "features": copy.deepcopy(features) if isinstance(features, dict) else {"czsc": "auto"},
        "windows": list(experiment_config.WINDOW_NAMES),
        "strategy_params": {
            name: {"min": int(bounds[0]), "max": int(bounds[1]), "step": 1}
            for name, bounds in space.items()
        },
        "xgb": {
            side: copy.deepcopy(xgb_ranges) for side in experiment_config.SIDES
        },
        "search": {
            "strategy_trials": n_trials,
            "xgb_trials": {"B": side_trials, "S": side_trials},
            "seed": experiment_config.DEFAULT_SEED,
        },
        "resources": {
            "threads": max(1, int(threads)),
            "max_runtime_seconds": experiment_config.DEFAULT_MAX_RUNTIME_SECONDS,
            "max_disk_bytes": experiment_config.DEFAULT_MAX_DISK_BYTES,
        },
    }
    if label is not None:
        raw["label"] = copy.deepcopy(label)
    if history_days is not None:
        raw["history_days"] = validate_history_days(history_days)
    return raw


def build_desktop_training_config(
    strategy: str,
    trials: int,
    threads: int,
    *,
    history_days: int | str | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical automated training config from desktop UI options."""
    label_raw: dict[str, Any] | None = None
    features_raw: dict[str, Any] | None = None
    windows_raw: list[str] | None = None
    search_raw: dict[str, Any] | None = None
    strategy_params_raw: dict[str, Any] | None = None
    if options is not None:
        if not isinstance(options, dict):
            raise ValueError("训练配置必须是对象")
        allowed_opt_keys = {"label", "features", "windows", "search", "strategy_params"}
        unknown = sorted(set(options) - allowed_opt_keys)
        if unknown:
            raise ValueError(f"训练配置包含未知字段: {unknown[0]}")
        if "label" in options and options["label"] is not None:
            if not isinstance(options["label"], dict):
                raise ValueError("label 必须是对象")
            label_raw = copy.deepcopy(options["label"])
        if "features" in options and options["features"] is not None:
            if not isinstance(options["features"], dict):
                raise ValueError("features 必须是对象")
            features_raw = copy.deepcopy(options["features"])
        if "windows" in options and options["windows"] is not None:
            if not isinstance(options["windows"], list):
                raise ValueError("windows 必须是列表")
            windows_raw = copy.deepcopy(options["windows"])
        if "search" in options and options["search"] is not None:
            if not isinstance(options["search"], dict):
                raise ValueError("search 必须是对象")
            search_raw = copy.deepcopy(options["search"])
        if "strategy_params" in options and options["strategy_params"] is not None:
            if not isinstance(options["strategy_params"], dict):
                raise ValueError("strategy_params 必须是对象")
            strategy_params_raw = copy.deepcopy(options["strategy_params"])
    raw = _legacy_raw_config(
        strategy,
        trials,
        threads,
        label=label_raw,
        features=features_raw,
        history_days=history_days,
    )
    if windows_raw is not None:
        raw["windows"] = windows_raw
    if search_raw is not None:
        merged_search = copy.deepcopy(raw["search"])
        if "strategy_trials" in search_raw:
            merged_search["strategy_trials"] = search_raw["strategy_trials"]
        if "seed" in search_raw:
            merged_search["seed"] = search_raw["seed"]
        if "xgb_trials" in search_raw:
            if not isinstance(search_raw["xgb_trials"], dict):
                raise ValueError("search.xgb_trials 必须是对象")
            merged_search["xgb_trials"] = {
                **merged_search["xgb_trials"],
                **copy.deepcopy(search_raw["xgb_trials"]),
            }
        unknown_search = sorted(set(search_raw) - {"strategy_trials", "xgb_trials", "seed"})
        if unknown_search:
            raise ValueError(f"search 包含未知字段: {unknown_search[0]}")
        raw["search"] = merged_search
    if strategy_params_raw is not None:
        raw["strategy_params"] = {
            **raw["strategy_params"],
            **strategy_params_raw,
        }
    return _resolve_training_config(raw, strategy=strategy, trials=trials, threads=threads)


def _resolve_training_config(
    config: dict[str, Any] | None,
    *,
    strategy: str,
    trials: int,
    threads: int,
) -> dict[str, Any]:
    if config is None:
        raw = _legacy_raw_config(strategy, trials, threads)
    else:
        if not isinstance(config, dict):
            raise ValueError("config 必须是对象")
        raw = copy.deepcopy(config)
        resources = raw.get("resources")
        if resources is None and "resources" not in raw:
            raw["resources"] = {"threads": max(1, int(threads))}
        elif isinstance(resources, dict):
            if "threads" not in resources:
                raw["resources"] = {**resources, "threads": max(1, int(threads))}
    resolved = experiment_config._resolve_config_with_info(
        raw,
        strategy=strategy,
        baseline=None,
        info_fn=_training_strategy_info,
    )
    if resolved["strategy"] != strategy:
        raise ValueError(
            f"配置策略 {resolved['strategy']!r} 与训练策略 {strategy!r} 不一致"
        )
    return resolved


def _parse_utc_timestamp(value: Any, label: str) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(value)
    except Exception as exc:
        raise ValueError(f"{label} 不是有效时间: {value!r}") from exc
    if pd.isna(stamp):
        raise ValueError(f"{label} 不是有效时间: {value!r}")
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.as_unit("ns")


def _select_feature_columns(
    df: pd.DataFrame,
    feature_cfg: dict[str, Any],
    *,
    strict: bool = True,
    require_nonempty: bool = True,
) -> list[str]:
    """Return configured feature columns in deterministic order for one analyzed frame."""
    available = _feature_columns(df)
    available_set = set(available)
    include = feature_cfg.get("include")
    exclude = list(feature_cfg.get("exclude") or [])
    if include is not None:
        missing = [name for name in include if name not in available_set]
        if missing and strict:
            raise ValueError(f"配置的特征列不存在: {missing[0]!r}")
        chosen = [name for name in include if name in available_set]
    else:
        chosen = list(available)
    if exclude:
        unknown = [name for name in exclude if name not in available_set]
        if unknown and strict:
            raise ValueError(f"配置的排除特征列不存在: {unknown[0]!r}")
        excluded = set(exclude)
        chosen = [name for name in chosen if name not in excluded]
    if require_nonempty and not chosen:
        raise ValueError("特征配置选择为空，至少需要一个可用特征列")
    return chosen


def _skipped_window_comparison(
    reason: str,
    acceptance_mode: str,
    *,
    windows: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    names = list(WINDOW_SPECS) if windows is None else list(windows)
    result: dict[str, dict[str, Any]] = {}
    for name in names:
        span = WINDOW_SPECS[name]
        result[name] = {
            "status": "skipped",
            "reason": reason,
            "required_days": int(span.days) if span is not None else 365,
            "eligible_folds": 0,
            "common_folds_evaluated": 0,
            "common_metrics": empty_metrics(acceptance_mode),
            "calibration_brier": {"B": None, "S": None},
        }
    return result


def _skipped_czsc_comparison(reason: str, acceptance_mode: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for key, use_flag in (("on", True), ("off", False)):
        result[key] = {
            "status": "skipped",
            "reason": reason,
            "use_czsc": use_flag,
            "folds_evaluated": 0,
            "metrics": empty_metrics(acceptance_mode),
            "calibration_brier": {"B": None, "S": None},
        }
    return result


def _selection_payload(
    *,
    chosen_use_czsc: bool,
    chosen_window: dict[str, Any],
    best_params: dict[str, int],
    xgb_by_side: dict[str, dict[str, Any]],
    feature_cfg: dict[str, Any],
    feature_columns: list[str],
    search_cfg: dict[str, Any],
    optuna_trials_requested: int,
    optuna_trials_completed: int,
    optuna_best_value: float | None,
    frozen: bool = False,
    rolling_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "chosen_use_czsc": bool(chosen_use_czsc),
        "chosen_window": {side: chosen_window.get(side) for side in ("B", "S")},
        "best_params": {str(k): int(v) for k, v in (best_params or {}).items()},
        "xgb_params": {
            side: {key: xgb_by_side[side][key] for key in XGB_PARAM_ORDER}
            for side in ("B", "S")
        },
        "features": copy.deepcopy(feature_cfg),
        "feature_columns": list(feature_columns),
        "optuna_trials_requested": int(optuna_trials_requested),
        "optuna_trials_completed": int(optuna_trials_completed),
        "optuna_best_value": optuna_best_value,
        "seed": int(search_cfg["seed"]),
        "search": copy.deepcopy(search_cfg),
        "frozen": bool(frozen),
        "rolling_metrics": copy.deepcopy(rolling_metrics) if rolling_metrics is not None else None,
    }


def _feature_payload(feature_cfg: dict[str, Any], feature_columns: list[str], chosen_use_czsc: bool) -> dict[str, Any]:
    return {
        "czsc": bool(chosen_use_czsc),
        "include": (
            list(feature_cfg["include"]) if feature_cfg.get("include") is not None else None
        ),
        "exclude": list(feature_cfg.get("exclude") or []),
        "columns": list(feature_columns),
    }


def _compose_manifest(
    *,
    output_dir: Path,
    label_mode: str,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str,
    versions: dict[str, str],
    symbol: str,
    pair: str,
    strategy: str,
    chosen_use_czsc: bool,
    best_params: dict[str, int],
    sides_info: dict[str, dict[str, Any]],
    resolved_config: dict[str, Any],
    feature_cfg: dict[str, Any],
    feature_columns: list[str],
    frozen: bool = False,
) -> dict[str, Any]:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output_dir.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": label_mode,
        "acceptance_mode": acceptance_mode,
        "versions": versions,
        "symbol": symbol,
        "pair": pair,
        "strategy": strategy,
        "use_czsc": chosen_use_czsc,
        "params": best_params,
        "config": copy.deepcopy(resolved_config),
        "features": _feature_payload(feature_cfg, feature_columns, chosen_use_czsc),
        "feature_columns": list(feature_columns),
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
    if label_config is not None:
        manifest["label_config"] = copy.deepcopy(label_config)
    if frozen:
        manifest["frozen"] = True
    return manifest


def _invoke_before_sealed(
    callback: Callable[..., Any] | None,
    output_dir: Path,
) -> Any:
    """Call the optional pre-sealed callback with output_dir (or no arguments)."""
    if callback is None:
        return None
    import inspect

    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        return callback(output_dir)
    positional = [
        param
        for param in signature.parameters.values()
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(
        param.kind == inspect.Parameter.VAR_POSITIONAL
        for param in signature.parameters.values()
    )
    if has_varargs or positional:
        return callback(output_dir)
    return callback()


class _FreqAIXGBAdapter(BaseEstimator, ClassifierMixin):
    """In-memory classifier adapter over a FreqAI XGBoostClassifier."""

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


class _MonotonicPlattCalibrator(BaseEstimator, ClassifierMixin):
    """Strictly monotonic Platt (sigmoid) calibrator with positive slope constraint.

    Minimizes regularized binary log-loss over log-odds with slope bounded strictly > 0 so
    small or regime-shifted calibration windows can never invert the model's probability ranking.
    """

    def __init__(
        self,
        estimator: Any = None,
        slope: float = 1.0,
        intercept: float = 0.0,
        min_slope: float = 0.20,
        max_slope: float = 4.0,
    ) -> None:
        self.estimator = estimator
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.min_slope = float(min_slope)
        self.max_slope = float(max_slope)
        self.classes_ = np.array([0, 1], dtype=np.int64)

    def fit_from_probs(self, p_raw: np.ndarray, y: np.ndarray) -> "_MonotonicPlattCalibrator":
        p = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        z = logit(p)
        yv = np.asarray(y, dtype=np.float64)
        n = max(1, int(yv.size))
        reg_a = 0.02 * (25.0 / max(25.0, float(n)))

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            a, b = float(params[0]), float(params[1])
            lin = a * z + b
            ll = float(np.mean(np.logaddexp(0.0, lin) - yv * lin))
            pen = reg_a * (a - 1.0) ** 2 + 0.002 * b * b
            pred = expit(lin)
            diff = (pred - yv) / float(n)
            ga = float(np.dot(diff, z) + 2.0 * reg_a * (a - 1.0))
            gb = float(np.sum(diff) + 0.004 * b)
            return ll + pen, np.array([ga, gb], dtype=np.float64)

        res = minimize(
            _loss_and_grad,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(self.min_slope, self.max_slope), (-5.0, 5.0)],
        )
        self.slope = float(np.clip(res.x[0], self.min_slope, self.max_slope))
        self.intercept = float(np.clip(res.x[1], -5.0, 5.0))
        return self

    def transform_probs(self, p_raw: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        return np.clip(expit(self.slope * logit(p) + self.intercept), 0.0, 1.0)

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("Calibrator estimator must be attached before inference.")
        raw_p1 = self.estimator.predict_proba(X)[:, 1]
        p1 = self.transform_probs(raw_p1)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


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


def _build_xgb_training_params(
    threads: int, xgb_params: dict[str, Any], seed: int = 42
) -> dict[str, Any]:
    """Build deterministic CPU-only XGBoost training parameters shared by FreqAI and OOF calibration."""
    return {
        "n_estimators": int(xgb_params["n_estimators"]),
        "max_depth": int(xgb_params["max_depth"]),
        "learning_rate": float(xgb_params["learning_rate"]),
        "min_child_weight": int(xgb_params["min_child_weight"]),
        "subsample": float(xgb_params["subsample"]),
        "colsample_bytree": float(xgb_params["colsample_bytree"]),
        "reg_lambda": float(xgb_params["reg_lambda"]),
        "n_jobs": max(1, int(threads)),
        "tree_method": "hist",
        "device": "cpu",
        "random_state": int(seed),
        "eval_metric": "logloss",
    }


def _build_freqai_config(
    user_data_dir: Path,
    pair: str,
    identifier: str,
    threads: int,
    xgb_params: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Build CPU-only FreqAI configuration for XGBoostClassifier."""
    worker_threads = max(1, int(threads))
    training_params = _build_xgb_training_params(worker_threads, xgb_params, seed=seed)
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
    calibrator = bundle["calibrator"]
    raw = calibrator.predict_proba(X)
    classes = list(calibrator.classes_)
    pos_idx = classes.index(1) if 1 in classes else -1
    p1 = np.clip(np.asarray(raw[:, pos_idx], dtype=np.float64), 0.0, 1.0)
    probs[pos_mask] = p1
    return probs


def _train_freqai_xgb(
    cand_df: pd.DataFrame,
    *,
    pair: str,
    label_col: str,
    feature_cols: list[str],
    xgb_params: dict[str, Any],
    threads: int,
    user_data_dir: Path,
    identifier: str,
    seed: int = 42,
) -> tuple[XGBoostClassifier, FreqaiDataKitchen, _FreqAIXGBAdapter, int]:
    """Fit a single FreqAI XGBoostClassifier and return its sklearn-compatible adapter."""
    fit_data: dict[str, Any] = {"date": cand_df["date"].reset_index(drop=True)}
    for col in feature_cols:
        fit_data[col] = cand_df[col].to_numpy(dtype=np.float64)
    fit_data["&-target"] = pd.Series(
        np.where(cand_df[label_col].to_numpy(dtype=np.float64) >= 0.5, "1", "0"),
        dtype=object,
    )
    fit_input = pd.DataFrame(fit_data)

    user_data_dir.mkdir(parents=True, exist_ok=True)
    config = _build_freqai_config(
        user_data_dir, pair, identifier, threads, xgb_params, seed=seed
    )
    timestamp_id = int(cand_df["date"].iloc[-1].timestamp())

    freqai_model = XGBoostClassifier(config)
    freqai_model.live = True
    dk = FreqaiDataKitchen(config, live=True, pair=pair)
    dk.set_paths(pair, timestamp_id)
    dk.set_new_model_names(pair, timestamp_id)
    dk.find_features(fit_input)
    dk.find_labels(fit_input)
    dk.get_unique_classes_from_labels(fit_input)

    xgb_model = freqai_model.train(fit_input, pair, dk)
    freqai_model.model = xgb_model
    adapter = _FreqAIXGBAdapter(freqai_model=freqai_model, dk=dk, feature_cols=feature_cols)
    return freqai_model, dk, adapter, timestamp_id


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
    full_train_df: pd.DataFrame | None = None,
    purge_hours: int = 24,
    seed: int = 42,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Fit FreqAI XGBoostClassifier and monotonic Platt sigmoid calibrator (holdout or purged OOF)."""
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
        "calibration_mode": "holdout",
        "calibration_slope": None,
        "calibration_intercept": None,
        "brier_raw": None,
        "brier_calibrated": None,
    }

    if not feature_cols:
        base_info["reason"] = f"No numeric %-prefixed FreqAI features available for side {side}."
        return None, base_info

    holdout_strong = (
        n_fit >= MIN_FIT_SAMPLES
        and pos_fit >= MIN_CLASS_SAMPLES_FIT
        and neg_fit >= MIN_CLASS_SAMPLES_FIT
        and n_cal >= 32
        and pos_cal >= 6
        and neg_cal >= 6
    )

    identifier = f"side_{side}"
    user_data_dir = work_dir / f"freqai_{side}"

    # For low-frequency strategies where a short calendar calibration slice is sparse, use
    # purged chronological out-of-fold probabilities across the full pre-validation window so
    # calibration sees all regimes without leaking across future labels or discarding recent data.
    if not holdout_strong and full_train_df is not None:
        full_cand, _ = _extract_candidates(full_train_df, side, feature_cols, require_labels=True)
        n_full = int(len(full_cand))
        pos_full = int((full_cand[label_col] >= 0.5).sum()) if n_full else 0
        neg_full = n_full - pos_full
        if n_full >= MIN_FIT_SAMPLES + MIN_CAL_SAMPLES and pos_full >= 4 and neg_full >= 4:
            dates = full_cand["date"].to_numpy()
            X_full = full_cand[feature_cols].to_numpy(dtype=np.float64)
            y_full = (full_cand[label_col].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)
            n_splits = min(4, max(3, n_full // 35))
            edges = np.linspace(0, n_full, n_splits + 1, dtype=int)
            purge_td = np.timedelta64(int(max(1, purge_hours)), "h")
            oof_params = _build_xgb_training_params(threads, xgb_params, seed=seed)
            oof_p: list[np.ndarray] = []
            oof_y: list[np.ndarray] = []
            for k in range(n_splits):
                lo, hi = int(edges[k]), int(edges[k + 1])
                if hi <= lo:
                    continue
                t_lo, t_hi = dates[lo], dates[hi - 1]
                tr_mask = (dates < t_lo - purge_td) | (dates > t_hi + purge_td)
                if int(tr_mask.sum()) < MIN_FIT_SAMPLES:
                    continue
                y_tr = y_full[tr_mask]
                if int(y_tr.sum()) < MIN_CLASS_SAMPLES_FIT or int((1 - y_tr).sum()) < MIN_CLASS_SAMPLES_FIT:
                    continue
                try:
                    oof_clf = xgboost.XGBClassifier(**oof_params)
                    oof_clf.fit(X_full[tr_mask], y_tr)
                    oof_p.append(oof_clf.predict_proba(X_full[lo:hi])[:, 1])
                    oof_y.append(y_full[lo:hi])
                except Exception:
                    continue

            if oof_p:
                p_oof_arr = np.concatenate(oof_p)
                y_oof_arr = np.concatenate(oof_y)
                pos_oof = int(y_oof_arr.sum())
                neg_oof = int(y_oof_arr.size - pos_oof)
                if (
                    y_oof_arr.size >= MIN_CAL_SAMPLES
                    and pos_oof >= MIN_CLASS_SAMPLES_CAL
                    and neg_oof >= MIN_CLASS_SAMPLES_CAL
                ):
                    try:
                        freqai_model, dk, adapter, _timestamp_id = _train_freqai_xgb(
                            full_cand,
                            pair=pair,
                            label_col=label_col,
                            feature_cols=feature_cols,
                            xgb_params=xgb_params,
                            threads=threads,
                            user_data_dir=user_data_dir,
                            identifier=identifier,
                            seed=seed,
                        )
                    except Exception as exc:
                        base_info["reason"] = f"FreqAI XGBoostClassifier training failed for {side}: {exc}"
                        return None, base_info

                    brier_raw = compute_brier(y_oof_arr.astype(np.float64), p_oof_arr)
                    calibrator = _MonotonicPlattCalibrator(adapter).fit_from_probs(p_oof_arr, y_oof_arr)
                    cal_prob = calibrator.transform_probs(p_oof_arr)
                    brier_cal = compute_brier(y_oof_arr.astype(np.float64), cal_prob)

                    if save_dir is not None:
                        save_portable_side(
                            save_dir, model=freqai_model.model, pipeline=dk.feature_pipeline,
                            calibrator=calibrator, feature_cols=feature_cols, samples=full_cand,
                        )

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
                            "fit_samples": n_full,
                            "fit_positives": pos_full,
                            "calibration_samples": int(y_oof_arr.size),
                            "calibration_positives": pos_oof,
                            "calibration_mode": "purged_oof",
                            "calibration_slope": calibrator.slope,
                            "calibration_intercept": calibrator.intercept,
                            "brier_raw": brier_raw,
                            "brier_calibrated": brier_cal,
                        }
                    )
                    return bundle, base_info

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

    try:
        freqai_model, dk, adapter, _timestamp_id = _train_freqai_xgb(
            fit_cand,
            pair=pair,
            label_col=label_col,
            feature_cols=feature_cols,
            xgb_params=xgb_params,
            threads=threads,
            user_data_dir=user_data_dir,
            identifier=identifier,
            seed=seed,
        )
    except Exception as exc:
        base_info["reason"] = f"FreqAI XGBoostClassifier training failed for {side}: {exc}"
        return None, base_info

    X_cal = cal_cand[feature_cols].to_numpy(dtype=np.float64)
    y_cal = (cal_cand[label_col].to_numpy(dtype=np.float64) >= 0.5).astype(np.int64)

    raw_cal_prob = adapter.predict_proba(X_cal)[:, 1]
    brier_raw = compute_brier(y_cal.astype(np.float64), raw_cal_prob)

    calibrator = _MonotonicPlattCalibrator(adapter).fit_from_probs(raw_cal_prob, y_cal)
    cal_prob = calibrator.transform_probs(raw_cal_prob)
    brier_cal = compute_brier(y_cal.astype(np.float64), cal_prob)

    if save_dir is not None:
        save_portable_side(
            save_dir, model=freqai_model.model, pipeline=dk.feature_pipeline,
            calibrator=calibrator, feature_cols=feature_cols, samples=fit_cand,
        )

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
            "calibration_mode": "holdout",
            "calibration_slope": calibrator.slope,
            "calibration_intercept": calibrator.intercept,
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
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    purge_hours: int = 24,
    seed: int = 42,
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

            # Label each bounded slice separately so future outcomes purge strictly at every boundary.
            fit_labeled = with_labels(fit_raw, label_mode=label_mode, label_config=label_config)
            cal_labeled = with_labels(cal_raw, label_mode=label_mode, label_config=label_config)
            val_labeled = with_labels(val_raw, label_mode=label_mode, label_config=label_config)

            # Only build combined pre-val frame if calendar calibration slice is sparse.
            cal_c_mask = cal_labeled[signal_col].eq(1) & cal_labeled[label_col].notna()
            cal_n = int(cal_c_mask.sum())
            cal_pos = int((cal_labeled.loc[cal_c_mask, label_col] >= 0.5).sum()) if cal_n else 0
            full_train_labeled = None
            if cal_n < 32 or cal_pos < 6 or (cal_n - cal_pos) < 6:
                full_raw = analyzed_research.loc[
                    (analyzed_research["date"] >= train_start) & (analyzed_research["date"] < val_start)
                ].reset_index(drop=True)
                full_train_labeled = with_labels(full_raw, label_mode=label_mode, label_config=label_config)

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
                full_train_df=full_train_labeled,
                purge_hours=purge_hours,
                seed=seed,
            )

            val_probs = _score_candidates_with_bundle(val_labeled, side, bundle)
            val_scored = val_labeled.copy()
            val_scored["prob_B"] = val_probs if side == "B" else np.nan
            val_scored["prob_S"] = val_probs if side == "S" else np.nan

            fold_eval = evaluate(val_scored, acceptance_mode=acceptance_mode)[side]
            slice_cols = [
                "date",
                "trend",
                "enter_long",
                "enter_short",
                "prob_B",
                "prob_S",
                "label_B",
                "label_S",
            ]
            slice_cols.extend(
                col for col in ("alert_eligible_B", "alert_eligible_S") if col in val_scored.columns
            )
            for extra_col in ("ret_B", "ret_S"):
                if extra_col in val_scored.columns:
                    slice_cols.append(extra_col)
            scored_slices.append(val_scored[slice_cols])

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
                    "calibration_mode": fit_info["calibration_mode"],
                    "val_candidates": val_cand_count,
                    "val_labeled_candidates": val_labeled_cand,
                    "metrics": fold_eval,
                }
            )

    agg_metrics = merge_and_evaluate(
        scored_slices,
        lambda df: evaluate(df, acceptance_mode=acceptance_mode),
    )[side]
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
        "max_depth": trial.suggest_int("xgb__max_depth", 2, 6),
        "learning_rate": trial.suggest_float("xgb__learning_rate", 0.03, 0.15, log=True),
        "min_child_weight": trial.suggest_int("xgb__min_child_weight", 1, 10),
        "subsample": trial.suggest_float("xgb__subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("xgb__colsample_bytree", 0.65, 1.0),
        "reg_lambda": trial.suggest_float("xgb__reg_lambda", 1.0, 8.0),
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
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    purge_hours: int = 24,
    feature_cols: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate both B and S independently across the same folds."""
    if feature_cols is None:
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
        label_mode=label_mode,
        label_config=label_config,
        acceptance_mode=acceptance_mode,
        purge_hours=purge_hours,
        seed=seed,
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
        label_mode=label_mode,
        label_config=label_config,
        acceptance_mode=acceptance_mode,
        purge_hours=purge_hours,
        seed=seed,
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


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _optuna_storage_url(output_dir: Path) -> str:
    db_path = (output_dir / OPTUNA_DB_FILENAME).resolve()
    return "sqlite:///" + quote(db_path.as_posix(), safe=":/")


def _open_optuna_storage(output_dir: Path) -> optuna.storages.RDBStorage:
    output_dir.mkdir(parents=True, exist_ok=True)
    return optuna.storages.RDBStorage(
        url=_optuna_storage_url(output_dir),
        engine_kwargs={"connect_args": {"timeout": 30}},
    )


def _dispose_optuna_storage(storage: optuna.storages.RDBStorage | None) -> None:
    if storage is None:
        return
    try:
        storage.remove_session()
    except Exception:
        pass
    try:
        storage.engine.dispose()
    except Exception:
        pass


def _fail_stale_running_trials(
    storage: optuna.storages.RDBStorage,
    study: optuna.Study,
    *, count_failed: bool = False,
) -> int:
    """Mark stale attempts failed and count completed trials or all started attempts."""
    completed = 0
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.RUNNING:
            storage.set_trial_state_values(trial._trial_id, state=optuna.trial.TrialState.FAIL)
        if trial.state == optuna.trial.TrialState.COMPLETE or (
            count_failed and trial.state != optuna.trial.TrialState.WAITING
        ):
            completed += 1
    return completed


def _load_checkpoint(output_dir: Path) -> dict[str, Any]:
    path = output_dir / CHECKPOINT_FILENAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_checkpoint(output_dir: Path, checkpoint: dict[str, Any]) -> None:
    checkpoint["schema_version"] = CHECKPOINT_SCHEMA_VERSION
    checkpoint["updated"] = _now_ms()
    _atomic_write_json(output_dir / CHECKPOINT_FILENAME, checkpoint)


def _clear_checkpoint(output_dir: Path) -> None:
    try:
        (output_dir / CHECKPOINT_FILENAME).unlink(missing_ok=True)
    except OSError:
        pass


def _apply_data_cutoff(
    clean_frame: pd.DataFrame,
    checkpoint: dict[str, Any],
) -> pd.DataFrame:
    """Pin training data bounds in checkpoint on first run and slice identically on resume."""
    saved = checkpoint.get("data_cutoff")
    if isinstance(saved, dict) and saved.get("start") and saved.get("end") and saved.get("total_bars"):
        cut_start = pd.Timestamp(saved["start"])
        cut_end = pd.Timestamp(saved["end"])
        if cut_start.tzinfo is None:
            cut_start = cut_start.tz_localize("UTC")
        else:
            cut_start = cut_start.tz_convert("UTC")
        if cut_end.tzinfo is None:
            cut_end = cut_end.tz_localize("UTC")
        else:
            cut_end = cut_end.tz_convert("UTC")
        cut_start = cut_start.as_unit("ns")
        cut_end = cut_end.as_unit("ns")

        sliced = clean_frame.loc[
            (clean_frame["date"] >= cut_start) & (clean_frame["date"] <= cut_end)
        ].reset_index(drop=True)
        expected_bars = int(saved["total_bars"])
        if (
            sliced.empty
            or len(sliced) != expected_bars
            or sliced["date"].iloc[0] != cut_start
            or sliced["date"].iloc[-1] != cut_end
        ):
            raise ValueError(
                "本地历史数据已变化，与断点记录的数据范围不一致，请放弃断点后重新训练。"
            )
        return sliced

    if not clean_frame.empty:
        checkpoint["data_cutoff"] = {
            "start": clean_frame["date"].iloc[0],
            "end": clean_frame["date"].iloc[-1],
            "total_bars": int(len(clean_frame)),
        }
    return clean_frame


def _discrete_space_size(ranges: dict[str, tuple[int, int, int]]) -> int:
    total = 1
    for lo, hi, step in ranges.values():
        count = ((hi - lo) // max(1, step)) + 1
        total *= max(1, count)
        if total > 1_000_000:
            return total
    return total


def _run_optuna_strategy_search(
    research_df: pd.DataFrame,
    optuna_folds: list[dict[str, Any]],
    *,
    symbol: str,
    pair: str,
    strategy: str,
    space: dict[str, Any],
    n_trials: int,
    worker_threads: int,
    research_start: pd.Timestamp,
    progress: Callable[[float, str], None] | None,
    analyze_cache: dict[tuple[bool, tuple[tuple[str, int], ...]], pd.DataFrame],
    storage: optuna.storages.RDBStorage,
    on_trial_complete: Callable[[int, float, str], None] | None = None,
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    opt_tier: str = DEFAULT_TIER,
    purge_hours: int = 24,
    base_xgb: dict[str, Any] | None = None,
    base_xgb_b: dict[str, Any] | None = None,
    base_xgb_s: dict[str, Any] | None = None,
    fixed_params: dict[str, int] | None = None,
    seed: int = 42,
    use_czsc: bool = True,
    feature_cfg: dict[str, Any] | None = None,
    count_failed: bool = False,
    search_window: str | None = None,
) -> tuple[dict[str, int], float | None, int]:
    """Optimize strategy param_space on rolling validation folds with automated early stopping."""
    ranges: dict[str, tuple[int, int, int]] = {}
    for name, bounds in (space or {}).items():
        if len(bounds) >= 3:
            lo, hi, step = int(bounds[0]), int(bounds[1]), int(bounds[2])
        else:
            lo, hi = int(bounds[0]), int(bounds[1])
            step = 1
        ranges[name] = (lo, max(lo, hi), max(1, step))
    fixed = {str(k): int(v) for k, v in (fixed_params or {}).items()}
    try:
        strat_defaults = default_params(strategy)
    except Exception:
        strat_defaults = {}

    def _initial(name: str, lo: int, hi: int, step: int) -> int:
        value = strat_defaults.get(name)
        if value is None:
            value = (lo + hi) // 2
        value = int(value)
        if lo <= value <= hi:
            if step > 1:
                aligned = lo + int(round((value - lo) / float(step))) * step
                if aligned > hi:
                    aligned = lo + ((hi - lo) // step) * step
                if aligned < lo:
                    aligned = lo
                value = aligned
            return value
        return lo

    effective_initial = {
        name: _initial(name, lo, hi, step) for name, (lo, hi, step) in ranges.items()
    }
    effective_initial.update(fixed)
    if n_trials <= 0 or not ranges:
        return effective_initial, None, 0

    space_size = _discrete_space_size(ranges)
    effective_target = min(int(n_trials), space_size)
    patience = max(6, min(12, effective_target // 2)) if effective_target >= 8 else None

    xgb_seed = dict(base_xgb or (WAVE_DEFAULT_XGB_PARAMS if acceptance_mode == "wave" else DEFAULT_XGB_PARAMS))
    xgb_seed_b = dict(base_xgb_b or xgb_seed)
    xgb_seed_s = dict(base_xgb_s or xgb_seed)
    search_window = search_window or ("full" if acceptance_mode == "wave" else "1y")
    resolved_feature_cfg = feature_cfg or copy.deepcopy(experiment_config.DEFAULT_FEATURES)

    study = optuna.create_study(
        study_name="strategy_search",
        storage=storage,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=int(seed)),
        load_if_exists=True,
    )
    already_completed = _fail_stale_running_trials(storage, study, count_failed=count_failed)
    if len(study.trials) == 0:
        init_params = {
            f"strategy__{name}": int(effective_initial[name]) for name in ranges
        }
        study.enqueue_trial(init_params)

    remaining = max(0, effective_target - already_completed)
    completed = already_completed
    if already_completed > 0:
        resume_frac = 0.08 + 0.37 * (min(already_completed, effective_target) / max(1, effective_target))
        _emit_progress(
            progress,
            resume_frac,
            f"Resuming Optuna tuning ({already_completed}/{effective_target} completed)",
        )
    else:
        _emit_progress(progress, 0.08, f"Starting Optuna tuning ({effective_target} trials)")

    seen_combos: set[tuple[tuple[str, int], ...]] = {
        tuple(sorted((k, int(v)) for k, v in t.params.items()))
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    }
    best_seen = float("-inf")
    stagnant = 0
    for past in study.trials:
        if past.state == optuna.trial.TrialState.COMPLETE and past.value is not None:
            if float(past.value) > best_seen + 1e-4:
                best_seen = float(past.value)
                stagnant = 0
            else:
                stagnant += 1

    def _objective(trial: optuna.Trial) -> float:
        nonlocal completed
        sampled: dict[str, int] = {}
        for name, (low, high, step) in ranges.items():
            sampled[name] = int(
                trial.suggest_int(f"strategy__{name}", low, high, step=step)
            )
        trial_params = {**sampled, **fixed}
        analyzed_trial = _analyze_cached(
            analyze_cache,
            research_df,
            symbol,
            strategy,
            use_czsc=use_czsc,
            params=trial_params,
        )
        feature_cols = _select_feature_columns(
            analyzed_trial, resolved_feature_cfg, strict=True
        )
        res_pair = _run_rolling_pair(
            analyzed_trial,
            optuna_folds,
            window_b=search_window,
            window_s=search_window,
            pair=pair,
            xgb_b=xgb_seed_b,
            xgb_s=xgb_seed_s,
            threads=worker_threads,
            research_start=research_start,
            label_mode=label_mode,
            label_config=label_config,
            acceptance_mode=acceptance_mode,
            purge_hours=purge_hours,
            feature_cols=feature_cols,
            seed=int(seed),
        )
        viable = tuple(
            side for side in ("B", "S") if _side_viable_in_folds(res_pair[side]["fold_records"])
        ) or ("B", "S")
        val_score = score_joint_metrics(
            res_pair["metrics"],
            active_sides=viable,
            num_folds=len(optuna_folds),
            brier_by_side=res_pair["brier"],
            tier=opt_tier,
            acceptance_mode=acceptance_mode,
        )
        completed += 1
        frac = 0.08 + 0.37 * (min(completed, effective_target) / max(1, effective_target))
        msg = f"Optuna trial {completed}/{effective_target}"
        _emit_progress(progress, frac, msg)
        if on_trial_complete is not None:
            on_trial_complete(completed, frac, msg)
        return val_score

    def _early_stop_cb(st: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        nonlocal best_seen, stagnant
        if trial.state != optuna.trial.TrialState.COMPLETE or trial.value is None:
            return
        combo = tuple(sorted((k, int(v)) for k, v in trial.params.items()))
        seen_combos.add(combo)
        if float(trial.value) > best_seen + 1e-4:
            best_seen = float(trial.value)
            stagnant = 0
        else:
            stagnant += 1
        if len(seen_combos) >= space_size:
            _emit_progress(
                progress,
                0.45,
                f"Optuna 自动早停：参数空间已完整遍历 ({completed}/{effective_target})",
            )
            st.stop()
            return
        if patience is not None and stagnant >= patience:
            _emit_progress(
                progress,
                0.45,
                f"Optuna 自动早停：连续 {stagnant} 轮无提升 ({completed}/{effective_target})",
            )
            st.stop()

    if remaining > 0 and len(seen_combos) < space_size and (patience is None or stagnant < patience):
        study.optimize(_objective, n_trials=remaining, n_jobs=1, callbacks=[_early_stop_cb])

    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete_trials:
        return effective_initial, None, 0
    best_trial = study.best_trial
    best_params = {
        name: int(best_trial.params[f"strategy__{name}"])
        for name in ranges
        if f"strategy__{name}" in best_trial.params
    }
    best_params.update(fixed)
    return best_params, float(best_trial.value), len(complete_trials)


def _compare_windows(
    analyzed_on: pd.DataFrame,
    common_folds: list[dict[str, Any]],
    eligibility: dict[str, dict[str, Any]],
    *,
    pair: str,
    worker_threads: int,
    research_start: pd.Timestamp,
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    opt_tier: str = DEFAULT_TIER,
    purge_hours: int = 24,
    base_xgb: dict[str, Any] | None = None,
    base_xgb_b: dict[str, Any] | None = None,
    base_xgb_s: dict[str, Any] | None = None,
    windows: list[str] | tuple[str, ...] | None = None,
    feature_cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], dict[str, str | None]]:
    """Compare configured history windows on the exact same common folds."""
    window_names = list(WINDOW_SPECS) if windows is None else list(windows)
    resolved_feature_cfg = feature_cfg or copy.deepcopy(experiment_config.DEFAULT_FEATURES)
    feature_cols = _select_feature_columns(analyzed_on, resolved_feature_cfg, strict=True)
    window_cmp: dict[str, dict[str, Any]] = {}
    scores_by_side: dict[str, dict[str, float]] = {"B": {}, "S": {}}
    xgb_seed = dict(base_xgb or (WAVE_DEFAULT_XGB_PARAMS if acceptance_mode == "wave" else DEFAULT_XGB_PARAMS))
    xgb_seed_b = dict(base_xgb_b or xgb_seed)
    xgb_seed_s = dict(base_xgb_s or xgb_seed)

    for win_name in window_names:
        elig = eligibility[win_name]
        if elig["status"] == "skipped":
            window_cmp[win_name] = {
                "status": "skipped",
                "reason": elig["reason"],
                "required_days": elig["required_days"],
                "eligible_folds": 0,
                "common_folds_evaluated": 0,
                "common_metrics": empty_metrics(acceptance_mode),
                "calibration_brier": {"B": None, "S": None},
            }
            continue

        res_common = _run_rolling_pair(
            analyzed_on,
            common_folds,
            window_b=win_name,
            window_s=win_name,
            pair=pair,
            xgb_b=xgb_seed_b,
            xgb_s=xgb_seed_s,
            threads=worker_threads,
            research_start=research_start,
            label_mode=label_mode,
            label_config=label_config,
            acceptance_mode=acceptance_mode,
            purge_hours=purge_hours,
            feature_cols=feature_cols,
            seed=int(seed),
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
                    tier=opt_tier,
                    acceptance_mode=acceptance_mode,
                )

    chosen_window: dict[str, str | None] = {}
    eligible_names = [
        w for w in window_names if eligibility.get(w, {}).get("status") == "eligible"
    ]
    default_fallback = "full" if (acceptance_mode == "wave" and "full" in eligible_names) else (
        eligible_names[0] if eligible_names else (window_names[0] if window_names else "1y")
    )
    for side in ("B", "S"):
        cand_scores = scores_by_side[side]
        if cand_scores:
            chosen_window[side] = max(cand_scores, key=lambda w: cand_scores[w])
        else:
            chosen_window[side] = default_fallback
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
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    opt_tier: str = DEFAULT_TIER,
    purge_hours: int = 24,
    base_xgb: dict[str, Any] | None = None,
    base_xgb_b: dict[str, Any] | None = None,
    base_xgb_s: dict[str, Any] | None = None,
    feature_cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Compare CZSC on vs off across the exact same common rolling folds."""
    resolved_feature_cfg = feature_cfg or copy.deepcopy(experiment_config.DEFAULT_FEATURES)
    czsc_cmp: dict[str, dict[str, Any]] = {}
    czsc_scores: dict[str, float] = {}
    win_b = chosen_window["B"] or ("full" if acceptance_mode == "wave" else "1y")
    win_s = chosen_window["S"] or ("full" if acceptance_mode == "wave" else "1y")
    xgb_seed = dict(base_xgb or (WAVE_DEFAULT_XGB_PARAMS if acceptance_mode == "wave" else DEFAULT_XGB_PARAMS))
    xgb_seed_b = dict(base_xgb_b or xgb_seed)
    xgb_seed_s = dict(base_xgb_s or xgb_seed)

    for key, use_flag, df_analyzed in (("on", True, analyzed_on), ("off", False, analyzed_off)):
        feature_cols = _select_feature_columns(
            df_analyzed,
            resolved_feature_cfg,
            strict=(key == "on"),
            require_nonempty=False,
        )
        if not feature_cols:
            czsc_scores[key] = float("-inf")
            czsc_cmp[key] = {
                "status": "skipped",
                "reason": "配置的特征选择在该 CZSC 分支下没有可用特征列。",
                "use_czsc": use_flag,
                "folds_evaluated": 0,
                "metrics": empty_metrics(acceptance_mode),
                "calibration_brier": {"B": None, "S": None},
                "feature_count": 0,
            }
            continue
        res = _run_rolling_pair(
            df_analyzed,
            common_folds,
            window_b=win_b,
            window_s=win_s,
            pair=pair,
            xgb_b=xgb_seed_b,
            xgb_s=xgb_seed_s,
            threads=worker_threads,
            research_start=research_start,
            label_mode=label_mode,
            label_config=label_config,
            acceptance_mode=acceptance_mode,
            purge_hours=purge_hours,
            feature_cols=feature_cols,
            seed=int(seed),
        )
        viable = tuple(s for s in ("B", "S") if _side_viable_in_folds(res[s]["fold_records"])) or ("B", "S")
        czsc_scores[key] = score_joint_metrics(
            res["metrics"],
            active_sides=viable,
            num_folds=len(common_folds),
            brier_by_side=res["brier"],
            tier=opt_tier,
            acceptance_mode=acceptance_mode,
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
            "alerts_target": {
                "tier": opt_tier,
                "B": int(res["metrics"]["B"][opt_tier]["total"]),
                "S": int(res["metrics"]["S"][opt_tier]["total"]),
            },
            "calibration_brier": res["brier"],
            "feature_count": len(feature_cols),
        }

    chosen_use_czsc = czsc_scores["on"] >= czsc_scores["off"] - 1e-6
    return czsc_cmp, chosen_use_czsc


def _pilot_gain_ranking(
    analyzed_pool: pd.DataFrame,
    pre_val_end: pd.Timestamp,
    feature_cols: list[str],
    *,
    label_mode: str,
    label_config: dict[str, Any] | None,
    xgb_b: dict[str, Any],
    xgb_s: dict[str, Any],
    threads: int,
    seed: int,
) -> list[str]:
    """Rank feature_cols by strictly pre-validation XGBoost gain (zero overlap with common_folds)."""
    if len(feature_cols) <= 4:
        return list(feature_cols)
    pre_raw = analyzed_pool.loc[analyzed_pool["date"] < pre_val_end].reset_index(drop=True)
    if pre_raw.empty:
        return list(feature_cols)
    pre_labeled = with_labels(pre_raw, label_mode=label_mode, label_config=label_config)
    gains = {col: 0.0 for col in feature_cols}
    fitted_any = False
    for side, xgb_params in (("B", xgb_b), ("S", xgb_s)):
        sig_col = SIDE_CONFIG[side]["signal_col"]
        lbl_col = SIDE_CONFIG[side]["label_col"]
        mask = pre_labeled[sig_col].eq(1) & pre_labeled[lbl_col].notna()
        if int(mask.sum()) < MIN_FIT_SAMPLES:
            continue
        y = (pre_labeled.loc[mask, lbl_col].to_numpy(dtype=np.float64) >= 0.5).astype(np.int32)
        pos = int(y.sum())
        if pos < MIN_CLASS_SAMPLES_FIT or (len(y) - pos) < MIN_CLASS_SAMPLES_FIT:
            continue
        x = pre_labeled.loc[mask, feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        x = np.where(np.isfinite(x), x, np.nan)
        med = np.nanmedian(x, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        nan_mask = np.isnan(x)
        if nan_mask.any():
            x[nan_mask] = np.take(med, np.where(nan_mask)[1])
        model = xgboost.XGBClassifier(
            n_estimators=int(xgb_params.get("n_estimators", 90)),
            max_depth=int(xgb_params.get("max_depth", 3)),
            learning_rate=float(xgb_params.get("learning_rate", 0.05)),
            min_child_weight=int(xgb_params.get("min_child_weight", 5)),
            subsample=float(xgb_params.get("subsample", 0.8)),
            colsample_bytree=float(xgb_params.get("colsample_bytree", 0.8)),
            reg_lambda=float(xgb_params.get("reg_lambda", 2.0)),
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=max(1, int(threads)),
            random_state=int(seed),
            tree_method="hist",
        )
        model.fit(x, y)
        scores = model.get_booster().get_score(importance_type="gain")
        for key, val in scores.items():
            if key.startswith("f") and key[1:].isdigit():
                idx = int(key[1:])
                if 0 <= idx < len(feature_cols):
                    gains[feature_cols[idx]] += float(val)
        fitted_any = True
    if not fitted_any:
        return list(feature_cols)
    return sorted(feature_cols, key=lambda c: (-gains[c], feature_cols.index(c)))


_ABLATION_GROUP_LABELS: dict[str, str] = {
    "15m": "移除 15m 特征",
    "1h": "移除 1h 特征",
    "4h": "移除 4h 特征",
    "1d": "移除 1d 特征",
    "core": "移除策略核心特征",
}


def _run_feature_ablation(
    analyzed_pool: pd.DataFrame,
    common_folds: list[dict[str, Any]],
    chosen_window: dict[str, str | None],
    *,
    pair: str,
    worker_threads: int,
    research_start: pd.Timestamp,
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    opt_tier: str = DEFAULT_TIER,
    purge_hours: int = 24,
    base_xgb: dict[str, Any] | None = None,
    base_xgb_b: dict[str, Any] | None = None,
    base_xgb_s: dict[str, Any] | None = None,
    feature_cfg: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], list[str], bool]:
    """Evaluate leak-free feature ablation subsets on identical common rolling folds."""
    resolved_feature_cfg = feature_cfg or copy.deepcopy(experiment_config.DEFAULT_FEATURES)
    pool_cols = _select_feature_columns(analyzed_pool, resolved_feature_cfg, strict=True)
    if not common_folds or len(pool_cols) <= 1:
        use_czsc_flag = any(is_czsc_feature(c) for c in pool_cols)
        return {}, list(pool_cols), use_czsc_flag

    win_b = chosen_window["B"] or ("full" if acceptance_mode == "wave" else "1y")
    win_s = chosen_window["S"] or ("full" if acceptance_mode == "wave" else "1y")
    xgb_seed = dict(base_xgb or (WAVE_DEFAULT_XGB_PARAMS if acceptance_mode == "wave" else DEFAULT_XGB_PARAMS))
    xgb_seed_b = dict(base_xgb_b or xgb_seed)
    xgb_seed_s = dict(base_xgb_s or xgb_seed)

    candidates: list[tuple[str, str, list[str]]] = []
    seen_sets: set[frozenset[str]] = set()

    def _add_candidate(key: str, label: str, cols: list[str]) -> None:
        if not cols:
            return
        sig = frozenset(cols)
        if sig in seen_sets:
            return
        seen_sets.add(sig)
        candidates.append((key, label, list(cols)))

    _add_candidate("pool_all", "候选全量特征", pool_cols)

    non_czsc = [c for c in pool_cols if not is_czsc_feature(c)]
    if non_czsc and len(non_czsc) < len(pool_cols):
        _add_candidate("without_czsc", "移除 CZSC 特征", non_czsc)

    base_for_groups = non_czsc if len(non_czsc) >= 6 else pool_cols
    groups_present: dict[str, list[str]] = {}
    for col in base_for_groups:
        groups_present.setdefault(classify_feature_group(col), []).append(col)
    for grp in ("15m", "1h", "1d", "4h"):
        if grp in groups_present:
            dropped = [c for c in base_for_groups if classify_feature_group(c) != grp]
            if len(dropped) >= 4:
                _add_candidate(
                    f"drop_{grp}",
                    _ABLATION_GROUP_LABELS.get(grp, f"移除 {grp} 特征"),
                    dropped,
                )

    pre_val_end = min(f["val_start"] for f in common_folds)
    rank_pool = non_czsc if len(non_czsc) >= 12 else pool_cols
    if len(rank_pool) >= 10:
        ranked = _pilot_gain_ranking(
            analyzed_pool,
            pre_val_end,
            rank_pool,
            label_mode=label_mode,
            label_config=label_config,
            xgb_b=xgb_seed_b,
            xgb_s=xgb_seed_s,
            threads=worker_threads,
            seed=int(seed),
        )
        half_k = len(ranked) // 2
        if half_k >= 6 and half_k < len(ranked):
            _add_candidate(f"top_{half_k}", f"增益精简 Top {half_k}", ranked[:half_k])
        for k in (16, 10):
            if len(ranked) > k + 2 and k >= 6:
                _add_candidate(f"top_{k}", f"增益精简 Top {k}", ranked[:k])

    ablation_cmp: dict[str, dict[str, Any]] = {}
    best_key = candidates[0][0]
    best_adj_score = float("-inf")
    cols_by_key: dict[str, list[str]] = {}

    for key, label, cols in candidates:
        cols_by_key[key] = cols
        res = _run_rolling_pair(
            analyzed_pool,
            common_folds,
            window_b=win_b,
            window_s=win_s,
            pair=pair,
            xgb_b=xgb_seed_b,
            xgb_s=xgb_seed_s,
            threads=worker_threads,
            research_start=research_start,
            label_mode=label_mode,
            label_config=label_config,
            acceptance_mode=acceptance_mode,
            purge_hours=purge_hours,
            feature_cols=cols,
            seed=int(seed),
        )
        viable = tuple(s for s in ("B", "S") if _side_viable_in_folds(res[s]["fold_records"])) or ("B", "S")
        raw_score = score_joint_metrics(
            res["metrics"],
            active_sides=viable,
            num_folds=len(common_folds),
            brier_by_side=res["brier"],
            tier=opt_tier,
            acceptance_mode=acceptance_mode,
        )
        # Mild parsimony bias avoids noisy high-dimensional ties winning by chance.
        adj_score = float(raw_score) - 0.00025 * len(cols)
        if adj_score > best_adj_score + 1e-9:
            best_adj_score = adj_score
            best_key = key
        ablation_cmp[key] = {
            "status": "evaluated",
            "label": label,
            "use_czsc": any(is_czsc_feature(c) for c in cols),
            "folds_evaluated": len(common_folds),
            "feature_count": len(cols),
            "features": list(cols),
            "metrics": res["metrics"],
            "calibration_brier": res["brier"],
            "score": round(float(raw_score), 6),
            "adjusted_score": round(float(adj_score), 6),
            "selected": False,
        }

    if best_key in ablation_cmp:
        ablation_cmp[best_key]["selected"] = True
    chosen_cols = list(cols_by_key[best_key])
    chosen_use_czsc = any(is_czsc_feature(c) for c in chosen_cols)
    return ablation_cmp, chosen_cols, chosen_use_czsc


def _cast_xgb_param_value(name: str, value: Any) -> int | float:
    if XGB_PARAM_SPECS[name]["type"] == "int":
        return int(value)
    return float(value)


def _initial_xgb_value(name: str, spec: dict[str, Any], default: Any) -> int | float:
    lo = spec["min"]
    hi = spec["max"]
    if XGB_PARAM_SPECS[name]["type"] == "int":
        lo_i, hi_i = int(lo), int(hi)
        value = int(default)
        value = min(max(value, lo_i), hi_i)
        step = int(spec.get("step") or 1)
        if step > 1:
            aligned = lo_i + int(round((value - lo_i) / float(step))) * step
            if aligned > hi_i:
                aligned = lo_i + ((hi_i - lo_i) // step) * step
            value = min(max(aligned, lo_i), hi_i)
        return int(value)
    lo_f, hi_f = float(lo), float(hi)
    value_f = float(default)
    if spec.get("log") and value_f <= 0.0:
        value_f = lo_f
    return float(min(max(value_f, lo_f), hi_f))


def _xgb_effective_values(
    specs: dict[str, Any],
    defaults: dict[str, Any],
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for name in XGB_PARAM_ORDER:
        spec = specs.get(name, defaults[name])
        if isinstance(spec, dict):
            values[name] = _initial_xgb_value(name, spec, defaults[name])
        else:
            values[name] = _cast_xgb_param_value(name, spec)
    return values


def _sample_xgb_params(
    trial: optuna.Trial,
    specs: dict[str, Any],
) -> dict[str, Any]:
    """Sample only config-declared range dimensions; fixed values are injected by the caller."""
    sampled: dict[str, Any] = {}
    for name in XGB_PARAM_ORDER:
        spec = specs.get(name)
        if not isinstance(spec, dict):
            continue
        param_type = XGB_PARAM_SPECS[name]["type"]
        lo, hi = spec["min"], spec["max"]
        if param_type == "int":
            step = int(spec.get("step") or 1)
            sampled[name] = int(
                trial.suggest_int(f"xgb__{name}", int(lo), int(hi), step=step)
            )
        elif spec.get("log"):
            sampled[name] = float(
                trial.suggest_float(f"xgb__{name}", float(lo), float(hi), log=True)
            )
        elif spec.get("step") is not None:
            sampled[name] = float(
                trial.suggest_float(
                    f"xgb__{name}", float(lo), float(hi), step=float(spec["step"])
                )
            )
        else:
            sampled[name] = float(
                trial.suggest_float(f"xgb__{name}", float(lo), float(hi))
            )
    return sampled


def _refine_xgb_per_side(
    analyzed_research: pd.DataFrame,
    folds: list[dict[str, Any]],
    eligibility: dict[str, dict[str, Any]],
    chosen_window: dict[str, str | None],
    *,
    pair: str,
    feature_cols: list[str],
    worker_threads: int,
    research_start: pd.Timestamp,
    progress: Callable[[float, str], None] | None,
    storage: optuna.storages.RDBStorage,
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    opt_tier: str = DEFAULT_TIER,
    purge_hours: int = 24,
    xgb_specs: dict[str, dict[str, Any]] | None = None,
    xgb_trials: dict[str, int] | None = None,
    seed: int = 42,
    count_failed: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run independent per-side Optuna XGBoost hyperparameter refinement with automatic early stopping."""
    defaults = WAVE_DEFAULT_XGB_PARAMS if acceptance_mode == "wave" else DEFAULT_XGB_PARAMS
    if xgb_specs is None:
        default_ranges = WAVE_XGB_SEARCH_RANGES if acceptance_mode == "wave" else LEGACY_XGB_SEARCH_RANGES
        xgb_specs = {
            side: copy.deepcopy(default_ranges) for side in ("B", "S")
        }
    trials_map = {"B": 0, "S": 0}
    if xgb_trials:
        trials_map.update({side: int(xgb_trials.get(side, 0)) for side in ("B", "S")})
    xgb_by_side: dict[str, dict[str, Any]] = {
        side: _xgb_effective_values(xgb_specs[side], defaults) for side in ("B", "S")
    }
    active_sides = {
        side
        for side in ("B", "S")
        if trials_map[side] > 0
        and any(
            isinstance(xgb_specs[side].get(name), dict) for name in XGB_PARAM_ORDER
        )
        and int(analyzed_research[SIDE_CONFIG[side]["signal_col"]].eq(1).sum()) >= MIN_FIT_SAMPLES
    }
    if not active_sides:
        return xgb_by_side

    for idx_side, side in enumerate(("B", "S")):
        if side not in active_sides:
            continue
        _emit_progress(progress, 0.72 + 0.04 * idx_side, f"Refining XGBoost params for side {side}")
        side_specs = xgb_specs[side]
        initial = dict(xgb_by_side[side])
        win_side = chosen_window[side] or ("full" if acceptance_mode == "wave" else "1y")
        elig_ids = set(eligibility[win_side]["eligible_fold_indices"])
        # Wave strategies need multi-year folds (up to 12 folds = 3y) so rolling trade counts reach >= 30.
        max_refine_folds = 12 if acceptance_mode == "wave" else 4
        eval_folds = [f for f in folds if f["fold_index"] in elig_ids][-max_refine_folds:]
        if not eval_folds:
            continue
        side_trials = int(trials_map[side])
        side_patience = max(4, side_trials // 2) if side_trials >= 6 else None

        side_study = optuna.create_study(
            study_name=f"xgb_refine_{side}",
            storage=storage,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=int(seed) + XGB_SAMPLER_SEED_OFFSET + idx_side
            ),
            load_if_exists=True,
        )
        already_completed = _fail_stale_running_trials(storage, side_study, count_failed=count_failed)
        if len(side_study.trials) == 0:
            side_study.enqueue_trial(
                {
                    f"xgb__{name}": initial[name]
                    for name in XGB_PARAM_ORDER
                    if isinstance(side_specs.get(name), dict)
                }
            )

        best_side = float("-inf")
        side_stagnant = 0
        for past in side_study.trials:
            if past.state == optuna.trial.TrialState.COMPLETE and past.value is not None:
                if float(past.value) > best_side + 1e-4:
                    best_side = float(past.value)
                    side_stagnant = 0
                else:
                    side_stagnant += 1

        def _side_objective(
            trial: optuna.Trial,
            s: str = side,
            f_list: list[dict[str, Any]] = eval_folds,
            w: str = win_side,
            s_specs: dict[str, Any] = side_specs,
            s_initial: dict[str, Any] = initial,
        ) -> float:
            cand_xgb = dict(s_initial)
            cand_xgb.update(_sample_xgb_params(trial, s_specs))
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
                label_mode=label_mode,
                label_config=label_config,
                acceptance_mode=acceptance_mode,
                purge_hours=purge_hours,
                seed=int(seed),
            )
            if not _side_viable_in_folds(res_s["fold_records"]):
                return -500.0
            return score_side_metrics(
                res_s["metrics"],
                num_folds=len(f_list),
                brier=res_s["brier"],
                tier=opt_tier,
                acceptance_mode=acceptance_mode,
            )

        def _side_early_stop(st: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            nonlocal best_side, side_stagnant
            if trial.state != optuna.trial.TrialState.COMPLETE or trial.value is None:
                return
            if float(trial.value) > best_side + 1e-4:
                best_side = float(trial.value)
                side_stagnant = 0
            else:
                side_stagnant += 1
            if side_patience is not None and side_stagnant >= side_patience:
                st.stop()

        remaining = max(0, side_trials - already_completed)
        if remaining > 0 and (side_patience is None or side_stagnant < side_patience):
            side_study.optimize(_side_objective, n_trials=remaining, n_jobs=1, callbacks=[_side_early_stop])
        complete_trials = [t for t in side_study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if complete_trials and side_study.best_value > -500.0:
            bp = side_study.best_params
            selected: dict[str, Any] = {}
            for name in XGB_PARAM_ORDER:
                spec = side_specs.get(name, defaults[name])
                if isinstance(spec, dict):
                    key = f"xgb__{name}"
                    raw_value = bp.get(key, initial[name])
                    selected[name] = _cast_xgb_param_value(name, raw_value)
                else:
                    selected[name] = _cast_xgb_param_value(name, spec)
            xgb_by_side[side] = selected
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
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    purge_hours: int = 24,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect full chronological fold records and aggregated rolling metrics."""
    rolling_by_side: dict[str, dict[str, Any]] = {}
    for side in ("B", "S"):
        w_side = chosen_window[side] or ("full" if acceptance_mode == "wave" else "1y")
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
            label_mode=label_mode,
            label_config=label_config,
            acceptance_mode=acceptance_mode,
            purge_hours=purge_hours,
            seed=int(seed),
        )

    fold_map: dict[int, dict[str, Any]] = {
        f["fold_index"]: {
            "fold_index": f["fold_index"],
            "val_start": f["val_start"],
            "val_end": f["val_end"],
            "is_common_fold": f["fold_index"] in common_fold_ids,
            "use_czsc": chosen_use_czsc,
            "params": best_params,
            "purge_hours": int(purge_hours),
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
    analyzed_research: pd.DataFrame | None,
    chosen_window: dict[str, str | None],
    xgb_by_side: dict[str, dict[str, Any]],
    *,
    pair: str,
    feature_cols: list[str] | None,
    output_dir: Path,
    research_start: pd.Timestamp,
    sealed_start: pd.Timestamp,
    worker_threads: int,
    saved_final_models: dict[str, Any] | None = None,
    on_side_complete: Callable[[str, dict[str, Any]], None] | None = None,
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    purge_hours: int = 24,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any] | None], dict[str, dict[str, Any]]]:
    """Fit and calibrate final per-side models strictly on pre-sealed research history."""
    final_bundles: dict[str, dict[str, Any] | None] = {}
    sides_info: dict[str, dict[str, Any]] = {}
    saved_map = saved_final_models or {}

    for side in ("B", "S"):
        saved_entry = saved_map.get(side)
        if isinstance(saved_entry, dict) and saved_entry.get("done") and isinstance(saved_entry.get("info"), dict):
            saved_info = dict(saved_entry["info"])
            if saved_info.get("status") == "trained":
                loaded = _load_side_bundle(output_dir, side, saved_info)
                if loaded is not None:
                    final_bundles[side] = loaded
                    sides_info[side] = saved_info
                    continue
            else:
                final_bundles[side] = None
                sides_info[side] = saved_info
                continue

        if analyzed_research is None or feature_cols is None:
            raise RuntimeError(f"Analyzed research frame required to fit side {side}")

        w_side = chosen_window[side] or ("full" if acceptance_mode == "wave" else "1y")
        train_start, cal_start, _ = window_train_bounds(research_start, sealed_start, w_side)
        fit_raw = analyzed_research.loc[
            (analyzed_research["date"] >= train_start) & (analyzed_research["date"] < cal_start)
        ].reset_index(drop=True)
        cal_raw = analyzed_research.loc[
            (analyzed_research["date"] >= cal_start) & (analyzed_research["date"] < sealed_start)
        ].reset_index(drop=True)

        fit_labeled = with_labels(fit_raw, label_mode=label_mode, label_config=label_config)
        cal_labeled = with_labels(cal_raw, label_mode=label_mode, label_config=label_config)

        sig_col = SIDE_CONFIG[side]["signal_col"]
        lbl_col = SIDE_CONFIG[side]["label_col"]
        cal_c_mask = cal_labeled[sig_col].eq(1) & cal_labeled[lbl_col].notna()
        cal_n = int(cal_c_mask.sum())
        cal_pos = int((cal_labeled.loc[cal_c_mask, lbl_col] >= 0.5).sum()) if cal_n else 0
        full_train_labeled = None
        if cal_n < 32 or cal_pos < 6 or (cal_n - cal_pos) < 6:
            full_raw = analyzed_research.loc[
                (analyzed_research["date"] >= train_start) & (analyzed_research["date"] < sealed_start)
            ].reset_index(drop=True)
            full_train_labeled = with_labels(full_raw, label_mode=label_mode, label_config=label_config)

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
                full_train_df=full_train_labeled,
                purge_hours=purge_hours,
                seed=int(seed),
            )

        final_bundles[side] = bundle
        sides_info[side] = {
            "status": fit_info["status"],
            "reason": fit_info["reason"],
            "available_range": [train_start, sealed_start],
            "fit_range": [train_start, sealed_start if fit_info["calibration_mode"] == "purged_oof" else cal_start],
            "cal_range": [train_start if fit_info["calibration_mode"] == "purged_oof" else cal_start, sealed_start],
            "fit_samples": fit_info["fit_samples"],
            "fit_positives": fit_info["fit_positives"],
            "calibration_samples": fit_info["calibration_samples"],
            "calibration_positives": fit_info["calibration_positives"],
            "sealed_candidates": 0,
            "sealed_labeled_candidates": 0,
            "chosen_window": w_side,
            "feature_count": len(feature_cols),
            "features": list(feature_cols),
            "model_file": f"side_{side}/{INFERENCE_FILE}" if bundle is not None else None,
            "calibration": {
                "method": "sigmoid",
                "monotonic": True,
                "mode": fit_info["calibration_mode"],
                "slope": fit_info["calibration_slope"],
                "intercept": fit_info["calibration_intercept"],
                "brier_raw": fit_info["brier_raw"],
                "brier_calibrated": fit_info["brier_calibrated"],
            },
        }
        if on_side_complete is not None:
            on_side_complete(side, sides_info[side])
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
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str = "standard",
    rolling_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate frozen candidate models once on the untouched 1-year sealed test set."""
    full_analyzed = analyze(clean_frame, symbol, strategy, use_czsc=chosen_use_czsc, params=params_arg)
    sealed_analyzed = full_analyzed.loc[full_analyzed["date"] >= sealed_start].reset_index(drop=True)
    sealed_labeled = with_labels(sealed_analyzed, label_mode=label_mode, label_config=label_config)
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

    raw_sealed = evaluate(sealed_scored, acceptance_mode=acceptance_mode)
    if acceptance_mode == "wave" and rolling_metrics is not None:
        return apply_wave_acceptance(raw_sealed, rolling_metrics)
    return raw_sealed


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
    label_mode: str = LABEL_VERSION,
    label_config: dict[str, Any] | None = None,
    resolved_config: dict[str, Any] | None = None,
    feature_cfg: dict[str, Any] | None = None,
    frozen: bool = False,
) -> dict[str, Any]:
    """Persist and return an honest empty report when history is insufficient."""
    spec = resolve_label_spec(label_mode, label_config)
    label_version = str(spec["label_version"])
    resolved_label_cfg = dict(spec["label_config"])
    acceptance_mode = str(spec["acceptance_mode"])
    purge_hours = int(spec["purge_hours"])
    metrics = empty_metrics(acceptance_mode)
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
            "calibration": {"method": "sigmoid", "monotonic": True, "brier_raw": None, "brier_calibrated": None},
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
            "common_metrics": empty_metrics(acceptance_mode),
            "calibration_brier": {"B": None, "S": None},
        }
        for w, span in WINDOW_SPECS.items()
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": label_version,
        "label_config": resolved_label_cfg,
        "acceptance_mode": acceptance_mode,
        "symbol": symbol,
        "strategy": strategy,
        "use_czsc": True,
        "params": {},
        "sides": sides_info,
    }
    if resolved_config is not None:
        manifest["config"] = copy.deepcopy(resolved_config)
    if feature_cfg is not None:
        manifest["features"] = _feature_payload(feature_cfg, [], True)
        manifest["feature_columns"] = []
    if frozen:
        manifest["frozen"] = True
    report = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": label_version,
        "label_config": resolved_label_cfg,
        "acceptance_mode": acceptance_mode,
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
            "purge_hours": purge_hours,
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
            "metrics": empty_metrics(acceptance_mode),
            "window_comparison": window_cmp,
            "czsc_comparison": {
                "on": {
                    "status": "skipped",
                    "reason": reason,
                    "use_czsc": True,
                    "folds_evaluated": 0,
                    "metrics": empty_metrics(acceptance_mode),
                },
                "off": {
                    "status": "skipped",
                    "reason": reason,
                    "use_czsc": False,
                    "folds_evaluated": 0,
                    "metrics": empty_metrics(acceptance_mode),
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
    if resolved_config is not None:
        report["config"] = copy.deepcopy(resolved_config)
    if feature_cfg is not None:
        report["features"] = copy.deepcopy(feature_cfg)
        report["feature_columns"] = []
    if frozen:
        report["frozen"] = True
        report["mode"] = "frozen"
        report["selection"]["frozen"] = True
    _atomic_write_json(output / MANIFEST_FILENAME, manifest)
    _atomic_write_json(output / REPORT_FILENAME, report)
    _clear_checkpoint(output)
    return to_json_safe(report)


def _build_details_summary(
    *,
    symbol: str,
    chosen_use_czsc: bool,
    chosen_window: dict[str, str | None],
    sides_info: dict[str, dict[str, Any]],
    sealed_metrics: dict[str, dict[str, dict[str, Any]]],
    window_cmp: dict[str, dict[str, Any]],
    summary_tier: str = DEFAULT_TIER,
) -> str:
    skipped_wins = [w for w, info in window_cmp.items() if info["status"] == "skipped"]
    win_desc = f"B={chosen_window['B'] or 'none'}, S={chosen_window['S'] or 'none'}"
    if skipped_wins:
        win_desc += f" (skipped: {','.join(skipped_wins)})"

    side_parts: list[str] = []
    for side in ("B", "S"):
        info = sides_info[side]
        mt = sealed_metrics[side][summary_tier]
        if info["status"] != "trained":
            side_parts.append(f"{side}: insufficient ({info['reason']})")
        else:
            status_tag = "PASS" if mt["passed"] else "FAIL"
            avg_ret = mt.get("avg_return")
            pf = mt.get("profit_factor")
            pnl_part = ""
            if avg_ret is not None:
                pf_str = f"{pf:.2f}" if pf is not None else "inf"
                pnl_part = f", avg={avg_ret * 100:+.2f}%, PF={pf_str}"
            side_parts.append(
                f"{side}: {mt['hits']}/{mt['total']} ({mt['rate'] * 100:.1f}%, "
                f"CI [{mt['low'] * 100:.1f}%, {mt['high'] * 100:.1f}%]{pnl_part}, {status_tag})"
            )

    return (
        f"{symbol} | czsc={'on' if chosen_use_czsc else 'off'} | windows={win_desc} | "
        f"sealed {summary_tier}%: " + "; ".join(side_parts)
    )


def _normalize_frozen_selection(
    frozen_selection: dict[str, Any],
    resolved_config: dict[str, Any],
    *,
    strategy: str,
) -> dict[str, Any]:
    if not isinstance(frozen_selection, dict):
        raise ValueError("frozen_selection 必须是对象")
    selection: Any = frozen_selection
    if (
        isinstance(frozen_selection.get("selection"), dict)
        and "chosen_window" not in frozen_selection
    ):
        selection = frozen_selection["selection"]
    if not isinstance(selection, dict):
        raise ValueError("frozen_selection 必须是研究选择对象")
    chosen_window_raw = selection.get("chosen_window")
    if not isinstance(chosen_window_raw, dict):
        raise ValueError("frozen_selection.chosen_window 必须是对象")
    chosen_window: dict[str, str] = {}
    for side in ("B", "S"):
        win = chosen_window_raw.get(side)
        if not isinstance(win, str) or win not in WINDOW_SPECS:
            raise ValueError(f"frozen_selection.chosen_window.{side} 无效: {win!r}")
        chosen_window[side] = win
    chosen_use_czsc = selection.get("chosen_use_czsc")
    if not isinstance(chosen_use_czsc, bool):
        raise ValueError("frozen_selection.chosen_use_czsc 必须是布尔值")
    best_raw = selection.get("best_params")
    if not isinstance(best_raw, dict):
        raise ValueError("frozen_selection.best_params 必须是对象")
    best_params: dict[str, int] = {}
    for key, value in best_raw.items():
        if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("frozen_selection.best_params 必须是整数参数映射")
        best_params[key] = int(value)
    xgb_raw = selection.get("xgb_params")
    if not isinstance(xgb_raw, dict):
        raise ValueError("frozen_selection.xgb_params 必须是对象")
    for side in ("B", "S"):
        if not isinstance(xgb_raw.get(side), dict):
            raise ValueError(f"frozen_selection.xgb_params.{side} 必须是对象")
    raw_features = selection.get("features")
    if raw_features is not None and not isinstance(raw_features, dict):
        raise ValueError("frozen_selection.features 必须是对象")
    merged_features = copy.deepcopy(resolved_config["features"])
    if raw_features is not None:
        merged_features.update(copy.deepcopy(raw_features))
    feature_columns_raw = selection.get("feature_columns")
    feature_columns: list[str] | None = None
    if feature_columns_raw is not None:
        if (
            not isinstance(feature_columns_raw, list)
            or not feature_columns_raw
            or any(not isinstance(item, str) or not item for item in feature_columns_raw)
            or len(set(feature_columns_raw)) != len(feature_columns_raw)
        ):
            raise ValueError("frozen_selection.feature_columns 必须是非空且不重复的特征名列表")
        feature_columns = list(feature_columns_raw)

    validation_raw = {
        "schema_version": experiment_config.SCHEMA_VERSION,
        "strategy": strategy,
        "features": merged_features,
        "windows": list(resolved_config["windows"]),
        "strategy_params": copy.deepcopy(best_raw),
        "xgb": {side: copy.deepcopy(xgb_raw[side]) for side in ("B", "S")},
        "search": copy.deepcopy(resolved_config["search"]),
        "resources": copy.deepcopy(resolved_config["resources"]),
    }
    try:
        frozen_resolved = experiment_config._resolve_config_with_info(
            validation_raw,
            strategy=strategy,
            baseline=None,
            info_fn=_training_strategy_info,
        )
    except ValueError as exc:
        raise ValueError(f"frozen_selection 无效: {exc}") from exc
    xgb_by_side: dict[str, dict[str, Any]] = {}
    for side in ("B", "S"):
        side_params: dict[str, Any] = {}
        for name in XGB_PARAM_ORDER:
            value = frozen_resolved["xgb"][side].get(name)
            if isinstance(value, dict):
                raise ValueError("frozen_selection.xgb_params 必须是固定数值，不能包含搜索范围")
            side_params[name] = _cast_xgb_param_value(name, value)
        xgb_by_side[side] = side_params
    return {
        "chosen_use_czsc": bool(chosen_use_czsc),
        "chosen_window": chosen_window,
        "best_params": best_params,
        "xgb_by_side": xgb_by_side,
        "feature_cfg": frozen_resolved["features"],
        "feature_columns": feature_columns,
    }


def _research_report_payload(
    *,
    output_dir: Path,
    symbol: str,
    strategy: str,
    label_mode: str,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str,
    purge_hours: int,
    versions: dict[str, str],
    resolved_config: dict[str, Any],
    feature_cfg: dict[str, Any],
    feature_columns: list[str],
    chosen_use_czsc: bool,
    chosen_window: dict[str, Any],
    best_params: dict[str, int],
    xgb_by_side: dict[str, dict[str, Any]],
    search_cfg: dict[str, Any],
    optuna_trials_requested: int,
    optuna_trials_completed: int,
    optuna_best_value: float | None,
    folds: list[dict[str, Any]],
    ordered_folds: list[dict[str, Any]],
    common_fold_ids: list[int],
    rolling_metrics: dict[str, Any],
    window_cmp: dict[str, Any],
    czsc_cmp: dict[str, Any],
    feature_ablation: dict[str, Any] | None = None,
    research_start: Any,
    research_end: Any,
    research_bars: int,
    sealed_start: Any,
    reason: str = "",
) -> dict[str, Any]:
    selection = _selection_payload(
        chosen_use_czsc=chosen_use_czsc,
        chosen_window=chosen_window,
        best_params=best_params,
        xgb_by_side=xgb_by_side,
        feature_cfg=feature_cfg,
        feature_columns=feature_columns,
        search_cfg=search_cfg,
        optuna_trials_requested=optuna_trials_requested,
        optuna_trials_completed=optuna_trials_completed,
        optuna_best_value=optuna_best_value,
        frozen=False,
        rolling_metrics=rolling_metrics,
    )
    side_payload = {
        side: {
            "status": "not_fitted",
            "reason": "Research-only run; final models are fitted only during frozen evaluation.",
            "chosen_window": chosen_window.get(side),
            "feature_count": len(feature_columns),
            "features": list(feature_columns),
            "model_file": None,
            "fit_samples": 0,
            "fit_positives": 0,
            "calibration_samples": 0,
            "calibration_positives": 0,
            "sealed_candidates": 0,
            "sealed_labeled_candidates": 0,
        }
        for side in ("B", "S")
    }
    windows_desc = (
        f"B={chosen_window.get('B') or 'none'}, S={chosen_window.get('S') or 'none'}"
    )
    details = (
        f"{symbol} | research-only | czsc={'on' if chosen_use_czsc else 'off'} | "
        f"windows={windows_desc} | features={len(feature_columns)} | sealed not evaluated"
    )
    if reason:
        details = f"{details} | {reason}"
    rolling_block: dict[str, Any] = {
        "total_folds": len(folds),
        "common_fold_indices": list(common_fold_ids),
        "metrics": rolling_metrics,
        "window_comparison": window_cmp,
        "czsc_comparison": czsc_cmp,
        "feature_columns": list(feature_columns),
    }
    if feature_ablation:
        rolling_block["feature_ablation"] = feature_ablation
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output_dir.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": label_mode,
        "acceptance_mode": acceptance_mode,
        "versions": versions,
        "symbol": symbol,
        "strategy": strategy,
        "use_czsc": bool(chosen_use_czsc),
        "params": {str(k): int(v) for k, v in (best_params or {}).items()},
        "config": copy.deepcopy(resolved_config),
        "features": copy.deepcopy(feature_cfg),
        "feature_columns": list(feature_columns),
        "mode": "research",
        "research_only": True,
        "frozen": False,
        "details": details,
        "data_range": {
            "start": research_start,
            "end": research_end,
            "total_bars": int(research_bars),
            "research_start": research_start,
            "research_end": research_end,
            "research_bars": int(research_bars),
            "sealed_start": sealed_start,
            "sealed_end": None,
            "sealed_bars": 0,
            "boundary": sealed_start,
            "purge_hours": purge_hours,
        },
        "selection": selection,
        "sides": side_payload,
        "folds": ordered_folds,
        "rolling_validation": rolling_block,
        "sealed_test": {
            "status": "not_evaluated",
            "reason": "Research-only run; sealed holdout was not accessed or evaluated.",
            "start": sealed_start,
            "end": None,
            "bars": 0,
            "candidates": {"B": 0, "S": 0},
            "labeled_candidates": {"B": 0, "S": 0},
            "metrics": None,
        },
    }
    if label_config is not None:
        payload["label_config"] = copy.deepcopy(label_config)
    return payload


def _run_frozen_training(
    *,
    symbol: str,
    strategy: str,
    pair: str,
    output_dir: Path,
    resolved_config: dict[str, Any],
    frozen_selection: dict[str, Any],
    research_df: pd.DataFrame,
    sealed_df: pd.DataFrame,
    clean_frame: pd.DataFrame,
    research_start: Any,
    sealed_start: Any,
    folds: list[dict[str, Any]],
    worker_threads: int,
    seed: int,
    label_mode: str,
    label_config: dict[str, Any] | None = None,
    acceptance_mode: str,
    purge_hours: int,
    opt_tier: str,
    checkpoint: dict[str, Any],
    progress: Callable[[float, str], None],
    before_sealed: Callable[..., Any] | None,
    deferred_sealed: bool,
) -> dict[str, Any]:
    """Fit and evaluate strictly from a frozen research selection with no search or comparisons."""
    frozen = _normalize_frozen_selection(frozen_selection, resolved_config, strategy=strategy)
    chosen_use_czsc = frozen["chosen_use_czsc"]
    chosen_window = frozen["chosen_window"]
    best_params = frozen["best_params"]
    xgb_by_side = frozen["xgb_by_side"]
    feature_cfg = frozen["feature_cfg"]
    requested_feature_columns = frozen["feature_columns"]

    last_pct = min(0.95, max(0.0, float(checkpoint.get("progress") or 0.0) / 100.0))

    def emit(pct: float, message: str) -> None:
        nonlocal last_pct
        last_pct = max(last_pct, min(0.99, float(pct)))
        _emit_progress(progress, last_pct, message)

    emit(0.10, "Applying frozen selection; skipping all search and comparison stages")
    analyze_cache: dict[tuple[bool, tuple[tuple[str, int], ...]], pd.DataFrame] = {}
    analyzed_research = _analyze_cached(
        analyze_cache,
        research_df,
        symbol,
        strategy,
        use_czsc=chosen_use_czsc,
        params=best_params or None,
    )
    if requested_feature_columns is not None:
        available = set(_feature_columns(analyzed_research))
        missing = [name for name in requested_feature_columns if name not in available]
        if missing:
            raise ValueError(
                f"frozen_selection.feature_columns 包含不存在的特征列: {missing[0]!r}"
            )
        feature_columns = list(requested_feature_columns)
    else:
        feature_columns = _select_feature_columns(analyzed_research, feature_cfg, strict=True)

    eligibility, common_fold_ids = summarize_window_eligibility(
        folds, research_start, sealed_start
    )
    emit(0.35, "Collecting rolling fold metrics with frozen selection")
    ordered_folds, rolling_metrics = _collect_rolling_folds(
        analyzed_research,
        folds,
        common_fold_ids,
        eligibility,
        chosen_window,
        xgb_by_side,
        pair=pair,
        feature_cols=feature_columns,
        chosen_use_czsc=chosen_use_czsc,
        best_params=best_params,
        worker_threads=worker_threads,
        research_start=research_start,
        label_mode=label_mode,
        label_config=label_config,
        acceptance_mode=acceptance_mode,
        purge_hours=purge_hours,
        seed=int(seed),
    )
    emit(0.58, "Fitting frozen calibrated models on pre-sealed research history")
    final_bundles, sides_info = _fit_final_models(
        analyzed_research,
        chosen_window,
        xgb_by_side,
        pair=pair,
        feature_cols=feature_columns,
        output_dir=output_dir,
        research_start=research_start,
        sealed_start=sealed_start,
        worker_threads=worker_threads,
        saved_final_models={},
        on_side_complete=None,
        label_mode=label_mode,
        label_config=label_config,
        acceptance_mode=acceptance_mode,
        purge_hours=purge_hours,
        seed=int(seed),
    )

    eval_clean_frame = clean_frame
    report_clean_frame = clean_frame
    report_sealed_df = sealed_df
    if deferred_sealed:
        if sealed_start is None:
            raise ValueError("frozen_selection 延迟封存需要 research_boundary")
        returned = _invoke_before_sealed(before_sealed, output_dir)
        if not isinstance(returned, pd.DataFrame):
            raise ValueError("before_sealed 必须返回完整行情 DataFrame")
        full_clean = normalize_ohlcv_frame(returned)
        # A shorter variant must not regain earlier history during frozen evaluation.
        full_clean = full_clean.loc[full_clean.date >= research_start].reset_index(drop=True)
        if full_clean.empty:
            raise ValueError("before_sealed 返回的完整行情为空")
        sealed_slice = full_clean.loc[full_clean["date"] >= sealed_start].reset_index(drop=True)
        if sealed_slice.empty:
            raise ValueError("before_sealed 返回的完整行情不包含封存区间")
        eval_clean_frame = full_clean
        report_clean_frame = full_clean
        report_sealed_df = sealed_slice
    elif before_sealed is not None:
        _invoke_before_sealed(before_sealed, output_dir)

    emit(0.78, "Evaluating frozen models on sealed holdout")
    sealed_metrics = _evaluate_sealed_holdout(
        eval_clean_frame,
        final_bundles,
        sides_info,
        symbol=symbol,
        strategy=strategy,
        chosen_use_czsc=chosen_use_czsc,
        params_arg=best_params or None,
        sealed_start=sealed_start,
        label_mode=label_mode,
        label_config=label_config,
        acceptance_mode=acceptance_mode,
        rolling_metrics=rolling_metrics,
    )

    skip_reason = "Frozen selection: comparison skipped."
    window_cmp = _skipped_window_comparison(
        skip_reason,
        acceptance_mode,
        windows=list(resolved_config["windows"]),
    )
    czsc_cmp = _skipped_czsc_comparison(skip_reason, acceptance_mode)
    details = _build_details_summary(
        symbol=symbol,
        chosen_use_czsc=chosen_use_czsc,
        chosen_window=chosen_window,
        sides_info=sides_info,
        sealed_metrics=sealed_metrics,
        window_cmp=window_cmp,
        summary_tier=opt_tier,
    )
    versions = _runtime_versions()
    selection = _selection_payload(
        chosen_use_czsc=chosen_use_czsc,
        chosen_window=chosen_window,
        best_params=best_params,
        xgb_by_side=xgb_by_side,
        feature_cfg=feature_cfg,
        feature_columns=feature_columns,
        search_cfg=resolved_config["search"],
        optuna_trials_requested=0,
        optuna_trials_completed=0,
        optuna_best_value=None,
        frozen=True,
        rolling_metrics=rolling_metrics,
    )
    manifest = _compose_manifest(
        output_dir=output_dir,
        label_mode=label_mode,
        label_config=label_config,
        acceptance_mode=acceptance_mode,
        versions=versions,
        symbol=symbol,
        pair=pair,
        strategy=strategy,
        chosen_use_czsc=chosen_use_czsc,
        best_params=best_params,
        sides_info=sides_info,
        resolved_config=resolved_config,
        feature_cfg=feature_cfg,
        feature_columns=feature_columns,
        frozen=True,
    )
    research_bars = int(len(research_df))
    sealed_end = (
        report_sealed_df["date"].iloc[-1]
        if not report_sealed_df.empty
        else None
    )
    data_start = (
        report_clean_frame["date"].iloc[0] if not report_clean_frame.empty else None
    )
    data_end = (
        report_clean_frame["date"].iloc[-1] if not report_clean_frame.empty else None
    )
    research_end = (
        research_df["date"].iloc[-1] if not research_df.empty else None
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output_dir.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": label_mode,
        "acceptance_mode": acceptance_mode,
        "versions": versions,
        "symbol": symbol,
        "strategy": strategy,
        "use_czsc": chosen_use_czsc,
        "params": best_params,
        "config": copy.deepcopy(resolved_config),
        "features": copy.deepcopy(feature_cfg),
        "feature_columns": list(feature_columns),
        "mode": "frozen",
        "frozen": True,
        "metrics": sealed_metrics,
        "details": details,
        "data_range": {
            "start": data_start,
            "end": data_end,
            "total_bars": int(len(report_clean_frame)),
            "research_start": research_start,
            "research_end": research_end,
            "research_bars": research_bars,
            "sealed_start": sealed_start,
            "sealed_end": sealed_end,
            "sealed_bars": int(len(report_sealed_df)),
            "purge_hours": purge_hours,
        },
        "selection": selection,
        "sides": sides_info,
        "folds": ordered_folds,
        "rolling_validation": {
            "total_folds": len(folds),
            "common_fold_indices": common_fold_ids,
            "metrics": rolling_metrics,
            "window_comparison": window_cmp,
            "czsc_comparison": czsc_cmp,
            "feature_columns": list(feature_columns),
        },
        "sealed_test": {
            "status": "evaluated",
            "reason": "",
            "start": sealed_start,
            "end": sealed_end,
            "bars": int(len(report_sealed_df)),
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
    if label_config is not None:
        report["label_config"] = copy.deepcopy(label_config)
    _atomic_write_json(output_dir / MANIFEST_FILENAME, manifest)
    _atomic_write_json(output_dir / REPORT_FILENAME, report)
    _clear_checkpoint(output_dir)
    _emit_progress(progress, 1.0, "Training and sealed validation complete (frozen selection)")
    return to_json_safe(report)


def train(
    frame: pd.DataFrame,
    symbol: str,
    strategy: str,
    output: Path,
    trials: int,
    threads: int,
    progress: Callable[[float, str], None],
    *,
    config: dict[str, Any] | None = None,
    research_only: bool = False,
    research_boundary: Any = None,
    frozen_selection: dict[str, Any] | None = None,
    before_sealed: Callable[..., Any] | None = None,
    selection_tier: str | None = None,
    history_days: int | str | None = None,
) -> dict[str, Any]:
    """Run configuration-driven research, frozen fitting/sealed validation, or legacy full training."""
    if research_only and frozen_selection is not None:
        raise ValueError("research_only 与 frozen_selection 不能同时使用")
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    pair = _freqai_pair(symbol)
    requested_threads = max(1, int(threads))
    resolved_config = _resolve_training_config(
        config,
        strategy=strategy,
        trials=trials,
        threads=requested_threads,
    )
    if history_days is not None:
        if config is not None and "history_days" in config and config["history_days"] != history_days:
            raise ValueError("训练区间与实验配置不一致")
        resolved_config["history_days"] = validate_history_days(history_days)
    elif config is None:
        # Keep the original low-level API and pre-range checkpoints compatible.
        resolved_config["history_days"] = "full"
    days = resolved_config["history_days"]
    worker_threads = max(
        1,
        min(int(resolved_config["resources"]["threads"]), requested_threads),
    )
    search_cfg = copy.deepcopy(resolved_config["search"])
    n_trials = int(search_cfg["strategy_trials"])
    xgb_trials = {
        "B": int(search_cfg["xgb_trials"]["B"]),
        "S": int(search_cfg["xgb_trials"]["S"]),
    }
    seed = int(search_cfg["seed"])
    feature_cfg = copy.deepcopy(resolved_config["features"])
    allowed_windows = list(resolved_config["windows"])
    strategy_specs = copy.deepcopy(resolved_config["strategy_params"])
    fixed_params = {
        name: int(value)
        for name, value in strategy_specs.items()
        if not isinstance(value, dict)
    }
    strategy_ranges = {
        name: (
            int(value["min"]),
            int(value["max"]),
            int(value.get("step", 1)),
        )
        for name, value in strategy_specs.items()
        if isinstance(value, dict)
    }
    xgb_specs = copy.deepcopy(resolved_config["xgb"])
    feature_mode = feature_cfg["czsc"]
    ablation_mode = feature_cfg.get("ablation") == "auto"
    explicit_include = feature_cfg.get("include")
    if explicit_include is not None:
        include_has_czsc = any(is_czsc_feature(c) for c in explicit_include)
        if feature_mode == "auto":
            primary_use_czsc = include_has_czsc
        else:
            primary_use_czsc = bool(feature_mode)
    else:
        primary_use_czsc = True if feature_mode == "auto" else bool(feature_mode)

    frozen_mode = frozen_selection is not None
    deferred_sealed = (
        frozen_mode
        and research_boundary is not None
        and before_sealed is not None
    )

    default_label_mode = strategy_label_mode(strategy)
    spec = resolve_label_spec(default_label_mode, resolved_config.get("label"))
    label_mode = str(spec["label_version"])
    label_config = dict(spec["label_config"])
    acceptance_mode = str(spec["acceptance_mode"])
    purge_hours = int(spec["purge_hours"])
    opt_tier = str(selection_tier) if selection_tier is not None else (
        WAVE_DEFAULT_TIER if acceptance_mode == "wave" else DEFAULT_TIER
    )
    if opt_tier not in TIERS:
        raise ValueError("无效的研究选优档位")
    base_xgb_defaults = dict(
        WAVE_DEFAULT_XGB_PARAMS if acceptance_mode == "wave" else DEFAULT_XGB_PARAMS
    )
    xgb_effective_b = _xgb_effective_values(xgb_specs["B"], base_xgb_defaults)
    xgb_effective_s = _xgb_effective_values(xgb_specs["S"], base_xgb_defaults)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    checkpoint = _load_checkpoint(output_dir)
    is_resume = bool(checkpoint.get("data_cutoff"))
    if checkpoint.get("history_days", days) != days:
        raise ValueError("训练区间与断点记录不一致，请放弃断点后重新训练")
    checkpoint["history_days"] = days
    checkpoint.setdefault("version", output_dir.name)
    checkpoint.setdefault("symbol", symbol)
    checkpoint.setdefault("strategy", strategy)
    checkpoint["trials"] = n_trials
    checkpoint["threads"] = worker_threads
    checkpoint.setdefault("created", _now_ms())
    checkpoint.setdefault("stage", "init")
    checkpoint.setdefault("final_models", {})

    last_emitted_pct = 0.0

    def _report_progress(pct: float, message: str, *, stage: str | None = None, persist: bool = False) -> None:
        nonlocal last_emitted_pct
        clamped = float(max(0.0, min(1.0, pct)))
        if clamped < last_emitted_pct:
            clamped = last_emitted_pct
        last_emitted_pct = clamped
        if stage is not None:
            checkpoint["stage"] = stage
        checkpoint["progress"] = round(clamped * 100.0, 2)
        checkpoint["message"] = message
        if persist:
            _save_checkpoint(output_dir, checkpoint)
        _emit_progress(progress, clamped, message)

    init_pct = max(0.02, min(0.95, float(checkpoint.get("progress") or 0.0) / 100.0)) if is_resume else 0.02
    research_input_mode = research_only or deferred_sealed
    if research_input_mode:
        init_message = (
            "Resuming research from checkpoint and verifying frozen research OHLCV range"
            if is_resume
            else "Normalizing research OHLCV within the research boundary"
        )
    else:
        init_message = (
            "Resuming from checkpoint and verifying frozen OHLCV range"
            if is_resume
            else "Normalizing OHLCV and reserving past 1-year sealed set"
        )
    _report_progress(init_pct, init_message, stage=str(checkpoint.get("stage") or "init"))

    if research_input_mode:
        raw_norm = normalize_ohlcv_frame(frame)
        if research_boundary is not None:
            boundary = _parse_utc_timestamp(research_boundary, "research_boundary")
        elif raw_norm.empty:
            boundary = None
        else:
            boundary = raw_norm["date"].iloc[-1] + STEP
        if boundary is not None and not raw_norm.empty:
            research_pool = raw_norm.loc[raw_norm["date"] < boundary].reset_index(drop=True)
        else:
            research_pool = raw_norm
        saved_boundary = checkpoint.get("research_boundary")
        if saved_boundary is not None:
            saved_ts = _parse_utc_timestamp(saved_boundary, "checkpoint.research_boundary")
            if boundary is None or saved_ts != boundary:
                raise ValueError("研究数据边界与断点记录不一致，请放弃断点后重新研究。")
        else:
            checkpoint["research_boundary"] = boundary.isoformat() if boundary is not None else None
        if not is_resume:
            research_pool = training_history(research_pool, days, research_boundary=boundary)
        clean_frame = _apply_data_cutoff(research_pool, checkpoint)
        research_df = clean_frame
        sealed_df = clean_frame.iloc[0:0].copy()
        research_start = research_df["date"].iloc[0] if not research_df.empty else None
        research_end = research_df["date"].iloc[-1] if not research_df.empty else None
        sealed_start = boundary
        split = {
            "research": research_df,
            "sealed": sealed_df,
            "data_start": research_start,
            "data_end": research_end,
            "sealed_start": sealed_start,
            "sealed_end": None,
            "research_start": research_start,
            "research_end": research_end,
        }
        folds = (
            build_rolling_folds(
                research_start, sealed_start, min_train=ONE_YEAR, val_span=THREE_MONTHS
            )
            if research_start is not None and sealed_start is not None and not research_df.empty
            else []
        )
        insufficient = clean_frame.empty or research_df.empty or not folds
    else:
        normalized = normalize_ohlcv_frame(frame)
        if not is_resume:
            normalized = training_history(normalized, days)
        clean_frame = _apply_data_cutoff(normalized, checkpoint)
        if not clean_frame.date.diff().iloc[1:].eq(STEP).all():
            raise ValueError("所选训练区间存在行情缺口，请先补齐 15 分钟数据")
        split = split_research_and_sealed(clean_frame, sealed_span=ONE_YEAR)
        research_df = split["research"]
        sealed_df = split["sealed"]
        research_start = split["research_start"]
        sealed_start = split["sealed_start"]
        folds = (
            build_rolling_folds(
                research_start, sealed_start, min_train=ONE_YEAR, val_span=THREE_MONTHS
            )
            if not research_df.empty and not sealed_df.empty
            else []
        )
        insufficient = clean_frame.empty or research_df.empty or sealed_df.empty or not folds

    if insufficient:
        if research_input_mode:
            avail_days = (
                (research_df["date"].iloc[-1] - research_df["date"].iloc[0]).total_seconds() / 86400.0
                if not research_df.empty
                else 0.0
            )
            req_days = float((ONE_YEAR + THREE_MONTHS).days)
            missing_days = max(0.0, req_days - avail_days)
            reason = (
                f"Insufficient history for research rolling validation (min 1y train + 3mo val): "
                f"available {avail_days:.1f}d ({len(research_df)} bars) < required {req_days:.0f}d "
                f"(missing ~{missing_days:.1f}d / {int(round(missing_days * 96))} 15m bars)."
            )
            empty_xgb = {
                side: _xgb_effective_values(xgb_specs[side], base_xgb_defaults)
                for side in ("B", "S")
            }
            report = _research_report_payload(
                output_dir=output_dir,
                symbol=symbol,
                strategy=strategy,
                label_mode=label_mode,
                label_config=label_config,
                acceptance_mode=acceptance_mode,
                purge_hours=purge_hours,
                versions=_runtime_versions(),
                resolved_config=resolved_config,
                feature_cfg=feature_cfg,
                feature_columns=[],
                chosen_use_czsc=primary_use_czsc if isinstance(feature_mode, bool) else False,
                chosen_window={"B": None, "S": None},
                best_params={},
                xgb_by_side=empty_xgb,
                search_cfg=search_cfg,
                optuna_trials_requested=0,
                optuna_trials_completed=0,
                optuna_best_value=None,
                folds=[],
                ordered_folds=[],
                common_fold_ids=[],
                rolling_metrics=empty_metrics(acceptance_mode),
                window_cmp=_skipped_window_comparison(
                    reason, acceptance_mode, windows=allowed_windows
                ),
                czsc_cmp=_skipped_czsc_comparison(reason, acceptance_mode),
                research_start=research_start,
                research_end=research_end if research_input_mode else (
                    research_df["date"].iloc[-1] if not research_df.empty else None
                ),
                research_bars=int(len(research_df)),
                sealed_start=sealed_start,
                reason=reason,
            )
            _atomic_write_json(output_dir / REPORT_FILENAME, report)
            _clear_checkpoint(output_dir)
            _emit_progress(progress, 1.0, reason)
            return to_json_safe(report)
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
            symbol=symbol,
            strategy=strategy,
            output=output_dir,
            split=split,
            reason=reason,
            label_mode=label_mode,
            label_config=label_config,
            resolved_config=resolved_config,
            feature_cfg=feature_cfg,
            frozen=frozen_mode,
        )
        _emit_progress(progress, 1.0, reason)
        return report

    _save_checkpoint(output_dir, checkpoint)

    if frozen_mode:
        return _run_frozen_training(
            symbol=symbol,
            strategy=strategy,
            pair=pair,
            output_dir=output_dir,
            resolved_config=resolved_config,
            frozen_selection=frozen_selection or {},
            research_df=research_df,
            sealed_df=sealed_df,
            clean_frame=clean_frame,
            research_start=research_start,
            sealed_start=sealed_start,
            folds=folds,
            worker_threads=worker_threads,
            seed=seed,
            label_mode=label_mode,
            label_config=label_config,
            acceptance_mode=acceptance_mode,
            purge_hours=purge_hours,
            opt_tier=opt_tier,
            checkpoint=checkpoint,
            progress=progress,
            before_sealed=before_sealed,
            deferred_sealed=deferred_sealed,
        )

    eligibility, common_fold_ids = summarize_window_eligibility(
        folds,
        research_start,
        sealed_start,
        windows=allowed_windows,
    )
    common_folds = [f for f in folds if f["fold_index"] in common_fold_ids]
    optuna_folds = common_folds if len(common_folds) >= 2 else folds[-min(4, len(folds)) :]

    analyze_cache: dict[tuple[bool, tuple[tuple[str, int], ...]], pd.DataFrame] = {}
    storage: optuna.storages.RDBStorage | None = _open_optuna_storage(output_dir)
    completed_trials = 0
    optuna_best_value: float | None = None
    best_params: dict[str, int] = {}
    window_cmp: dict[str, Any] = {}
    chosen_window: dict[str, Any] = {"B": None, "S": None}
    czsc_cmp: dict[str, Any] = {}
    feature_ablation: dict[str, Any] = {}
    ablated_feature_cols: list[str] | None = None
    chosen_use_czsc = primary_use_czsc
    xgb_by_side: dict[str, dict[str, Any]] = {}
    ordered_folds: list[dict[str, Any]] = []
    rolling_metrics: dict[str, Any] = {}
    sealed_metrics: dict[str, Any] | None = None
    sides_info: dict[str, dict[str, Any]] = {}
    chosen_research_analyzed: pd.DataFrame | None = None
    chosen_feature_cols: list[str] | None = None

    try:
        saved_search = checkpoint.get("strategy_search")
        if isinstance(saved_search, dict) and saved_search.get("done"):
            best_params = {str(k): int(v) for k, v in (saved_search.get("best_params") or {}).items()}
            raw_best = saved_search.get("optuna_best_value")
            optuna_best_value = float(raw_best) if raw_best is not None else None
            completed_trials = int(saved_search.get("completed_trials") or 0)
            _report_progress(0.45, f"Restored Optuna search ({completed_trials}/{n_trials} trials)", stage="compare_windows")
        else:
            checkpoint["stage"] = "optuna_strategy"

            def _on_strategy_trial(done_count: int, frac: float, msg: str) -> None:
                checkpoint["stage"] = "optuna_strategy"
                checkpoint["progress"] = round(float(max(0.0, min(1.0, frac))) * 100.0, 2)
                checkpoint["message"] = msg
                checkpoint["strategy_search"] = {
                    "done": False,
                    "completed_trials": done_count,
                }
                _save_checkpoint(output_dir, checkpoint)

            best_params, optuna_best_value, completed_trials = _run_optuna_strategy_search(
                research_df,
                optuna_folds,
                symbol=symbol,
                pair=pair,
                strategy=strategy,
                space=strategy_ranges,
                n_trials=n_trials,
                worker_threads=worker_threads,
                research_start=research_start,
                progress=lambda p, m: _report_progress(p, m, stage="optuna_strategy"),
                analyze_cache=analyze_cache,
                storage=storage,
                on_trial_complete=_on_strategy_trial,
                label_mode=label_mode,
                label_config=label_config,
                acceptance_mode=acceptance_mode,
                opt_tier=opt_tier,
                purge_hours=purge_hours,
                base_xgb=base_xgb_defaults,
                base_xgb_b=xgb_effective_b,
                base_xgb_s=xgb_effective_s,
                fixed_params=fixed_params,
                seed=seed,
                use_czsc=primary_use_czsc,
                feature_cfg=feature_cfg,
                count_failed=config is not None,
                search_window=("full" if "full" in allowed_windows else allowed_windows[0]) if config is not None else None,
            )
            checkpoint["strategy_search"] = {
                "done": True,
                "best_params": dict(best_params),
                "optuna_best_value": optuna_best_value,
                "completed_trials": completed_trials,
            }
            _report_progress(
                0.48,
                f"Optuna tuning complete ({completed_trials}/{n_trials})",
                stage="compare_windows",
                persist=True,
            )

        params_arg = best_params if best_params else None

        saved_win = checkpoint.get("window_comparison")
        if isinstance(saved_win, dict) and saved_win.get("done"):
            window_cmp = saved_win["window_cmp"]
            chosen_window = saved_win["chosen_window"]
            _report_progress(0.65, "Restored history window comparison", stage="compare_czsc")
        else:
            _report_progress(
                0.50,
                "Comparing configured history windows on common folds",
                stage="compare_windows",
                persist=True,
            )
            analyzed_windows = _analyze_cached(
                analyze_cache, research_df, symbol, strategy, use_czsc=primary_use_czsc, params=params_arg
            )
            window_cmp, chosen_window = _compare_windows(
                analyzed_windows,
                common_folds,
                eligibility,
                pair=pair,
                worker_threads=worker_threads,
                research_start=research_start,
                label_mode=label_mode,
                label_config=label_config,
                acceptance_mode=acceptance_mode,
                opt_tier=opt_tier,
                purge_hours=purge_hours,
                base_xgb=base_xgb_defaults,
                base_xgb_b=xgb_effective_b,
                base_xgb_s=xgb_effective_s,
                windows=allowed_windows,
                feature_cfg=feature_cfg,
                seed=seed,
            )
            checkpoint["window_comparison"] = {
                "done": True,
                "window_cmp": window_cmp,
                "chosen_window": chosen_window,
            }
            _report_progress(
                0.64,
                "History window comparison complete",
                stage="compare_czsc",
                persist=True,
            )

        saved_ablation = checkpoint.get("feature_ablation")
        saved_czsc = checkpoint.get("czsc_comparison")
        if ablation_mode:
            if isinstance(saved_ablation, dict) and saved_ablation.get("done"):
                feature_ablation = saved_ablation.get("ablation") or {}
                ablated_feature_cols = list(saved_ablation.get("chosen_feature_cols") or []) or None
                chosen_use_czsc = bool(saved_ablation.get("chosen_use_czsc", primary_use_czsc))
                czsc_cmp = (
                    saved_czsc.get("czsc_cmp")
                    if isinstance(saved_czsc, dict) and saved_czsc.get("done")
                    else _skipped_czsc_comparison(
                        "Auto feature ablation enabled; see feature_ablation.",
                        acceptance_mode,
                    )
                )
                _report_progress(0.72, "Restored auto feature ablation", stage="refine_xgb")
            else:
                _report_progress(
                    0.65,
                    "Running automated feature ablation on common rolling folds",
                    stage="compare_czsc",
                    persist=True,
                )
                analyzed_pool = _analyze_cached(
                    analyze_cache,
                    research_df,
                    symbol,
                    strategy,
                    use_czsc=primary_use_czsc,
                    params=params_arg,
                )
                feature_ablation, ablated_feature_cols, chosen_use_czsc = _run_feature_ablation(
                    analyzed_pool,
                    common_folds,
                    chosen_window,
                    pair=pair,
                    worker_threads=worker_threads,
                    research_start=research_start,
                    label_mode=label_mode,
                    label_config=label_config,
                    acceptance_mode=acceptance_mode,
                    opt_tier=opt_tier,
                    purge_hours=purge_hours,
                    base_xgb=base_xgb_defaults,
                    base_xgb_b=xgb_effective_b,
                    base_xgb_s=xgb_effective_s,
                    feature_cfg=feature_cfg,
                    seed=seed,
                )
                czsc_cmp = _skipped_czsc_comparison(
                    "Auto feature ablation selected optimal feature subset; see feature_ablation.",
                    acceptance_mode,
                )
                if "pool_all" in feature_ablation and feature_ablation["pool_all"].get("use_czsc"):
                    czsc_cmp["on"] = {
                        **feature_ablation["pool_all"],
                        "use_czsc": True,
                    }
                if "without_czsc" in feature_ablation:
                    czsc_cmp["off"] = {
                        **feature_ablation["without_czsc"],
                        "use_czsc": False,
                    }
                checkpoint["feature_ablation"] = {
                    "done": True,
                    "ablation": feature_ablation,
                    "chosen_feature_cols": list(ablated_feature_cols),
                    "chosen_use_czsc": chosen_use_czsc,
                }
                checkpoint["czsc_comparison"] = {
                    "done": True,
                    "czsc_cmp": czsc_cmp,
                    "chosen_use_czsc": chosen_use_czsc,
                }
                _report_progress(
                    0.71,
                    f"Auto feature ablation complete ({len(ablated_feature_cols)} features selected)",
                    stage="refine_xgb",
                    persist=True,
                )
        elif isinstance(saved_czsc, dict) and saved_czsc.get("done"):
            czsc_cmp = saved_czsc["czsc_cmp"]
            chosen_use_czsc = bool(saved_czsc["chosen_use_czsc"])
            _report_progress(0.72, "Restored CZSC on/off comparison", stage="refine_xgb")
        elif feature_mode == "auto" and explicit_include is None:
            _report_progress(
                0.65,
                "Comparing CZSC on/off on common rolling folds",
                stage="compare_czsc",
                persist=True,
            )
            analyzed_on = _analyze_cached(
                analyze_cache, research_df, symbol, strategy, use_czsc=True, params=params_arg
            )
            analyzed_off = _analyze_cached(
                analyze_cache, research_df, symbol, strategy, use_czsc=False, params=params_arg
            )
            czsc_cmp, chosen_use_czsc = _compare_czsc(
                analyzed_on,
                analyzed_off,
                common_folds,
                chosen_window,
                pair=pair,
                worker_threads=worker_threads,
                research_start=research_start,
                label_mode=label_mode,
                label_config=label_config,
                acceptance_mode=acceptance_mode,
                opt_tier=opt_tier,
                purge_hours=purge_hours,
                base_xgb=base_xgb_defaults,
                base_xgb_b=xgb_effective_b,
                base_xgb_s=xgb_effective_s,
                feature_cfg=feature_cfg,
                seed=seed,
            )
            checkpoint["czsc_comparison"] = {
                "done": True,
                "czsc_cmp": czsc_cmp,
                "chosen_use_czsc": chosen_use_czsc,
            }
            _report_progress(
                0.71,
                "CZSC comparison complete",
                stage="refine_xgb",
                persist=True,
            )
        else:
            chosen_use_czsc = bool(primary_use_czsc)
            skip_msg = (
                "Explicit feature whitelist provided; CZSC inferred from whitelist."
                if explicit_include is not None
                else f"CZSC fixed to {'on' if chosen_use_czsc else 'off'} by configuration; comparison skipped."
            )
            czsc_cmp = _skipped_czsc_comparison(skip_msg, acceptance_mode)
            checkpoint["czsc_comparison"] = {
                "done": True,
                "czsc_cmp": czsc_cmp,
                "chosen_use_czsc": chosen_use_czsc,
            }
            _report_progress(
                0.71,
                "Feature set fixed by configuration; comparison skipped",
                stage="refine_xgb",
                persist=True,
            )

        saved_xgb = checkpoint.get("xgb_refinement")
        saved_folds = checkpoint.get("rolling_folds")
        saved_final = checkpoint.get("final_models") if isinstance(checkpoint.get("final_models"), dict) else {}

        need_xgb = not (isinstance(saved_xgb, dict) and saved_xgb.get("done"))
        need_folds = not (isinstance(saved_folds, dict) and saved_folds.get("done"))
        need_fit = any(
            not (isinstance(saved_final.get(s), dict) and saved_final[s].get("done"))
            for s in ("B", "S")
        )

        if need_xgb or need_folds or need_fit:
            chosen_research_analyzed = _analyze_cached(
                analyze_cache,
                research_df,
                symbol,
                strategy,
                use_czsc=chosen_use_czsc,
                params=params_arg,
            )
            if ablated_feature_cols is not None:
                chosen_feature_cols = list(ablated_feature_cols)
            else:
                chosen_feature_cols = _select_feature_columns(
                    chosen_research_analyzed, feature_cfg, strict=True
                )

        if not need_xgb:
            xgb_by_side = saved_xgb["xgb_by_side"]
            _report_progress(0.80, "Restored per-side XGBoost parameters", stage="collect_folds")
        else:
            xgb_by_side = _refine_xgb_per_side(
                chosen_research_analyzed,
                folds,
                eligibility,
                chosen_window,
                pair=pair,
                feature_cols=chosen_feature_cols,
                worker_threads=worker_threads,
                research_start=research_start,
                progress=lambda p, m: _report_progress(p, m, stage="refine_xgb"),
                storage=storage,
                label_mode=label_mode,
                label_config=label_config,
                acceptance_mode=acceptance_mode,
                opt_tier=opt_tier,
                purge_hours=purge_hours,
                xgb_specs=xgb_specs,
                xgb_trials=xgb_trials,
                seed=seed,
                count_failed=config is not None,
            )
            checkpoint["xgb_refinement"] = {
                "done": True,
                "xgb_by_side": xgb_by_side,
            }
            _report_progress(
                0.79,
                "XGBoost parameter refinement complete",
                stage="collect_folds",
                persist=True,
            )

        if not need_folds:
            ordered_folds = saved_folds["ordered_folds"]
            rolling_metrics = saved_folds["rolling_metrics"]
            _report_progress(0.86, "Restored full rolling fold metrics", stage="fit_final")
        else:
            _report_progress(
                0.80,
                "Collecting full rolling fold metrics",
                stage="collect_folds",
                persist=True,
            )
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
                label_mode=label_mode,
                label_config=label_config,
                acceptance_mode=acceptance_mode,
                purge_hours=purge_hours,
                seed=seed,
            )
            checkpoint["rolling_folds"] = {
                "done": True,
                "ordered_folds": ordered_folds,
                "rolling_metrics": rolling_metrics,
            }
            _report_progress(
                0.85,
                "Rolling fold metrics complete",
                stage="fit_final",
                persist=True,
            )

        if chosen_feature_cols is None:
            if ablated_feature_cols is not None:
                chosen_feature_cols = list(ablated_feature_cols)
            else:
                for side_key in ("B", "S"):
                    entry = saved_final.get(side_key)
                    if isinstance(entry, dict):
                        feats = (entry.get("info") or {}).get("features")
                        if isinstance(feats, list) and feats:
                            chosen_feature_cols = list(feats)
                            break
        if chosen_feature_cols is None:
            chosen_feature_cols = []

        if research_only:
            report = _research_report_payload(
                output_dir=output_dir,
                symbol=symbol,
                strategy=strategy,
                label_mode=label_mode,
                label_config=label_config,
                acceptance_mode=acceptance_mode,
                purge_hours=purge_hours,
                versions=_runtime_versions(),
                resolved_config=resolved_config,
                feature_cfg=feature_cfg,
                feature_columns=chosen_feature_cols,
                chosen_use_czsc=chosen_use_czsc,
                chosen_window=chosen_window,
                best_params=best_params,
                xgb_by_side=xgb_by_side,
                search_cfg=search_cfg,
                optuna_trials_requested=n_trials,
                optuna_trials_completed=completed_trials,
                optuna_best_value=optuna_best_value,
                folds=folds,
                ordered_folds=ordered_folds,
                common_fold_ids=common_fold_ids,
                rolling_metrics=rolling_metrics,
                window_cmp=window_cmp,
                czsc_cmp=czsc_cmp,
                feature_ablation=feature_ablation or None,
                research_start=research_start,
                research_end=research_df["date"].iloc[-1] if not research_df.empty else None,
                research_bars=int(len(research_df)),
                sealed_start=sealed_start,
            )
            _atomic_write_json(output_dir / REPORT_FILENAME, report)
            _clear_checkpoint(output_dir)
            _emit_progress(progress, 1.0, "Research report complete (sealed holdout untouched)")
            return to_json_safe(report)

        _report_progress(
            0.86,
            "Fitting final calibrated models on pre-sealed research history",
            stage="fit_final",
            persist=True,
        )

        def _on_side_done(side_key: str, side_payload: dict[str, Any]) -> None:
            fm = checkpoint.setdefault("final_models", {})
            fm[side_key] = {"done": True, "info": side_payload}
            pct_side = 0.89 if side_key == "B" else 0.92
            _report_progress(pct_side, f"Final calibrated model saved for side {side_key}", stage="fit_final", persist=True)

        # If a saved trained bundle is corrupted on disk, ensure analyzed research is available.
        if chosen_research_analyzed is None:
            for s in ("B", "S"):
                entry = saved_final.get(s)
                if isinstance(entry, dict) and entry.get("done"):
                    info_s = entry.get("info") or {}
                    if info_s.get("status") == "trained" and _load_side_bundle(output_dir, s, info_s) is None:
                        chosen_research_analyzed = _analyze_cached(
                            analyze_cache,
                            research_df,
                            symbol,
                            strategy,
                            use_czsc=chosen_use_czsc,
                            params=params_arg,
                        )
                        chosen_feature_cols = (
                            list(ablated_feature_cols)
                            if ablated_feature_cols is not None
                            else _select_feature_columns(
                                chosen_research_analyzed, feature_cfg, strict=True
                            )
                        )
                        break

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
            saved_final_models=saved_final,
            on_side_complete=_on_side_done,
            label_mode=label_mode,
            label_config=label_config,
            acceptance_mode=acceptance_mode,
            purge_hours=purge_hours,
            seed=seed,
        )

        if before_sealed is not None:
            _invoke_before_sealed(before_sealed, output_dir)

        _report_progress(
            0.93,
            "Evaluating frozen models on untouched 1-year sealed holdout",
            stage="sealed_eval",
            persist=True,
        )
        sealed_metrics = _evaluate_sealed_holdout(
            clean_frame,
            final_bundles,
            sides_info,
            symbol=symbol,
            strategy=strategy,
            chosen_use_czsc=chosen_use_czsc,
            params_arg=params_arg,
            sealed_start=sealed_start,
            label_mode=label_mode,
            label_config=label_config,
            acceptance_mode=acceptance_mode,
            rolling_metrics=rolling_metrics,
        )
    finally:
        _dispose_optuna_storage(storage)

    feature_cols_for_report = list(chosen_feature_cols or [])
    if not feature_cols_for_report:
        for side_key in ("B", "S"):
            feats = (sides_info.get(side_key) or {}).get("features")
            if isinstance(feats, list) and feats:
                feature_cols_for_report = list(feats)
                break

    details = _build_details_summary(
        symbol=symbol,
        chosen_use_czsc=chosen_use_czsc,
        chosen_window=chosen_window,
        sides_info=sides_info,
        sealed_metrics=sealed_metrics or empty_metrics(acceptance_mode),
        window_cmp=window_cmp,
        summary_tier=opt_tier,
    )

    versions = _runtime_versions()
    manifest = _compose_manifest(
        output_dir=output_dir,
        label_mode=label_mode,
        label_config=label_config,
        acceptance_mode=acceptance_mode,
        versions=versions,
        symbol=symbol,
        pair=pair,
        strategy=strategy,
        chosen_use_czsc=chosen_use_czsc,
        best_params=best_params,
        sides_info=sides_info,
        resolved_config=resolved_config,
        feature_cfg=feature_cfg,
        feature_columns=feature_cols_for_report,
        frozen=False,
    )

    selection = _selection_payload(
        chosen_use_czsc=chosen_use_czsc,
        chosen_window=chosen_window,
        best_params=best_params,
        xgb_by_side=xgb_by_side,
        feature_cfg=feature_cfg,
        feature_columns=feature_cols_for_report,
        search_cfg=search_cfg,
        optuna_trials_requested=n_trials,
        optuna_trials_completed=completed_trials,
        optuna_best_value=optuna_best_value,
        frozen=False,
        rolling_metrics=rolling_metrics,
    )

    rolling_validation_payload: dict[str, Any] = {
        "total_folds": len(folds),
        "common_fold_indices": common_fold_ids,
        "metrics": rolling_metrics,
        "window_comparison": window_cmp,
        "czsc_comparison": czsc_cmp,
        "feature_columns": feature_cols_for_report,
    }
    if feature_ablation:
        rolling_validation_payload["feature_ablation"] = feature_ablation

    report = {
        "schema_version": SCHEMA_VERSION,
        "model_version": output_dir.name,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": label_mode,
        "label_config": copy.deepcopy(label_config),
        "acceptance_mode": acceptance_mode,
        "versions": versions,
        "symbol": symbol,
        "strategy": strategy,
        "use_czsc": chosen_use_czsc,
        "params": best_params,
        "config": copy.deepcopy(resolved_config),
        "features": copy.deepcopy(feature_cfg),
        "feature_columns": feature_cols_for_report,
        "mode": "full",
        "frozen": False,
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
            "purge_hours": purge_hours,
        },
        "selection": selection,
        "sides": sides_info,
        "folds": ordered_folds,
        "rolling_validation": rolling_validation_payload,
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
    _clear_checkpoint(output_dir)
    _emit_progress(progress, 1.0, "Training and sealed validation complete")
    return to_json_safe(report)


def _load_side_bundle(output_dir: Path, side: str, side_meta: dict[str, Any]) -> dict[str, Any] | None:
    """Load only native CPU XGBoost JSON and versioned numeric inference metadata."""
    if side_meta.get("status") != "trained":
        return None
    expected = f"side_{side}/{INFERENCE_FILE}"
    if side_meta.get("model_file") != expected:
        raise ValueError("旧模型推理格式已不再支持，请清理旧模型并重新训练")
    side_dir = Path(output_dir) / f"side_{side}"
    if side_dir.is_symlink() or side_dir.resolve().parent != Path(output_dir).resolve():
        raise ValueError("模型推理目录路径不安全")
    classifier = PortableClassifier(side_dir)
    if side_meta.get("features") is not None and side_meta["features"] != classifier.feature_cols:
        raise ValueError("manifest.json 与可移植模型特征列表不一致")
    return {"calibrator": classifier, "feature_cols": classifier.feature_cols}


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
    if manifest.get("engine_version") != MODEL_ENGINE_VERSION or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("模型推理格式不兼容，请清理旧模型并重新训练")
    use_czsc = bool(manifest.get("use_czsc", True))
    params = manifest.get("params") or None

    analyzed = analyze(frame, symbol, strategy, use_czsc=use_czsc, params=params).copy()
    sides_meta = manifest.get("sides", {})

    for side in ("B", "S"):
        bundle = _load_side_bundle(output_dir, side, sides_meta.get(side, {}))
        analyzed["prob_" + side] = _score_candidates_with_bundle(analyzed, side, bundle)

    return analyzed
