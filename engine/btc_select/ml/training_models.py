"""FreqAI/XGBoost model adapter, calibration, features, and parameter sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.prediction_models.XGBoostClassifier import XGBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin

from .experiment_config import XGB_PARAM_ORDER, XGB_PARAM_SPECS
from .portable_model import INFERENCE_FILE, PortableClassifier

SIDE_CONFIG: dict[str, dict[str, str]] = {
    "B": {"signal_col": "enter_long", "label_col": "label_B"},
    "S": {"signal_col": "enter_short", "label_col": "label_S"},
}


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

    def fit(self, X: Any, y: Any = None) -> _FreqAIXGBAdapter:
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

    def fit_from_probs(self, p_raw: np.ndarray, y: np.ndarray) -> _MonotonicPlattCalibrator:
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


def _feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric %-prefixed FreqAI feature column names in deterministic order."""
    cols: list[str] = []
    for col in df.columns:
        if isinstance(col, str) and col.startswith("%") and not col.startswith("%%"):
            if pd.api.types.is_numeric_dtype(df[col]):
                cols.append(col)
    return cols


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
