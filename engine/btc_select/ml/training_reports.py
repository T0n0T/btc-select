"""Training report schemas, checkpoints, Optuna storage, and manifest helpers."""

from __future__ import annotations

import copy
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

import optuna
import pandas as pd
import sklearn
import xgboost
from freqtrade import __version__ as FREQTRADE_VERSION

from . import experiment_config
from .experiment_config import DEFAULT_XGB_PARAMS, XGB_PARAM_ORDER
from .signals import LABEL_VERSION, resolve_label_spec
from .training_models import _cast_xgb_param_value
from .validation import DEFAULT_TIER, WINDOW_SPECS, empty_metrics, to_json_safe

SCHEMA_VERSION = 1
CHECKPOINT_SCHEMA_VERSION = 1
MODEL_ENGINE_VERSION = "freqai-xgb-portable-v1"
MANIFEST_FILENAME = "manifest.json"
REPORT_FILENAME = "report.json"
CHECKPOINT_FILENAME = "checkpoint.json"
OPTUNA_DB_FILENAME = "optuna.sqlite3"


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


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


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


def _discrete_space_size(ranges: dict[str, tuple[int, int, int]]) -> int:
    total = 1
    for lo, hi, step in ranges.values():
        count = ((hi - lo) // max(1, step)) + 1
        total *= max(1, count)
        if total > 1_000_000:
            return total
    return total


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


def _normalize_frozen_selection(
    frozen_selection: dict[str, Any],
    resolved_config: dict[str, Any],
    *,
    strategy: str,
    info_fn: Callable[[str], dict[str, Any]],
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
            info_fn=info_fn,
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
