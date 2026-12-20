"""Whitelisted research-report projection and baseline/candidate comparison.

Standard-library only: the research report API must run without the training
stack. Sealed-holdout metrics, raw logs, and filesystem paths are never emitted.
"""

from __future__ import annotations

import math
import numbers
import re
from datetime import datetime, timezone
from typing import Any

TIERS = (50, 55, 60, 65, 70, 75, 80)
TIER_KEYS = tuple(str(tier) for tier in TIERS)
WINDOW_NAMES = ("1y", "2y", "3y", "full")
PACKAGE_VERSION_KEYS = ("freqtrade", "xgboost", "sklearn", "optuna", "czsc", "pandas", "numpy", "python", "engine")
DEFAULT_MIN_ALERTS = 30
DAYS_PER_MONTH = 30.4375
WILSON_Z = 1.959963984540054

XGB_PARAM_KEYS = (
    "n_estimators", "max_depth", "learning_rate", "min_child_weight",
    "subsample", "colsample_bytree", "reg_lambda",
)
RANGE_KEYS = ("min", "max", "step", "log")
CONFIG_KEYS = (
    "schema_version", "study_id", "parent_run_id", "hypothesis", "strategy", "label_version",
    "acceptance_mode", "rules_version", "tier", "seed", "features", "history_days", "windows", "xgb",
    "search", "resources", "params", "strategy_params", "use_czsc",
)
SEARCH_KEYS = ("strategy_trials", "xgb_trials", "seed")
RESOURCE_KEYS = ("threads", "max_runtime_seconds", "memory_mb", "max_memory_mb", "disk_bytes", "max_disk_bytes")
METRIC_INT_KEYS = ("hits", "total", "min_alerts")
METRIC_NUMBER_KEYS = (
    "rate", "low", "high", "avg_return", "total_return", "rr", "profit_factor", "max_drawdown",
)
METRIC_KEYS = (
    "hits", "total", "rate", "low", "high", "passed", "min_alerts", "acceptance_mode",
    "avg_return", "total_return", "rr", "profit_factor", "max_drawdown",
)
METRIC_OPTIONAL_INT_KEYS = ("brier_samples", "dedup_alerts")
METRIC_OPTIONAL_NUMBER_KEYS = ("brier", "alerts_per_month")
SIDE_RECORD_KEYS = (
    "fold_index", "train_start", "train_end", "fit_start", "fit_end", "cal_start", "cal_end",
    "val_start", "val_end", "window", "status", "reason", "fit_samples", "cal_samples",
    "calibration_mode", "val_candidates", "val_labeled_candidates",
)
SIDE_INT_KEYS = ("fold_index", "fit_samples", "cal_samples", "val_candidates", "val_labeled_candidates")
SIDE_TS_KEYS = ("train_start", "train_end", "fit_start", "fit_end", "cal_start", "cal_end", "val_start", "val_end")
SELECTION_KEYS = (
    "chosen_use_czsc", "chosen_window", "best_params", "xgb_params",
    "optuna_trials_requested", "optuna_trials_completed", "optuna_best_value",
    "strategy", "strategy_params", "strategy_trials_requested", "strategy_trials_completed",
    "strategy_best_value", "chosen_features", "feature_selection", "seed", "history",
    "features", "feature_columns", "search", "frozen", "rolling_metrics",
)
SELECTION_INT_KEYS = (
    "optuna_trials_requested", "optuna_trials_completed",
    "strategy_trials_requested", "strategy_trials_completed", "seed",
)
SELECTION_NUMBER_KEYS = ("optuna_best_value", "strategy_best_value")
HISTORY_KEYS = (
    "stage", "trial", "params", "value", "status", "reason", "seed",
    "started_at", "finished_at", "selected",
)
WINDOW_CMP_KEYS = (
    "status", "reason", "required_days", "eligible_folds", "common_folds_evaluated",
    "common_metrics", "calibration_brier",
)
CZSC_CMP_KEYS = (
    "status", "reason", "use_czsc", "folds_evaluated", "metrics", "calibration_brier",
    "candidates", "alerts_70", "alerts_target", "feature_count",
)
TOP_LEVEL_META_KEYS = (
    "schema_version", "protocol_version", "engine_version", "engine", "strategy",
    "strategy_digest", "snapshot_digest", "snapshot_id", "symbol", "label_version",
    "acceptance_mode", "tier", "rules_version", "use_czsc", "status",
    "started_at", "finished_at", "duration_seconds",
)
TOP_LEVEL_INT_KEYS = ("schema_version", "protocol_version")
TOP_LEVEL_NUMBER_KEYS = ("duration_seconds",)
REDACTED = "<path>"
_PATH_PATTERNS = (
    re.compile(r"file://[^\s\"'<>]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\[^\s\"'<>]+"),
    re.compile(r"~[\\/][^\s\"'<>]+"),
    re.compile(r"(?<![\w:])/(?:[^\s/\"'<>]+/)+[^\s/\"'<>]*"),
    re.compile(
        r"(?<![\w:])/(?:home|tmp|var|usr|etc|opt|root|Users|mnt|data|app|private|run|proc|sys|dev)"
        r"(?:/[^\s\"'<>]*)?"
    ),
)


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        num = float(value)
        if math.isfinite(num) and num.is_integer():
            return int(num)
    return None


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        num = float(value)
        return num if math.isfinite(num) else None
    return None


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return bool(value) if type(value).__name__ == "bool_" else None


def _as_tier(value: Any) -> int | None:
    num = _as_int(value)
    if num is not None:
        return num
    if isinstance(value, str):
        text = value.strip().rstrip("%")
        if text.isdigit():
            return int(text)
    return None


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _ts_text(value: Any) -> str | None:
    dt = _parse_timestamp(value)
    if dt is None:
        return None
    return value.strip() if isinstance(value, str) else dt.isoformat()


def _safe_text(value: Any, max_len: int = 500) -> str | None:
    if not isinstance(value, str):
        return None
    text = "".join(ch if ch >= " " and ch != "\x7f" else " " for ch in value).strip()
    for pattern in _PATH_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text[: max_len - 3] + "..." if len(text) > max_len else text


def _short(value: Any, max_len: int = 120) -> str | None:
    return _safe_text(value, max_len) if isinstance(value, str) else None


def _safe_string_list(value: Any, max_len: int = 80, max_items: int = 200) -> list[str]:
    if not isinstance(value, list):
        return []
    return [text for item in value[:max_items] if (text := _safe_text(item, max_len))]


def _sanitize_number(value: Any) -> Any:
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, (float, numbers.Real)):
        num = float(value)
        return num if math.isfinite(num) else None
    return None


def _sanitize_range(raw: dict[str, Any]) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    for key in RANGE_KEYS:
        if key not in raw:
            continue
        if key == "log":
            if (flag := _as_bool(raw[key])) is not None:
                out[key] = flag
        else:
            num = _sanitize_number(raw[key])
            if num is not None and not isinstance(num, bool):
                out[key] = num
    return out or None


def _sanitize_param_map(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in sorted(raw, key=str):
        value = raw[key]
        if isinstance(value, dict):
            if (nested := _sanitize_range(value)) is not None:
                out[str(key)] = nested
        elif (clean := _sanitize_number(value)) is not None:
            out[str(key)] = clean
    return out


def _sanitize_xgb(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in XGB_PARAM_KEYS:
        if key not in raw:
            continue
        if isinstance(raw[key], dict):
            if (nested := _sanitize_range(raw[key])) is not None:
                out[key] = nested
        elif (num := _sanitize_number(raw[key])) is not None:
            out[key] = num
    return out


def _sanitize_xgb_by_side(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for side in ("B", "S"):
        if side in raw and (cleaned := _sanitize_xgb(raw[side])) is not None:
            out[side] = cleaned
    return out


def _sanitize_features(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for name in sorted(raw, key=str):
        if name not in ("czsc", "include", "exclude", "groups", "columns"):
            continue
        value = raw[name]
        if name == "czsc":
            if isinstance(value, bool):
                out[name] = value
            elif isinstance(value, str) and (text := _short(value, 40)) is not None:
                out[name] = text
        elif value is None and name in ("include", "exclude"):
            out[name] = None
        elif isinstance(value, list):
            out[name] = _safe_string_list(value)
    return out


def _sanitize_search(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in SEARCH_KEYS:
        if key not in raw:
            continue
        value = raw[key]
        if key == "xgb_trials":
            if isinstance(value, dict):
                trials = {side: num for side in ("B", "S") if side in value and (num := _as_int(value[side])) is not None and num >= 0}
                out[key] = trials
        elif (num := _as_int(value)) is not None and num >= 0:
            out[key] = num
    return out


def _sanitize_resources(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in RESOURCE_KEYS:
        if key in raw and (num := _sanitize_number(raw[key])) is not None and not isinstance(num, bool):
            out[key] = num
    return out


def _sanitize_config(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in CONFIG_KEYS:
        if key not in raw:
            continue
        value = raw[key]
        if key in ("schema_version", "seed"):
            if (num := _as_int(value)) is not None:
                out[key] = num
        elif key == "tier":
            if (num := _as_tier(value)) is not None:
                out[key] = num
        elif key in ("study_id", "parent_run_id", "strategy", "label_version", "acceptance_mode", "rules_version"):
            if (text := _short(value, 160)) is not None:
                out[key] = text
        elif key == "hypothesis":
            if (text := _safe_text(value, 2000)) is not None:
                out[key] = text
        elif key == "use_czsc":
            if (flag := _as_bool(value)) is not None:
                out[key] = flag
        elif key == "features":
            out[key] = _sanitize_features(value)
        elif key == "history_days":
            if value == "full" or (type(value) is int and value > 0):
                out[key] = value
        elif key == "windows":
            if isinstance(value, list):
                out[key] = [w for w in value if isinstance(w, str) and w in WINDOW_NAMES]
        elif key == "xgb":
            out[key] = _sanitize_xgb_by_side(value)
        elif key == "search":
            out[key] = _sanitize_search(value)
        elif key == "resources":
            out[key] = _sanitize_resources(value)
        elif key in ("params", "strategy_params"):
            out[key] = _sanitize_param_map(value)
    return out


def _sanitize_metric(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in METRIC_KEYS:
        if key in METRIC_INT_KEYS:
            out[key] = _as_int(raw.get(key))
        elif key in METRIC_NUMBER_KEYS:
            out[key] = _as_float(raw.get(key))
        elif key == "passed":
            out[key] = _as_bool(raw.get(key))
        elif key == "acceptance_mode":
            out[key] = _short(raw.get(key), 40)
    for key in METRIC_OPTIONAL_INT_KEYS:
        if key in raw:
            out[key] = _as_int(raw[key])
    for key in METRIC_OPTIONAL_NUMBER_KEYS:
        if key in raw:
            out[key] = _as_float(raw[key])
    return out


def _sanitize_tier_metrics(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {key: cleaned for key in TIER_KEYS if (cleaned := _sanitize_metric(raw.get(key))) is not None}


def _sanitize_side_metrics(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {side: _sanitize_tier_metrics(raw[side]) for side in ("B", "S") if side in raw}


def _sanitize_side_record(raw: Any, fallback_fold_index: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in SIDE_RECORD_KEYS:
        value = raw.get(key)
        if key in SIDE_INT_KEYS:
            if key == "fold_index" and value is None:
                value = fallback_fold_index
            out[key] = _as_int(value)
        elif key in SIDE_TS_KEYS:
            out[key] = _ts_text(value)
        elif key == "reason":
            out[key] = _safe_text(value, 300)
        else:
            out[key] = _short(value, 160)
    out["metrics"] = _sanitize_tier_metrics(raw.get("metrics"))
    for key in ("brier", "alerts_per_month"):
        if key in raw:
            out[key] = _as_float(raw[key])
    if "brier_samples" in raw:
        out["brier_samples"] = _as_int(raw["brier_samples"])
    return out


def _sanitize_fold(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    fold_index = _as_int(raw.get("fold_index"))
    out: dict[str, Any] = {
        "fold_index": fold_index,
        "val_start": _ts_text(raw.get("val_start")),
        "val_end": _ts_text(raw.get("val_end")),
        "is_common_fold": _as_bool(raw.get("is_common_fold")),
        "use_czsc": _as_bool(raw.get("use_czsc")),
        "params": _sanitize_param_map(raw.get("params")),
        "purge_hours": _as_int(raw.get("purge_hours")),
        "sides": {},
    }
    sides = raw.get("sides")
    if isinstance(sides, dict):
        for side in ("B", "S"):
            if side in sides and (cleaned := _sanitize_side_record(sides[side], fold_index)) is not None:
                out["sides"][side] = cleaned
    if isinstance(raw.get("brier"), dict):
        out["brier"] = {side: _as_float(raw["brier"].get(side)) for side in ("B", "S") if side in raw["brier"]}
    return out


def _sanitize_history(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    entries: list[dict[str, Any]] = []
    for item in raw[:200]:
        if not isinstance(item, dict):
            continue
        entry: dict[str, Any] = {}
        for key in HISTORY_KEYS:
            if key not in item:
                continue
            value = item[key]
            if key in ("stage", "status"):
                entry[key] = _short(value, 80)
            elif key == "reason":
                entry[key] = _safe_text(value, 300)
            elif key in ("started_at", "finished_at"):
                entry[key] = _ts_text(value)
            elif key in ("trial", "seed"):
                entry[key] = _as_int(value)
            elif key == "value":
                entry[key] = _as_float(value)
            elif key == "selected":
                entry[key] = _as_bool(value)
            elif key == "params":
                entry[key] = _sanitize_param_map(value)
        entries.append(entry)
    return entries


def _sanitize_selection(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in SELECTION_KEYS:
        if key not in raw:
            continue
        value = raw[key]
        if key in SELECTION_INT_KEYS:
            out[key] = _as_int(value)
        elif key in SELECTION_NUMBER_KEYS:
            out[key] = _as_float(value)
        elif key == "chosen_use_czsc":
            out[key] = _as_bool(value)
        elif key == "chosen_window":
            if isinstance(value, dict):
                out[key] = {side: _short(value.get(side), 16) for side in ("B", "S") if side in value}
        elif key in ("best_params", "strategy_params", "feature_selection"):
            out[key] = _sanitize_param_map(value)
        elif key == "xgb_params":
            out[key] = _sanitize_xgb_by_side(value)
        elif key == "chosen_features":
            out[key] = _safe_string_list(value)
        elif key == "strategy":
            out[key] = _short(value, 160)
        elif key == "history":
            out[key] = _sanitize_history(value)
        elif key == "features":
            out[key] = _sanitize_features(value)
        elif key == "feature_columns":
            out[key] = _safe_string_list(value)
        elif key == "search":
            out[key] = _sanitize_search(value)
        elif key == "frozen":
            out[key] = _as_bool(value)
        elif key == "rolling_metrics":
            out[key] = None if value is None else _sanitize_side_metrics(value)
    return out


def _sanitize_brier_map(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {side: _as_float(raw.get(side)) for side in ("B", "S") if side in raw}


def _sanitize_window_comparison(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for name in WINDOW_NAMES:
        value = raw.get(name)
        if not isinstance(value, dict):
            continue
        entry: dict[str, Any] = {}
        for key in WINDOW_CMP_KEYS:
            if key not in value:
                continue
            item = value[key]
            if key == "status":
                entry[key] = _short(item, 40)
            elif key == "reason":
                entry[key] = _safe_text(item, 300)
            elif key in ("required_days", "eligible_folds", "common_folds_evaluated"):
                entry[key] = _as_int(item)
            elif key == "common_metrics":
                entry[key] = _sanitize_side_metrics(item)
            elif key == "calibration_brier":
                entry[key] = _sanitize_brier_map(item)
        out[name] = entry
    return out


def _side_int_map(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {side: _as_int(raw.get(side)) for side in ("B", "S") if side in raw}


def _sanitize_alerts_target(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out = _side_int_map(raw)
    if "tier" in raw:
        out["tier"] = _as_tier(raw["tier"])
    return out


def _sanitize_czsc_comparison(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for name in ("on", "off"):
        value = raw.get(name)
        if not isinstance(value, dict):
            continue
        entry: dict[str, Any] = {}
        for key in CZSC_CMP_KEYS:
            if key not in value:
                continue
            item = value[key]
            if key == "status":
                entry[key] = _short(item, 40)
            elif key == "reason":
                entry[key] = _safe_text(item, 300)
            elif key == "use_czsc":
                entry[key] = _as_bool(item)
            elif key == "folds_evaluated":
                entry[key] = _as_int(item)
            elif key == "metrics":
                entry[key] = _sanitize_side_metrics(item)
            elif key == "calibration_brier":
                entry[key] = _sanitize_brier_map(item)
            elif key in ("candidates", "alerts_70"):
                entry[key] = _side_int_map(item)
            elif key == "alerts_target":
                entry[key] = _sanitize_alerts_target(item)
            elif key == "feature_count":
                entry[key] = _as_int(item)
        out[name] = entry
    return out


def _sanitize_rolling_validation(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    if "total_folds" in raw:
        out["total_folds"] = _as_int(raw["total_folds"])
    if isinstance(raw.get("common_fold_indices"), list):
        out["common_fold_indices"] = [idx for item in raw["common_fold_indices"] if (idx := _as_int(item)) is not None]
    if "metrics" in raw:
        out["metrics"] = _sanitize_side_metrics(raw["metrics"])
    if "brier" in raw:
        out["brier"] = _sanitize_brier_map(raw["brier"])
    if "window_comparison" in raw:
        out["window_comparison"] = _sanitize_window_comparison(raw["window_comparison"])
    if "czsc_comparison" in raw:
        out["czsc_comparison"] = _sanitize_czsc_comparison(raw["czsc_comparison"])
    return out


def _sanitize_versions(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for key in PACKAGE_VERSION_KEYS:
        if key in raw and (text := _short(raw[key], 80)) is not None:
            out[key] = text
    return out


def _sanitize_research_range(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in ("start", "end"):
        if key in raw:
            out[key] = _ts_text(raw[key])
    for key in ("bars", "purge_hours"):
        if key in raw:
            out[key] = _as_int(raw[key])
    return out or None


def _sanitize_resource_usage(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    keys = ("threads", "wall_seconds", "cpu_seconds", "max_rss_mb", "trials_total", "models_fitted")
    out = {k: n for k in keys if k in raw and (n := _sanitize_number(raw[k])) is not None and not isinstance(n, bool)}
    return out or None


def project_report(
    report: dict[str, Any], config: dict[str, Any], *, offset: int = 0, limit: int = 50
) -> dict[str, Any]:
    """Project a research report to a strict safe whitelist with paginated folds."""
    if not isinstance(report, dict) or not isinstance(config, dict):
        raise TypeError("report and config must be dicts")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    raw_folds = report.get("folds")
    clean_folds = [cleaned for item in raw_folds if (cleaned := _sanitize_fold(item)) is not None] if isinstance(raw_folds, list) else []
    total = len(clean_folds)
    page = clean_folds[offset : offset + limit]
    out: dict[str, Any] = {}
    for key in TOP_LEVEL_META_KEYS:
        if key == "tier":
            out[key] = _as_tier(report.get(key))
        elif key in TOP_LEVEL_INT_KEYS:
            out[key] = _as_int(report.get(key))
        elif key in TOP_LEVEL_NUMBER_KEYS:
            out[key] = _as_float(report.get(key))
        elif key in ("started_at", "finished_at"):
            out[key] = _ts_text(report.get(key))
        elif key == "use_czsc":
            out[key] = _as_bool(report.get(key))
        else:
            out[key] = _short(report.get(key), 160)
    research_range = _sanitize_research_range(report.get("research_range"))
    if research_range is None and isinstance(report.get("data_range"), dict):
        data_range = report["data_range"]
        fallback = {
            key: data_range[source]
            for key, source in (
                ("start", "research_start"), ("end", "research_end"),
                ("bars", "research_bars"), ("purge_hours", "purge_hours"),
            )
            if data_range.get(source) is not None
        }
        research_range = _sanitize_research_range(fallback) if fallback else None
    if research_range is not None:
        out["research_range"] = research_range
    if versions := _sanitize_versions(report.get("versions")):
        out["versions"] = versions
    if (usage := _sanitize_resource_usage(report.get("resource_usage"))) is not None:
        out["resource_usage"] = usage
    out["config"] = _sanitize_config(config)
    out["selection"] = _sanitize_selection(report.get("selection"))
    out["rolling_validation"] = _sanitize_rolling_validation(report.get("rolling_validation"))
    out["folds"] = page
    out["total"] = total
    out["offset"] = offset
    out["limit"] = limit
    out["has_more"] = offset + len(page) < total
    return out


def _resolve_config(value: Any) -> dict[str, Any]:
    if isinstance(value, dict) and isinstance(value.get("config"), dict):
        return value["config"]
    return value if isinstance(value, dict) else {}


def _copy_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_copy_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _copy_value(v) for k, v in value.items()}
    return value


def _flatten_config(value: Any, prefix: str, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        if not value:
            if prefix:
                out[prefix] = {}
            return
        for key in sorted(value, key=str):
            _flatten_config(value[key], f"{prefix}.{key}" if prefix else str(key), out)
        return
    out[prefix] = _copy_value(value)


def _values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return float(left) == float(right)
    return type(left) is type(right) and left == right


_MISSING = object()


def config_changes(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Return flattened leaf differences ``{field, before, after}`` between two configs.

    Accepts expanded config dicts or report dicts containing ``config``.
    """
    left_flat: dict[str, Any] = {}
    right_flat: dict[str, Any] = {}
    _flatten_config(_resolve_config(baseline), "", left_flat)
    _flatten_config(_resolve_config(candidate), "", right_flat)
    changes: list[dict[str, Any]] = []
    for field in sorted(set(left_flat) | set(right_flat)):
        before = left_flat.get(field, _MISSING)
        after = right_flat.get(field, _MISSING)
        if before is not _MISSING and after is not _MISSING and _values_equal(before, after):
            continue
        changes.append(
            {
                "field": field,
                "before": None if before is _MISSING else before,
                "after": None if after is _MISSING else after,
            }
        )
    return changes


def _report_contract(report: dict[str, Any]) -> dict[str, Any]:
    config = _resolve_config(report)

    def pick(key: str) -> Any:
        return report[key] if key in report else config.get(key)

    return {
        "symbol": _short(pick("symbol"), 80),
        "snapshot_id": _short(pick("snapshot_id"), 160),
        "rules_version": _short(pick("rules_version"), 160),
        "label_version": _short(pick("label_version"), 160),
        "acceptance_mode": _short(pick("acceptance_mode"), 40),
        "tier": _as_tier(pick("tier")),
    }


def _contract_mismatches(baseline: dict[str, Any], candidate: dict[str, Any], tier: int) -> list[str]:
    left, right = _report_contract(baseline), _report_contract(candidate)
    codes: list[str] = []
    for key in ("symbol", "snapshot_id", "rules_version", "label_version", "acceptance_mode"):
        if left[key] is None or right[key] is None:
            codes.append(f"missing_{key}")
        elif left[key] != right[key]:
            codes.append(f"{key}_mismatch")
    if left["tier"] is None or right["tier"] is None:
        codes.append("missing_tier")
    elif left["tier"] != right["tier"] or left["tier"] != tier:
        codes.append("tier_mismatch")
    return codes


def _wilson(hits: int, total: int) -> tuple[float | None, float | None, float | None]:
    if total <= 0:
        return None, None, None
    rate, z2 = hits / total, WILSON_Z * WILSON_Z
    mid = (hits + z2 / 2.0) / (total + z2)
    half = WILSON_Z * math.sqrt(total * rate * (1.0 - rate) + z2 / 4.0) / (total + z2)
    return rate, max(0.0, mid - half), min(1.0, mid + half)


def _fold_months(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    days = (end - start).total_seconds() / 86400.0
    return days / DAYS_PER_MONTH if days > 0.0 else None


def _fold_brier(
    rec: dict[str, Any], fold: dict[str, Any], side: str, metric: dict[str, Any]
) -> tuple[float | None, int | None]:
    brier = _as_float(rec.get("brier"))
    weight = _as_int(rec.get("brier_samples"))
    if weight is None:
        weight = _as_int(rec.get("brier_count"))
    if brier is None and isinstance(fold.get("brier"), dict):
        brier = _as_float(fold["brier"].get(side))
    if brier is None:
        brier = _as_float(metric.get("brier"))
    if weight is None:
        weight = _as_int(metric.get("brier_samples"))
    if weight is None:
        weight = _as_int(rec.get("val_labeled_candidates"))
    return brier, None if weight is not None and weight <= 0 else weight


def _side_fold_metric(
    fold: dict[str, Any], side: str, tier_key: str, start: datetime | None, end: datetime | None
) -> dict[str, Any]:
    fold_index = _as_int(fold.get("fold_index"))
    sides = fold.get("sides")
    rec = sides.get(side) if isinstance(sides, dict) else None
    base: dict[str, Any] = {"fold_index": fold_index, "evaluated": False, "reason": "side_missing"}
    if not isinstance(rec, dict):
        return base
    status = _short(rec.get("status"), 40)
    base.update(
        {
            "status": status,
            "window": _short(rec.get("window"), 16),
            "reason": _safe_text(rec.get("reason"), 200),
        }
    )
    if status is not None and status != "trained":
        base["reason"] = base["reason"] or f"status:{status}"
        return base
    metrics = rec.get("metrics")
    metric = metrics.get(tier_key) if isinstance(metrics, dict) else None
    if not isinstance(metric, dict) and isinstance(metrics, dict) and tier_key.isdigit():
        metric = metrics.get(int(tier_key))
    if not isinstance(metric, dict):
        base["reason"] = "metric_missing"
        return base
    hits, total = _as_int(metric.get("hits")), _as_int(metric.get("total"))
    if hits is None or total is None or hits < 0 or total < 0 or hits > total:
        base["reason"] = "invalid_counts"
        return base
    rate, low, high = _wilson(hits, total)
    brier, brier_weight = _fold_brier(rec, fold, side, metric)
    months = _fold_months(start, end)
    labeled = _as_int(rec.get("val_labeled_candidates"))
    return {
        "fold_index": fold_index,
        "evaluated": True,
        "status": status,
        "window": base["window"],
        "reason": base["reason"],
        "hits": hits,
        "total": total,
        "rate": rate,
        "wilson_low": low,
        "wilson_high": high,
        "avg_return": _as_float(metric.get("avg_return")),
        "profit_factor": _as_float(metric.get("profit_factor")),
        "rr": _as_float(metric.get("rr")),
        "total_return": _as_float(metric.get("total_return")),
        "max_drawdown": _as_float(metric.get("max_drawdown")),
        "brier": brier,
        "brier_weight": brier_weight,
        "val_candidates": _as_int(rec.get("val_candidates")),
        "val_labeled_candidates": labeled,
        "dedup_removed": labeled - total if labeled is not None and labeled >= total else None,
        "months": months,
        "alerts_per_month": total / months if months is not None and months > 0 else None,
    }


def _index_folds(fold: dict[str, Any]) -> tuple[tuple[datetime, datetime] | None, dict[str, Any] | None]:
    if not isinstance(fold, dict):
        return None, None
    start, end = _parse_timestamp(fold.get("val_start")), _parse_timestamp(fold.get("val_end"))
    return ((start, end), fold) if start is not None and end is not None and end > start else (None, None)


def _index_by_dates(folds: Any) -> tuple[dict[tuple[datetime, datetime], list[dict[str, Any]]], list[dict[str, Any]]]:
    mapping: dict[tuple[datetime, datetime], list[dict[str, Any]]] = {}
    invalid: list[dict[str, Any]] = []
    if isinstance(folds, list):
        for fold in folds:
            key, valid = _index_folds(fold)
            if key is None or valid is None:
                invalid.append(fold if isinstance(fold, dict) else {})
            else:
                mapping.setdefault(key, []).append(valid)
    return mapping, invalid


def _fold_ref(fold: dict[str, Any], key: tuple[datetime, datetime] | None) -> dict[str, Any]:
    return {
        "fold_index": _as_int(fold.get("fold_index")),
        "val_start": key[0].isoformat() if key else _ts_text(fold.get("val_start")),
        "val_end": key[1].isoformat() if key else _ts_text(fold.get("val_end")),
    }


def _pool_brier_from_folds(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    available = [m for m in metrics if m.get("brier") is not None]
    if not available:
        return {"value": None, "denominator": None, "source": None, "available_folds": 0}
    if len(available) == len(metrics):
        weights = [m.get("brier_weight") for m in available]
        if all(w is not None and w > 0 for w in weights):
            denom = sum(int(w) for w in weights)
            if denom > 0:
                value = sum(float(m["brier"]) * int(m["brier_weight"]) for m in available) / denom
                return {"value": value, "denominator": denom, "source": "fold_weighted", "available_folds": len(available)}
    if len(available) == 1 and len(metrics) == 1 and available[0].get("brier_weight") is None:
        return {"value": float(available[0]["brier"]), "denominator": None, "source": "single_fold", "available_folds": 1}
    return {"value": None, "denominator": None, "source": None, "available_folds": len(available)}


def _report_brier(report: dict[str, Any], side: str, tier_key: str | None = None) -> float | None:
    rolling = report.get("rolling_validation")
    if not isinstance(rolling, dict):
        return None
    if isinstance(rolling.get("brier"), dict) and (value := _as_float(rolling["brier"].get(side))) is not None:
        return value
    metrics = rolling.get("metrics")
    side_metrics = metrics.get(side) if isinstance(metrics, dict) else None
    target = side_metrics.get(str(tier_key)) if isinstance(side_metrics, dict) and tier_key is not None else None
    return _as_float(target.get("brier")) if isinstance(target, dict) else None


def _worst_rate_fold(metrics: list[dict[str, Any]]) -> dict[str, Any] | None:
    ranked = [m for m in metrics if m.get("rate") is not None]
    if not ranked:
        return None
    worst = min(ranked, key=lambda m: (m["rate"], m.get("val_start") or "", m.get("fold_index") or 0))
    keys = (
        "fold_index", "val_start", "val_end", "hits", "total", "rate",
        "wilson_low", "wilson_high", "avg_return", "brier", "alerts_per_month",
    )
    return {key: worst.get(key) for key in keys}


def _worst_expectancy_fold(metrics: list[dict[str, Any]]) -> dict[str, Any] | None:
    ranked = [m for m in metrics if int(m.get("total", 0)) > 0 and m.get("avg_return") is not None]
    if not ranked:
        return None
    worst = min(ranked, key=lambda m: (m["avg_return"], m.get("val_start") or "", m.get("fold_index") or 0))
    keys = ("fold_index", "val_start", "val_end", "hits", "total", "rate", "avg_return", "brier")
    out = {key: worst.get(key) for key in keys}
    out["net_expectancy"] = worst.get("avg_return")
    return out


def _with_summary_aliases(summary: dict[str, Any]) -> dict[str, Any]:
    summary.update(
        {
            "total": summary.get("sample_count"),
            "dedup_alerts": summary.get("deduped_alerts"),
            "valid_labels": summary.get("labeled_candidates"),
            "low": summary.get("wilson_low"),
            "high": summary.get("wilson_high"),
            "avg_return": summary.get("net_expectancy"),
            "alerts_per_month_dedup": summary.get("alerts_per_month"),
        }
    )
    return summary


def _summarize_side(
    metrics: list[dict[str, Any]], tier: int, acceptance_mode: str | None, brier: dict[str, Any]
) -> dict[str, Any]:
    if not metrics:
        return _with_summary_aliases(
            {
                "folds_evaluated": 0,
                "folds_with_alerts": 0,
                "sample_count": None,
                "deduped_alerts": None,
                "hits": None,
                "rate": None,
                "wilson_low": None,
                "wilson_high": None,
                "candidates": None,
                "labeled_candidates": None,
                "dedup_removed": None,
                "validation_days": None,
                "validation_months": None,
                "alerts_per_month": None,
                "brier": brier.get("value"),
                "brier_denominator": brier.get("denominator"),
                "brier_source": brier.get("source"),
                "net_expectancy": None,
                "net_expectancy_denominator": None,
                "net_expectancy_folds": 0,
                "profit_factor": None,
                "rr": None,
                "total_return": None,
                "max_drawdown": None,
                "sample_sufficient": None,
                "tier_rate_met": None,
                "passed": None,
                "worst_fold": None,
                "worst_expectancy_fold": None,
            }
        )
    total = sum(int(m["total"]) for m in metrics)
    hits = sum(int(m["hits"]) for m in metrics)
    rate, low, high = _wilson(hits, total)
    out: dict[str, Any] = {
        "folds_evaluated": len(metrics),
        "folds_with_alerts": sum(1 for m in metrics if int(m["total"]) > 0),
        "sample_count": total,
        "deduped_alerts": total,
        "hits": hits,
        "rate": rate,
        "wilson_low": low,
        "wilson_high": high,
    }
    for field, source in (("candidates", "val_candidates"), ("labeled_candidates", "val_labeled_candidates")):
        vals = [m.get(source) for m in metrics]
        out[field] = sum(int(v) for v in vals) if all(v is not None for v in vals) else None
    labeled_total = out["labeled_candidates"]
    out["dedup_removed"] = labeled_total - total if labeled_total is not None and labeled_total >= total else None
    months = [m.get("months") for m in metrics]
    if all(v is not None and v > 0 for v in months):
        total_months = sum(float(v) for v in months)
        out["validation_months"] = total_months
        out["validation_days"] = total_months * DAYS_PER_MONTH
        out["alerts_per_month"] = total / total_months
    else:
        out["validation_months"] = None
        out["validation_days"] = None
        out["alerts_per_month"] = None
    out["brier"] = brier.get("value")
    out["brier_denominator"] = brier.get("denominator")
    out["brier_source"] = brier.get("source")
    with_ret = [m for m in metrics if int(m.get("total", 0)) > 0 and m.get("avg_return") is not None]
    exp_denom = sum(int(m["total"]) for m in with_ret)
    out["net_expectancy"] = (
        sum(float(m["avg_return"]) * int(m["total"]) for m in with_ret) / exp_denom if exp_denom > 0 else None
    )
    out["net_expectancy_denominator"] = exp_denom if exp_denom > 0 else None
    out["net_expectancy_folds"] = len(with_ret)
    out["profit_factor"] = None
    out["rr"] = None
    out["total_return"] = None
    out["max_drawdown"] = None
    sample_sufficient = total >= DEFAULT_MIN_ALERTS
    tier_rate_met = bool(rate is not None and rate >= tier / 100.0)
    out["sample_sufficient"] = sample_sufficient
    out["tier_rate_met"] = tier_rate_met
    out["passed"] = (
        bool(sample_sufficient and tier_rate_met and low is not None and low >= 0.5)
        if acceptance_mode == "standard"
        else None
    )
    out["worst_fold"] = _worst_rate_fold(metrics)
    out["worst_expectancy_fold"] = _worst_expectancy_fold(metrics)
    return _with_summary_aliases(out)


def _delta_value(before: Any, after: Any) -> Any:
    if before is None or after is None:
        return None
    if isinstance(before, numbers.Real) and isinstance(after, numbers.Real):
        left, right = float(before), float(after)
        if math.isfinite(left) and math.isfinite(right):
            return right - left
    return None


def _delta_worst_fold(paired: list[dict[str, Any]]) -> dict[str, Any] | None:
    ranked = [
        it for it in paired
        if it["baseline"].get("rate") is not None and it["candidate"].get("rate") is not None
    ]
    if not ranked:
        return None
    worst = min(
        ranked,
        key=lambda it: (
            it["candidate"]["rate"] - it["baseline"]["rate"],
            it["key"][0].isoformat(),
            it["baseline"].get("fold_index") or 0,
        ),
    )
    base, cand = worst["baseline"], worst["candidate"]
    return {
        "baseline_fold_index": base.get("fold_index"),
        "candidate_fold_index": cand.get("fold_index"),
        "val_start": worst["key"][0].isoformat(),
        "val_end": worst["key"][1].isoformat(),
        "baseline_hits": base.get("hits"),
        "baseline_total": base.get("total"),
        "baseline_rate": base.get("rate"),
        "candidate_hits": cand.get("hits"),
        "candidate_total": cand.get("total"),
        "candidate_rate": cand.get("rate"),
        "delta_rate": cand["rate"] - base["rate"],
    }


def _delta_worst_expectancy_fold(paired: list[dict[str, Any]]) -> dict[str, Any] | None:
    ranked = [
        it for it in paired
        if int(it["baseline"].get("total", 0)) > 0
        and int(it["candidate"].get("total", 0)) > 0
        and it["baseline"].get("avg_return") is not None
        and it["candidate"].get("avg_return") is not None
    ]
    if not ranked:
        return None
    worst = min(
        ranked,
        key=lambda it: (
            it["candidate"]["avg_return"] - it["baseline"]["avg_return"],
            it["key"][0].isoformat(),
            it["baseline"].get("fold_index") or 0,
        ),
    )
    base, cand = worst["baseline"], worst["candidate"]
    return {
        "baseline_fold_index": base.get("fold_index"),
        "candidate_fold_index": cand.get("fold_index"),
        "val_start": worst["key"][0].isoformat(),
        "val_end": worst["key"][1].isoformat(),
        "baseline_avg_return": base.get("avg_return"),
        "candidate_avg_return": cand.get("avg_return"),
        "delta_avg_return": cand["avg_return"] - base["avg_return"],
    }


def _delta_summary(baseline: dict[str, Any], candidate: dict[str, Any], paired: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "sample_count", "hits", "rate", "wilson_low", "wilson_high", "candidates",
        "labeled_candidates", "dedup_removed", "validation_months", "alerts_per_month",
        "brier", "net_expectancy",
    )
    delta: dict[str, Any] = {field: _delta_value(baseline.get(field), candidate.get(field)) for field in fields}
    comparable_any = any(delta.get(field) is not None for field in ("rate", "wilson_low", "net_expectancy", "brier"))
    degraded: list[str] = []
    improved: list[str] = []
    if comparable_any:
        for field in ("sample_count", "hits", "rate", "wilson_low", "net_expectancy"):
            diff = delta.get(field)
            if diff is not None and diff != 0:
                (degraded if diff < 0 else improved).append(field)
        brier_diff = delta.get("brier")
        if brier_diff is not None and brier_diff != 0:
            (degraded if brier_diff > 0 else improved).append("brier")
    verdict = (
        "insufficient_data" if not comparable_any
        else "degraded" if degraded
        else "improved" if improved
        else "no_change"
    )
    delta.update(
        {
            "delta_convention": "candidate - baseline",
            "degraded": bool(degraded) if comparable_any else None,
            "improved": bool(improved) if comparable_any else None,
            "degraded_fields": sorted(degraded),
            "improved_fields": sorted(improved),
            "verdict": verdict,
            "worst_fold": _delta_worst_fold(paired),
            "worst_expectancy_fold": _delta_worst_expectancy_fold(paired),
        }
    )
    delta["total"] = delta.get("sample_count")
    delta["low"] = delta.get("wilson_low")
    delta["high"] = delta.get("wilson_high")
    delta["avg_return"] = delta.get("net_expectancy")
    return delta


def _config_diff_for_reports(baseline: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    return config_changes(_sanitize_config(_resolve_config(baseline)), _sanitize_config(_resolve_config(candidate)))


def _fail_metrics() -> dict[str, Any]:
    return {side: {"baseline": None, "candidate": None, "delta": None} for side in ("B", "S")}


def _evidence_ref(metric: dict[str, Any]) -> dict[str, Any]:
    if not metric.get("evaluated"):
        return {"evaluated": False, "fold_index": metric.get("fold_index"), "status": metric.get("status"), "reason": metric.get("reason")}
    keys = (
        "fold_index", "status", "window", "hits", "total", "rate", "wilson_low", "wilson_high",
        "avg_return", "profit_factor", "rr", "total_return", "max_drawdown", "brier",
        "alerts_per_month", "val_candidates", "val_labeled_candidates", "dedup_removed",
    )
    out = {key: metric.get(key) for key in keys}
    out["evaluated"] = True
    return out


def _fold_delta(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    fields = ("hits", "total", "rate", "wilson_low", "wilson_high", "avg_return", "brier", "alerts_per_month")
    delta: dict[str, Any] = {field: _delta_value(base.get(field), cand.get(field)) for field in fields}
    comparable_any = any(delta.get(field) is not None for field in ("rate", "wilson_low", "avg_return", "brier"))
    degraded: list[str] = []
    improved: list[str] = []
    if comparable_any:
        for field in ("hits", "total", "rate", "wilson_low"):
            diff = delta.get(field)
            if diff is not None and diff != 0:
                (degraded if diff < 0 else improved).append(field)
        for field, higher_is_worse in (("avg_return", False), ("brier", True)):
            diff = delta.get(field)
            if diff is not None and diff != 0:
                if (diff > 0) == higher_is_worse:
                    degraded.append(field)
                else:
                    improved.append(field)
    delta.update(
        {
            "degraded": bool(degraded) if comparable_any else None,
            "improved": bool(improved) if comparable_any else None,
            "degraded_fields": sorted(degraded),
            "improved_fields": sorted(improved),
        }
    )
    return delta


def _side_rolling_evaluated(rec: Any) -> bool:
    return (
        isinstance(rec, dict)
        and _short(rec.get("status"), 40) in (None, "trained")
        and isinstance(rec.get("metrics"), dict)
        and bool(rec["metrics"])
    )


def _report_side_evaluated_dates(report: dict[str, Any], side: str) -> set[tuple[datetime, datetime]]:
    dates: set[tuple[datetime, datetime]] = set()
    folds = report.get("folds")
    if not isinstance(folds, list):
        return dates
    for fold in folds:
        key, valid = _index_folds(fold)
        if key is not None and valid is not None:
            sides = valid.get("sides")
            if _side_rolling_evaluated(sides.get(side) if isinstance(sides, dict) else None):
                dates.add(key)
    return dates


def _report_side_metrics(report: dict[str, Any], side: str, tier_key: str) -> list[dict[str, Any]]:
    mapping, _ = _index_by_dates(report.get("folds"))
    metrics: list[dict[str, Any]] = []
    for key in sorted(mapping):
        items = mapping[key]
        if len(items) != 1:
            continue
        item = _side_fold_metric(items[0], side, tier_key, key[0], key[1])
        if item.get("evaluated"):
            item["val_start"] = key[0].isoformat()
            item["val_end"] = key[1].isoformat()
            metrics.append(item)
    return metrics


def _fallback_report_brier(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    side: str,
    tier_key: str,
    paired: list[dict[str, Any]],
    base_metrics: list[dict[str, Any]],
    cand_metrics: list[dict[str, Any]],
    base_brier: dict[str, Any],
    cand_brier: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    paired_dates = {item["key"] for item in paired}
    if not paired_dates:
        return base_brier, cand_brier
    left = (
        _report_brier(baseline, side, tier_key)
        if paired_dates == _report_side_evaluated_dates(baseline, side)
        else None
    )
    right = (
        _report_brier(candidate, side, tier_key)
        if paired_dates == _report_side_evaluated_dates(candidate, side)
        else None
    )

    def build(value: float | None, metrics: list[dict[str, Any]]) -> dict[str, Any]:
        if value is None:
            return {"value": None, "denominator": None, "source": None, "available_folds": 0}
        weights = [m.get("brier_weight") for m in metrics]
        denom = (
            sum(int(w) for w in weights)
            if weights and all(w is not None and int(w) > 0 for w in weights)
            else None
        )
        return {"value": value, "denominator": denom, "source": "rolling_validation_brier", "available_folds": len(metrics)}

    return (
        base_brier if left is None else build(left, base_metrics),
        cand_brier if right is None else build(right, cand_metrics),
    )


def _comparison_limitations(metrics: dict[str, Any], coverage: dict[str, Any], acceptance_mode: str | None) -> list[str]:
    limitations = [
        "rolling_validation_only_no_sealed_holdout",
        "net_returns_are_fee_adjusted_alert_statistics_not_portfolio_backtest",
        "repeated_selection_bias_possible",
    ]
    if coverage["unmatched_baseline_folds"] or coverage["unmatched_candidate_folds"]:
        limitations.append("unmatched_folds_excluded_from_aggregation")
    if coverage["partial_overlaps"]:
        limitations.append("partial_overlap_folds_not_aggregated_without_raw_alert_data")
    if coverage["duplicate_baseline_intervals"] or coverage["duplicate_candidate_intervals"]:
        limitations.append("duplicate_fold_intervals_excluded_as_ambiguous")
    for side in ("B", "S"):
        missing = coverage["missing_side_data"][side]
        if missing["only_baseline"] or missing["only_candidate"] or missing["neither"]:
            limitations.append(f"side_coverage_difference:{side}")
        summary = metrics[side]
        if summary["baseline"] is None or summary["baseline"].get("folds_evaluated") == 0:
            limitations.append(f"no_paired_side_folds:{side}")
            continue
        if summary["baseline"].get("brier") is None or summary["candidate"].get("brier") is None:
            limitations.append(f"brier_unavailable:{side}")
        for label in ("baseline", "candidate"):
            side_summary = summary[label]
            if (
                side_summary.get("sample_count")
                and side_summary.get("net_expectancy_denominator") != side_summary["sample_count"]
            ):
                limitations.append(f"net_expectancy_partial_coverage:{side}:{label}")
    limitations.append("profit_factor_rr_total_return_max_drawdown_not_pooled_from_fold_counts")
    if acceptance_mode == "wave":
        limitations.append("wave_acceptance_requires_sealed_holdout_and_is_not_judged_here")
    return limitations


def compare_reports(baseline: dict[str, Any], candidate: dict[str, Any], *, tier: int) -> dict[str, Any]:
    """Compare two full, unpaginated research reports on common validation dates."""
    if not isinstance(baseline, dict) or not isinstance(candidate, dict):
        raise TypeError("baseline and candidate must be dicts")
    parsed_tier = _as_int(tier)
    if isinstance(tier, bool) or parsed_tier is None or parsed_tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    tier = parsed_tier
    left_contract = _report_contract(baseline)
    codes = _contract_mismatches(baseline, candidate, tier)
    changes = _config_diff_for_reports(baseline, candidate)
    left_map, left_invalid = _index_by_dates(baseline.get("folds"))
    right_map, right_invalid = _index_by_dates(candidate.get("folds"))
    left_dups = {key: items for key, items in left_map.items() if len(items) > 1}
    right_dups = {key: items for key, items in right_map.items() if len(items) > 1}
    common_keys = sorted(
        key for key in set(left_map) & set(right_map)
        if key not in left_dups and key not in right_dups
    )
    base_counts = sum(len(v) for v in left_map.values()) + len(left_invalid)
    cand_counts = sum(len(v) for v in right_map.values()) + len(right_invalid)
    meta = {
        key: left_contract.get(key)
        for key in ("symbol", "snapshot_id", "label_version", "acceptance_mode", "rules_version")
    }
    if codes:
        return {
            "comparable": False,
            "reason": "; ".join(codes),
            "reason_codes": codes,
            "tier": tier,
            **meta,
            "changes": changes,
            "metrics": _fail_metrics(),
            "degraded": None,
            "degraded_sides": [],
            "improved_sides": [],
            "folds": [],
            "coverage": {
                "baseline_folds": base_counts,
                "candidate_folds": cand_counts,
                "common_date_folds": len(common_keys),
            },
            "limitations": [f"not_comparable:{code}" for code in codes],
        }
    acceptance_mode, tier_key = left_contract.get("acceptance_mode"), str(tier)
    left_unmatched = [
        fold for key, items in left_map.items() if key not in common_keys for fold in items
    ] + left_invalid
    right_unmatched = [
        fold for key, items in right_map.items() if key not in common_keys for fold in items
    ] + right_invalid
    if not common_keys:
        side_by_side: dict[str, Any] = {}
        for side in ("B", "S"):
            left_metrics = _report_side_metrics(baseline, side, tier_key)
            right_metrics = _report_side_metrics(candidate, side, tier_key)
            left_brier = _pool_brier_from_folds(left_metrics)
            right_brier = _pool_brier_from_folds(right_metrics)
            if left_brier["value"] is None and (value := _report_brier(baseline, side, tier_key)) is not None:
                left_brier = {
                    "value": value,
                    "denominator": left_brier.get("denominator"),
                    "source": "rolling_validation_brier",
                    "available_folds": len(left_metrics),
                }
            if right_brier["value"] is None and (value := _report_brier(candidate, side, tier_key)) is not None:
                right_brier = {
                    "value": value,
                    "denominator": right_brier.get("denominator"),
                    "source": "rolling_validation_brier",
                    "available_folds": len(right_metrics),
                }
            side_by_side[side] = {
                "baseline": _summarize_side(left_metrics, tier, acceptance_mode, left_brier),
                "candidate": _summarize_side(right_metrics, tier, acceptance_mode, right_brier),
                "delta": None,
            }
        return {
            "comparable": False,
            "reason": "no_common_validation_folds",
            "reason_codes": ["no_common_validation_folds"],
            "tier": tier,
            **meta,
            "changes": changes,
            "metrics": side_by_side,
            "degraded": None,
            "degraded_sides": [],
            "improved_sides": [],
            "folds": [],
            "coverage": {
                "baseline_folds": len(left_unmatched),
                "candidate_folds": len(right_unmatched),
                "common_date_folds": 0,
                "paired_side_folds": {"B": 0, "S": 0},
            },
            "limitations": ["no_common_validation_folds"],
        }
    partial_overlaps: list[dict[str, Any]] = []
    for lkey, litems in left_map.items():
        if lkey in common_keys:
            continue
        for rkey, ritems in right_map.items():
            if rkey in common_keys or not (lkey[0] < rkey[1] and rkey[0] < lkey[1]):
                continue
            for lfold in litems:
                for rfold in ritems:
                    partial_overlaps.append(
                        {
                            "baseline_fold_index": _as_int(lfold.get("fold_index")),
                            "candidate_fold_index": _as_int(rfold.get("fold_index")),
                            "baseline": [lkey[0].isoformat(), lkey[1].isoformat()],
                            "candidate": [rkey[0].isoformat(), rkey[1].isoformat()],
                        }
                    )
    side_pairs: dict[str, list[dict[str, Any]]] = {"B": [], "S": []}
    missing: dict[str, dict[str, list[dict[str, Any]]]] = {
        side: {"only_baseline": [], "only_candidate": [], "neither": []} for side in ("B", "S")
    }
    evidence: list[dict[str, Any]] = []
    for key in common_keys:
        lfold, rfold = left_map[key][0], right_map[key][0]
        entry: dict[str, Any] = {
            "val_start": key[0].isoformat(),
            "val_end": key[1].isoformat(),
            "baseline_fold_index": _as_int(lfold.get("fold_index")),
            "candidate_fold_index": _as_int(rfold.get("fold_index")),
        }
        for side in ("B", "S"):
            lmetric = _side_fold_metric(lfold, side, tier_key, key[0], key[1])
            rmetric = _side_fold_metric(rfold, side, tier_key, key[0], key[1])
            lmetric["val_start"] = rmetric["val_start"] = key[0].isoformat()
            lmetric["val_end"] = rmetric["val_end"] = key[1].isoformat()
            paired = bool(lmetric["evaluated"] and rmetric["evaluated"])
            if paired:
                side_pairs[side].append({"key": key, "baseline": lmetric, "candidate": rmetric})
            elif lmetric["evaluated"]:
                missing[side]["only_baseline"].append(_fold_ref(lfold, key))
            elif rmetric["evaluated"]:
                missing[side]["only_candidate"].append(_fold_ref(rfold, key))
            else:
                missing[side]["neither"].append(_fold_ref(lfold, key))
            entry[side] = {
                "paired": paired,
                "baseline": _evidence_ref(lmetric),
                "candidate": _evidence_ref(rmetric),
                "delta": _fold_delta(lmetric, rmetric) if paired else None,
            }
        evidence.append(entry)
    metrics: dict[str, Any] = {}
    paired_counts: dict[str, int] = {}
    degraded_sides: list[str] = []
    improved_sides: list[str] = []
    for side in ("B", "S"):
        paired = side_pairs[side]
        paired_counts[side] = len(paired)
        base_metrics = [item["baseline"] for item in paired]
        cand_metrics = [item["candidate"] for item in paired]
        base_brier = _pool_brier_from_folds(base_metrics)
        cand_brier = _pool_brier_from_folds(cand_metrics)
        if base_brier["value"] is None or cand_brier["value"] is None:
            base_brier, cand_brier = _fallback_report_brier(
                baseline, candidate, side, tier_key, paired, base_metrics, cand_metrics, base_brier, cand_brier
            )
        base_summary = _summarize_side(base_metrics, tier, acceptance_mode, base_brier)
        cand_summary = _summarize_side(cand_metrics, tier, acceptance_mode, cand_brier)
        delta = _delta_summary(base_summary, cand_summary, paired)
        metrics[side] = {"baseline": base_summary, "candidate": cand_summary, "delta": delta}
        if delta["degraded"] is True:
            degraded_sides.append(side)
        if delta["improved"] is True:
            improved_sides.append(side)
    coverage = {
        "baseline_folds": base_counts,
        "candidate_folds": cand_counts,
        "common_date_folds": len(common_keys),
        "paired_side_folds": paired_counts,
        "unmatched_baseline_folds": [_fold_ref(fold, _index_folds(fold)[0]) for fold in left_unmatched],
        "unmatched_candidate_folds": [_fold_ref(fold, _index_folds(fold)[0]) for fold in right_unmatched],
        "partial_overlaps": partial_overlaps,
        "duplicate_baseline_intervals": [[_fold_ref(f, key) for f in folds] for key, folds in sorted(left_dups.items())],
        "duplicate_candidate_intervals": [[_fold_ref(f, key) for f in folds] for key, folds in sorted(right_dups.items())],
        "missing_side_data": missing,
    }
    return {
        "comparable": True,
        "reason": "",
        "reason_codes": [],
        "tier": tier,
        **meta,
        "changes": changes,
        "metrics": metrics,
        "degraded": bool(degraded_sides) if any(
            metrics[s]["delta"].get("degraded") is not None for s in ("B", "S")
        ) else None,
        "degraded_sides": degraded_sides,
        "improved_sides": improved_sides,
        "folds": evidence,
        "coverage": coverage,
        "limitations": _comparison_limitations(metrics, coverage, acceptance_mode),
    }
