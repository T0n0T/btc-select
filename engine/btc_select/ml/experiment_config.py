"""Validated, fully expanded experiment configuration and capability definitions.

This module is independent from Desktop/Jobs so research, CLI and tests can share one
resolution and validation path for resources, features, windows, strategy parameters,
XGBoost search spaces and search budgets.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from typing import Any

from .. import BUILTIN_STRATEGIES
from .signals import (
    DEFAULT_FEE_BPS,
    DEFAULT_SLIPPAGE_BPS,
    LABEL_KINDS,
    LABEL_VERSION,
    label_spec,
    normalize_label_config,
    resolve_label_spec,
)
from .validation import DEFAULT_HISTORY_DAYS, MIN_HISTORY_DAYS, WINDOW_SPECS, validate_history_days

SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS: tuple[int, ...] = (1,)

WINDOW_NAMES: tuple[str, ...] = ("1y", "2y", "3y", "full")
DEFAULT_WINDOWS: list[str] = list(WINDOW_NAMES)

TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "strategy",
        "label",
        "features",
        "windows",
        "history_days",
        "strategy_params",
        "xgb",
        "search",
        "resources",
    }
)
FEATURE_KEYS: frozenset[str] = frozenset({"czsc", "include", "exclude", "ablation"})
ABLATION_MODES: tuple[str, ...] = ("off", "auto")
RANGE_KEYS: frozenset[str] = frozenset({"min", "max", "step"})
XGB_RANGE_KEYS: frozenset[str] = frozenset({"min", "max", "step", "log"})
SEARCH_KEYS: frozenset[str] = frozenset({"strategy_trials", "xgb_trials", "seed"})
SIDES: tuple[str, ...] = ("B", "S")
RESOURCE_KEYS: frozenset[str] = frozenset(
    {"threads", "max_runtime_seconds", "max_disk_bytes"}
)

MAX_TRIALS = 1_000_000
MAX_THREADS = 1024
MAX_RUNTIME_SECONDS = 2_147_483_647
MAX_DISK_BYTES = 9_223_372_036_854_775_807
DEFAULT_THREADS = 1
DEFAULT_MAX_RUNTIME_SECONDS = 3600
DEFAULT_MAX_DISK_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_SEED = 42

XGB_PARAM_ORDER: tuple[str, ...] = (
    "n_estimators",
    "max_depth",
    "learning_rate",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
)

# Declared engine bounds, defaults, and legacy search definitions for the seven
# supported XGBoost parameters. Model/thread/device/path settings cannot be passed here.
XGB_PARAM_SPECS: dict[str, dict[str, Any]] = {
    "n_estimators": {
        "type": "int",
        "min": 1,
        "max": 100_000,
        "default": 120,
        "default_wave": 90,
        "legacy_min": 60,
        "legacy_max": 180,
        "legacy_step": 30,
        "log_allowed": False,
    },
    "max_depth": {
        "type": "int",
        "min": 1,
        "max": 64,
        "default": 4,
        "default_wave": 3,
        "legacy_min": 2,
        "legacy_max": 6,
        "legacy_step": 1,
        "log_allowed": False,
    },
    "learning_rate": {
        "type": "float",
        "min": 1e-6,
        "max": 1.0,
        "default": 0.06,
        "default_wave": 0.05,
        "legacy_min": 0.03,
        "legacy_max": 0.15,
        "legacy_step": None,
        "legacy_log": True,
        "log_allowed": True,
    },
    "min_child_weight": {
        "type": "int",
        "min": 0,
        "max": 10_000,
        "default": 3,
        "default_wave": 5,
        "legacy_min": 1,
        "legacy_max": 10,
        "legacy_step": 1,
        "log_allowed": False,
    },
    "subsample": {
        "type": "float",
        "min": 1e-6,
        "max": 1.0,
        "default": 0.85,
        "default_wave": 0.80,
        "legacy_min": 0.7,
        "legacy_max": 1.0,
        "legacy_step": None,
        "legacy_log": False,
        "log_allowed": True,
    },
    "colsample_bytree": {
        "type": "float",
        "min": 1e-6,
        "max": 1.0,
        "default": 0.85,
        "default_wave": 0.75,
        "legacy_min": 0.65,
        "legacy_max": 1.0,
        "legacy_step": None,
        "legacy_log": False,
        "log_allowed": True,
    },
    "reg_lambda": {
        "type": "float",
        "min": 0.0,
        "max": 1_000_000.0,
        "default": 2.0,
        "default_wave": 4.0,
        "legacy_min": 1.0,
        "legacy_max": 8.0,
        "legacy_step": None,
        "legacy_log": False,
        "log_allowed": True,
    },
}

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    name: XGB_PARAM_SPECS[name]["default"] for name in XGB_PARAM_ORDER
}
WAVE_DEFAULT_XGB_PARAMS: dict[str, Any] = {
    name: XGB_PARAM_SPECS[name]["default_wave"] for name in XGB_PARAM_ORDER
}
LEGACY_XGB_SEARCH_RANGES: dict[str, dict[str, Any]] = {
    name: (
        {
            "min": int(XGB_PARAM_SPECS[name]["legacy_min"]),
            "max": int(XGB_PARAM_SPECS[name]["legacy_max"]),
            "step": int(XGB_PARAM_SPECS[name]["legacy_step"]),
        }
        if XGB_PARAM_SPECS[name]["type"] == "int"
        else {
            "min": float(XGB_PARAM_SPECS[name]["legacy_min"]),
            "max": float(XGB_PARAM_SPECS[name]["legacy_max"]),
            "step": None,
            "log": bool(XGB_PARAM_SPECS[name].get("legacy_log", False)),
        }
    )
    for name in XGB_PARAM_ORDER
}

WAVE_XGB_SEARCH_RANGES: dict[str, dict[str, Any]] = {
    "n_estimators": {"min": 60, "max": 150, "step": 30},
    "max_depth": {"min": 2, "max": 4, "step": 1},
    "learning_rate": {"min": 0.03, "max": 0.10, "step": None, "log": True},
    "min_child_weight": {"min": 3, "max": 10, "step": 1},
    "subsample": {"min": 0.70, "max": 0.95, "step": None, "log": False},
    "colsample_bytree": {"min": 0.65, "max": 0.95, "step": None, "log": False},
    "reg_lambda": {"min": 2.0, "max": 10.0, "step": None, "log": False},
}

DEFAULT_FEATURES: dict[str, Any] = {"czsc": "auto", "include": None, "exclude": []}
DEFAULT_SEARCH: dict[str, Any] = {
    "strategy_trials": 0,
    "xgb_trials": {"B": 0, "S": 0},
    "seed": DEFAULT_SEED,
}
DEFAULT_RESOURCES: dict[str, Any] = {
    "threads": DEFAULT_THREADS,
    "max_runtime_seconds": DEFAULT_MAX_RUNTIME_SECONDS,
    "max_disk_bytes": DEFAULT_MAX_DISK_BYTES,
}

_FORBIDDEN_FEATURE_PREFIXES: tuple[str, ...] = (
    "label_",
    "labels_",
    "ret_",
    "returns_",
    "future",
    "target",
)


def _fail(message: str) -> None:
    raise ValueError(message)


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(f"{label} 必须是对象")
    return value


def _reject_unknown(mapping: dict[str, Any], allowed: frozenset[str], label: str) -> None:
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        _fail(f"{label} 包含未知字段: {unknown[0]}")


def _require_int(value: Any, label: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{label} 必须是整数")
    if minimum is not None and value < minimum:
        _fail(f"{label} 不能小于 {minimum}")
    if maximum is not None and value > maximum:
        _fail(f"{label} 不能大于 {maximum}")
    return int(value)


def _require_number(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{label} 必须是数值")
    number = float(value)
    if not math.isfinite(number):
        _fail(f"{label} 必须是有限数值")
    if minimum is not None and number < minimum:
        _fail(f"{label} 不能小于 {minimum}")
    if maximum is not None and number > maximum:
        _fail(f"{label} 不能大于 {maximum}")
    return number


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        _fail(f"{label} 必须是布尔值")
    return value


def _cast_xgb_fixed(name: str, value: Any, label: str) -> int | float:
    spec = XGB_PARAM_SPECS[name]
    if spec["type"] == "int":
        return _require_int(value, label, minimum=int(spec["min"]), maximum=int(spec["max"]))
    return _require_number(value, label, minimum=float(spec["min"]), maximum=float(spec["max"]))


def _validate_feature_name(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{label} 必须是非空特征名")
    if not value.startswith("%") or value.startswith("%%"):
        _fail(f"特征名 {value!r} 必须以单个 % 前缀开头")
    bare = value.lower().lstrip("%")
    if bare in {"label", "labels", "ret", "return", "returns", "target"} or bare.startswith(
        _FORBIDDEN_FEATURE_PREFIXES
    ):
        _fail(f"禁止将标签或未来收益列作为特征: {value!r}")
    return value


def _parse_feature_list(value: Any, label: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        _fail(f"{label} 必须是特征名列表")
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        name = _validate_feature_name(item, label)
        if name in seen:
            _fail(f"{label} 包含重复特征名: {name!r}")
        seen.add(name)
        result.append(name)
    return result


def _parse_features_section(
    raw: Any,
    base: dict[str, Any] | None,
) -> dict[str, Any]:
    start = copy.deepcopy(base) if base is not None else copy.deepcopy(DEFAULT_FEATURES)
    if raw is None:
        return start
    section = _require_mapping(raw, "features")
    _reject_unknown(section, FEATURE_KEYS, "features")
    if "czsc" in section:
        czsc = section["czsc"]
        if not (isinstance(czsc, bool) or czsc == "auto"):
            _fail("features.czsc 必须是 'auto'、true 或 false")
        start["czsc"] = czsc
    if "include" in section:
        include = section["include"]
        if include is None:
            start["include"] = None
        else:
            names = _parse_feature_list(include, "features.include")
            if not names:
                _fail("features.include 不能是空特征集")
            start["include"] = names
    if "exclude" in section:
        start["exclude"] = _parse_feature_list(section["exclude"], "features.exclude")
    if "ablation" in section:
        ablation_raw = section["ablation"]
        if not isinstance(ablation_raw, str) or ablation_raw not in ABLATION_MODES:
            _fail(f"features.ablation 必须是 {ABLATION_MODES} 之一")
        if ablation_raw == "auto":
            start["ablation"] = "auto"
        else:
            start.pop("ablation", None)
    include = start.get("include")
    exclude = start.get("exclude") or []
    if include is not None:
        overlap = sorted(set(include) & set(exclude))
        if overlap:
            _fail(f"features.include 与 features.exclude 冲突: {overlap[0]!r}")
    out = {
        "czsc": start["czsc"],
        "include": list(include) if include is not None else None,
        "exclude": list(exclude),
    }
    if start.get("ablation") == "auto":
        out["ablation"] = "auto"
    return out


def _parse_label_section(
    raw: Any,
    base: dict[str, Any] | None,
    default_label_mode: str,
) -> dict[str, Any] | None:
    if raw is None:
        return copy.deepcopy(base) if base is not None else None
    section = _require_mapping(raw, "label")
    merged = copy.deepcopy(base) if base is not None else {}
    if "kind" in section and merged.get("kind") != section["kind"]:
        # Switching label kind drops incompatible barrier keys from baseline.
        merged = {}
    merged.update(section)
    return normalize_label_config(merged, default_mode=default_label_mode)


def _parse_windows_section(raw: Any) -> list[str]:
    if not isinstance(raw, list) or not raw:
        _fail("windows 必须是非空的窗口列表")
    selected: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or item not in WINDOW_NAMES:
            _fail(f"windows 包含不支持的窗口: {item!r}")
        if item in selected:
            _fail(f"windows 包含重复窗口: {item!r}")
        selected.add(item)
    return [name for name in WINDOW_NAMES if name in selected]


def _real_strategy_info(strategy: str) -> dict[str, Any]:
    from ..strategies import loader as strategy_module

    declared = strategy_module.declared_int_params(strategy)
    label_version = strategy_module.strategy_label_mode(strategy)
    acceptance_mode = str(label_spec(label_version)["acceptance_mode"])
    params: dict[str, dict[str, Any]] = {}
    for name, entry in declared.items():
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


def _strategy_info(strategy: str, info_fn: Callable[[str], dict[str, Any]] | None) -> dict[str, Any]:
    getter = info_fn or _real_strategy_info
    info = getter(strategy)
    if not isinstance(info, dict) or not isinstance(info.get("params"), dict):
        _fail(f"无法获取策略 {strategy!r} 的参数定义")
    return info


def _parse_single_strategy_param(
    name: str,
    value: Any,
    definition: dict[str, Any],
) -> int | dict[str, int]:
    low = int(definition["low"])
    high = int(definition["high"])
    label = f"strategy_params.{name}"
    if isinstance(value, dict):
        if not definition.get("optimize", True):
            _fail(f"策略参数 {name!r} 不可搜索，只能使用固定整数值")
        _reject_unknown(value, RANGE_KEYS, label)
        if "min" not in value or "max" not in value:
            _fail(f"{label} 范围必须同时包含 min 和 max")
        lo = _require_int(value["min"], f"{label}.min", minimum=low, maximum=high)
        hi = _require_int(value["max"], f"{label}.max", minimum=low, maximum=high)
        if lo > hi:
            _fail(f"{label} 搜索下界不能大于上界")
        step = _require_int(value.get("step", 1), f"{label}.step", minimum=1)
        return {"min": lo, "max": hi, "step": step}
    fixed = _require_int(value, label, minimum=low, maximum=high)
    return fixed


def _default_strategy_params(info: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in sorted(info["params"]):
        definition = info["params"][name]
        if definition.get("optimize", True):
            result[name] = {
                "min": int(definition["low"]),
                "max": int(definition["high"]),
                "step": 1,
            }
    return result


def _parse_strategy_params_section(
    raw: Any,
    base: dict[str, Any] | None,
    info: dict[str, Any],
    *,
    has_base: bool,
) -> dict[str, Any]:
    definitions = info["params"]
    if has_base and base is not None:
        current = copy.deepcopy(base)
    else:
        current = _default_strategy_params(info)
    if raw is not None:
        section = _require_mapping(raw, "strategy_params")
        for name, value in section.items():
            if not isinstance(name, str) or name not in definitions:
                _fail(f"未知策略参数: {name!r}")
            current[name] = _parse_single_strategy_param(name, value, definitions[name])
    # Reject inherited names that are not declared for the effective strategy.
    for name in list(current):
        if name not in definitions:
            _fail(f"未知策略参数: {name!r}")
    return {name: current[name] for name in sorted(current)}


def _parse_single_xgb_value(name: str, value: Any) -> int | float | dict[str, Any]:
    spec = XGB_PARAM_SPECS[name]
    label = f"xgb.{name}"
    if not isinstance(value, dict):
        return _cast_xgb_fixed(name, value, label)
    _reject_unknown(value, XGB_RANGE_KEYS, label)
    if "min" not in value or "max" not in value:
        _fail(f"{label} 范围必须同时包含 min 和 max")
    log_raw = value.get("log", False)
    log_flag = _require_bool(log_raw, f"{label}.log")
    if spec["type"] == "int":
        if log_flag:
            _fail(f"{label} 为整数参数，不支持 log 范围")
        lo = _require_int(value["min"], f"{label}.min", minimum=int(spec["min"]), maximum=int(spec["max"]))
        hi = _require_int(value["max"], f"{label}.max", minimum=int(spec["min"]), maximum=int(spec["max"]))
        if lo > hi:
            _fail(f"{label} 搜索下界不能大于上界")
        if "step" in value and value["step"] is None:
            _fail(f"{label}.step 必须是正整数")
        step = _require_int(value.get("step", 1), f"{label}.step", minimum=1)
        return {"min": lo, "max": hi, "step": step}
    lo = _require_number(value["min"], f"{label}.min", minimum=float(spec["min"]), maximum=float(spec["max"]))
    hi = _require_number(value["max"], f"{label}.max", minimum=float(spec["min"]), maximum=float(spec["max"]))
    if lo > hi:
        _fail(f"{label} 搜索下界不能大于上界")
    step_raw = value.get("step")
    if step_raw is None:
        step: float | None = None
    else:
        step = _require_number(step_raw, f"{label}.step", minimum=0.0)
        if step <= 0.0:
            _fail(f"{label}.step 必须大于 0")
    if log_flag:
        if lo <= 0.0 or hi <= 0.0:
            _fail(f"{label} 使用 log 范围时上下界必须大于 0")
        if step is not None:
            _fail(f"{label} 使用 log 范围时不能同时指定 step")
    return {"min": lo, "max": hi, "step": step, "log": log_flag}


def _default_xgb_section(acceptance_mode: str) -> dict[str, dict[str, Any]]:
    defaults = WAVE_DEFAULT_XGB_PARAMS if acceptance_mode == "wave" else DEFAULT_XGB_PARAMS
    return {
        side: {name: _cast_xgb_fixed(name, defaults[name], f"xgb.{name}") for name in XGB_PARAM_ORDER}
        for side in SIDES
    }


def _parse_xgb_section(
    raw: Any,
    base: dict[str, Any] | None,
    acceptance_mode: str,
) -> dict[str, dict[str, Any]]:
    current = copy.deepcopy(base) if base is not None else _default_xgb_section(acceptance_mode)
    if raw is not None:
        section = _require_mapping(raw, "xgb")
        for side, side_raw in section.items():
            if side not in SIDES:
                _fail(f"xgb 包含未知方向: {side!r}")
            side_section = _require_mapping(side_raw, f"xgb.{side}")
            updated = dict(current[side])
            for name, value in side_section.items():
                if name not in XGB_PARAM_SPECS:
                    _fail(f"xgb.{side} 包含未知参数: {name!r}")
                updated[name] = _parse_single_xgb_value(name, value)
            current[side] = updated
    result: dict[str, dict[str, Any]] = {}
    for side in SIDES:
        side_values = current.get(side, {})
        missing = [name for name in XGB_PARAM_ORDER if name not in side_values]
        if missing:
            _fail(f"xgb.{side} 缺少参数: {missing[0]}")
        result[side] = {name: side_values[name] for name in XGB_PARAM_ORDER}
    return result


def _parse_search_section(raw: Any, base: dict[str, Any] | None) -> dict[str, Any]:
    current = copy.deepcopy(base) if base is not None else copy.deepcopy(DEFAULT_SEARCH)
    if raw is not None:
        section = _require_mapping(raw, "search")
        _reject_unknown(section, SEARCH_KEYS, "search")
        if "strategy_trials" in section:
            current["strategy_trials"] = _require_int(
                section["strategy_trials"], "search.strategy_trials", minimum=0, maximum=MAX_TRIALS
            )
        if "xgb_trials" in section:
            trials_raw = _require_mapping(section["xgb_trials"], "search.xgb_trials")
            for side, value in trials_raw.items():
                if side not in SIDES:
                    _fail(f"search.xgb_trials 包含未知方向: {side!r}")
                current["xgb_trials"][side] = _require_int(
                    value, f"search.xgb_trials.{side}", minimum=0, maximum=MAX_TRIALS
                )
        if "seed" in section:
            current["seed"] = _require_int(
                section["seed"], "search.seed", minimum=0, maximum=2**32 - 1
            )
    return {
        "strategy_trials": int(current["strategy_trials"]),
        "xgb_trials": {
            "B": int(current["xgb_trials"]["B"]),
            "S": int(current["xgb_trials"]["S"]),
        },
        "seed": int(current["seed"]),
    }


def _parse_resources_section(raw: Any, base: dict[str, Any] | None) -> dict[str, Any]:
    current = copy.deepcopy(base) if base is not None else copy.deepcopy(DEFAULT_RESOURCES)
    if raw is not None:
        section = _require_mapping(raw, "resources")
        _reject_unknown(section, RESOURCE_KEYS, "resources")
        if "threads" in section:
            current["threads"] = _require_int(
                section["threads"], "resources.threads", minimum=1, maximum=MAX_THREADS
            )
        if "max_runtime_seconds" in section:
            current["max_runtime_seconds"] = _require_int(
                section["max_runtime_seconds"],
                "resources.max_runtime_seconds",
                minimum=1,
                maximum=MAX_RUNTIME_SECONDS,
            )
        if "max_disk_bytes" in section:
            current["max_disk_bytes"] = _require_int(
                section["max_disk_bytes"],
                "resources.max_disk_bytes",
                minimum=1,
                maximum=MAX_DISK_BYTES,
            )
    return {
        "threads": int(current["threads"]),
        "max_runtime_seconds": int(current["max_runtime_seconds"]),
        "max_disk_bytes": int(current["max_disk_bytes"]),
    }


def _resolve_single(
    raw: Any,
    *,
    default_strategy: str,
    info_fn: Callable[[str], dict[str, Any]] | None,
) -> dict[str, Any]:
    if raw is None:
        raw = {}
    mapping = _require_mapping(raw, "config")
    _reject_unknown(mapping, TOP_LEVEL_KEYS, "config")
    if "schema_version" in mapping:
        version = mapping["schema_version"]
        if isinstance(version, bool) or not isinstance(version, int) or version not in SUPPORTED_SCHEMA_VERSIONS:
            _fail(f"不支持的 schema_version: {version!r}")
    strategy_raw = mapping.get("strategy", default_strategy)
    if not isinstance(strategy_raw, str) or not strategy_raw.strip():
        _fail("strategy 必须是非空字符串")
    info = _strategy_info(strategy_raw, info_fn)
    default_label_mode = str(info.get("label_version") or LABEL_VERSION)
    if "label" in mapping and mapping["label"] is None:
        _fail("label 必须是对象")
    label_cfg = _parse_label_section(mapping.get("label"), None, default_label_mode)
    effective_label = resolve_label_spec(default_label_mode, label_cfg)
    acceptance_mode = str(effective_label["acceptance_mode"])
    for key, label in (
        ("features", "features"),
        ("strategy_params", "strategy_params"),
        ("xgb", "xgb"),
        ("search", "search"),
        ("resources", "resources"),
    ):
        if key in mapping and mapping[key] is None:
            _fail(f"{label} 必须是对象")
    features = _parse_features_section(mapping.get("features"), None)
    windows = (
        _parse_windows_section(mapping["windows"])
        if "windows" in mapping
        else list(DEFAULT_WINDOWS)
    )
    strategy_params = _parse_strategy_params_section(
        mapping.get("strategy_params"), None, info, has_base=False
    )
    xgb = _parse_xgb_section(mapping.get("xgb"), None, acceptance_mode)
    search = _parse_search_section(mapping.get("search"), None)
    resources = _parse_resources_section(mapping.get("resources"), None)
    resolved: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "strategy": strategy_raw,
        "features": features,
        "history_days": validate_history_days(mapping.get("history_days", DEFAULT_HISTORY_DAYS)),
        "windows": windows,  # per-fold fit windows
        "strategy_params": strategy_params,
        "xgb": xgb,
        "search": search,
        "resources": resources,
    }
    if label_cfg is not None:
        resolved["label"] = label_cfg
    return resolved


def _resolve_with_base(
    raw: Any,
    *,
    base: dict[str, Any],
    default_strategy: str,
    info_fn: Callable[[str], dict[str, Any]] | None,
) -> dict[str, Any]:
    if raw is None:
        return copy.deepcopy(base)
    mapping = _require_mapping(raw, "config")
    _reject_unknown(mapping, TOP_LEVEL_KEYS, "config")
    if "schema_version" in mapping:
        version = mapping["schema_version"]
        if isinstance(version, bool) or not isinstance(version, int) or version not in SUPPORTED_SCHEMA_VERSIONS:
            _fail(f"不支持的 schema_version: {version!r}")
    strategy_raw = mapping.get("strategy", base.get("strategy", default_strategy))
    if not isinstance(strategy_raw, str) or not strategy_raw.strip():
        _fail("strategy 必须是非空字符串")
    info = _strategy_info(strategy_raw, info_fn)
    default_label_mode = str(info.get("label_version") or LABEL_VERSION)
    if "label" in mapping and mapping["label"] is None:
        _fail("label 必须是对象")
    label_cfg = _parse_label_section(
        mapping.get("label") if "label" in mapping else None,
        base.get("label"),
        default_label_mode,
    )
    effective_label = resolve_label_spec(default_label_mode, label_cfg)
    acceptance_mode = str(effective_label["acceptance_mode"])
    same_strategy = strategy_raw == base.get("strategy")

    if "features" in mapping and mapping["features"] is None:
        _fail("features 必须是对象")
    features = _parse_features_section(
        mapping.get("features") if "features" in mapping else None,
        base.get("features"),
    )
    windows = (
        _parse_windows_section(mapping["windows"])
        if "windows" in mapping
        else list(base.get("windows", DEFAULT_WINDOWS))
    )
    strategy_params = _parse_strategy_params_section(
        mapping.get("strategy_params") if "strategy_params" in mapping else None,
        base.get("strategy_params") if same_strategy else None,
        info,
        has_base=same_strategy,
    )
    if "xgb" in mapping and mapping["xgb"] is None:
        _fail("xgb 必须是对象")
    xgb_base = base.get("xgb") if same_strategy else None
    xgb = _parse_xgb_section(mapping.get("xgb"), xgb_base, acceptance_mode)
    if "search" in mapping and mapping["search"] is None:
        _fail("search 必须是对象")
    search = _parse_search_section(
        mapping.get("search") if "search" in mapping else None,
        base.get("search"),
    )
    if "resources" in mapping and mapping["resources"] is None:
        _fail("resources 必须是对象")
    resources = _parse_resources_section(
        mapping.get("resources") if "resources" in mapping else None,
        base.get("resources"),
    )
    resolved = {
        "schema_version": SCHEMA_VERSION,
        "strategy": strategy_raw,
        "features": features,
        "history_days": validate_history_days(mapping.get("history_days", base["history_days"])),
        "windows": windows,
        "strategy_params": strategy_params,
        "xgb": xgb,
        "search": search,
        "resources": resources,
    }
    if label_cfg is not None:
        resolved["label"] = label_cfg
    return resolved


def resolve_config(
    raw: dict[str, Any] | None,
    *,
    strategy: str = "Baseline",
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate raw experiment config, inherit omitted fields from baseline, and expand fully."""
    return _resolve_config_with_info(raw, strategy=strategy, baseline=baseline, info_fn=None)


def _resolve_config_with_info(
    raw: dict[str, Any] | None,
    *,
    strategy: str = "Baseline",
    baseline: dict[str, Any] | None = None,
    info_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if baseline is None:
        return _resolve_single(raw, default_strategy=strategy, info_fn=info_fn)
    if not isinstance(baseline, dict):
        _fail("baseline 必须是配置对象")
    base_cfg = _resolve_single(baseline, default_strategy=strategy, info_fn=info_fn)
    return _resolve_with_base(
        raw, base=base_cfg, default_strategy=strategy, info_fn=info_fn
    )


def validate_resources(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate resources from a full config or a resource-only mapping and expand defaults."""
    if raw is None:
        return _parse_resources_section(None, None)
    if not isinstance(raw, dict):
        _fail("resources 必须是对象")
    if "resources" in raw:
        if raw["resources"] is None:
            _fail("resources 必须是对象")
        return _parse_resources_section(raw["resources"], None)
    config_keys = set(raw) & (TOP_LEVEL_KEYS - {"resources"})
    if config_keys:
        # Full config without a resources field inherits defaults.
        return _parse_resources_section(None, None)
    return _parse_resources_section(raw, None)


def capabilities() -> dict[str, Any]:
    """Return JSON-safe capability definitions for strategies, features, search, and resources."""
    strategies: dict[str, Any] = {}
    for name in BUILTIN_STRATEGIES:
        try:
            info = _real_strategy_info(name)
        except Exception:
            continue
        params: dict[str, Any] = {}
        for param_name in sorted(info["params"]):
            entry = info["params"][param_name]
            params[param_name] = {
                "type": "int",
                "min": int(entry["low"]),
                "max": int(entry["high"]),
                "default": int(entry["default"]),
                "optimize": bool(entry.get("optimize", True)),
                "searchable": bool(entry.get("optimize", True)),
            }
        strategies[name] = {
            "label_version": info["label_version"],
            "acceptance_mode": info["acceptance_mode"],
            "strategy_params": params,
        }

    try:
        from .features import feature_column_names

        known_features = list(feature_column_names(use_czsc=True))
    except Exception:
        known_features = []

    windows_defs: dict[str, Any] = {}
    for name in WINDOW_NAMES:
        span = WINDOW_SPECS[name]
        windows_defs[name] = {"days": int(span.days) if span is not None else None}

    xgb_params: dict[str, Any] = {}
    for name in XGB_PARAM_ORDER:
        spec = XGB_PARAM_SPECS[name]
        xgb_params[name] = {
            "type": spec["type"],
            "min": spec["min"],
            "max": spec["max"],
            "default": spec["default"],
            "default_wave": spec["default_wave"],
            "step": 1 if spec["type"] == "int" else None,
            "log_allowed": bool(spec["log_allowed"]),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "supported_schema_versions": list(SUPPORTED_SCHEMA_VERSIONS),
        "strategies": strategies,
        "strategy_names": list(strategies),
        "features": {
            "czsc": {
                "type": "enum",
                "values": ["auto", True, False],
                "default": "auto",
            },
            "ablation": {
                "type": "enum",
                "values": list(ABLATION_MODES),
                "default": "off",
            },
            "include": {
                "type": "string_list",
                "optional": True,
                "default": None,
                "item_prefix": "%",
            },
            "exclude": {
                "type": "string_list",
                "optional": True,
                "default": [],
                "item_prefix": "%",
            },
            "known_builtin_features": known_features,
            "forbidden_prefixes": list(_FORBIDDEN_FEATURE_PREFIXES),
        },
        "label": {
            "kinds": list(LABEL_KINDS),
            "tp_atr": {"type": "float", "min": 0.5, "max": 10.0, "default": 2.5},
            "sl_atr": {"type": "float", "min": 0.5, "max": 10.0, "default": 2.0},
            "horizon_hours": {"type": "int", "min": 12, "max": 336, "default": 72},
            "fee_bps": {"type": "float", "min": 0.0, "max": 200.0, "default": DEFAULT_FEE_BPS},
            "slippage_bps": {
                "type": "float",
                "min": 0.0,
                "max": 100.0,
                "default": DEFAULT_SLIPPAGE_BPS,
            },
        },
        "history_days": {
            "default": DEFAULT_HISTORY_DAYS,
            "min": MIN_HISTORY_DAYS,
            "alternative": "full",
            "includes_holdout_days": 365,
            "scope": "trailing days within the study snapshot",
        },
        "windows": {
            "allowed": list(WINDOW_NAMES),
            "default": list(DEFAULT_WINDOWS),
            "definitions": windows_defs,
        },
        "strategy_params": {
            "type": "int",
            "range_keys": ["min", "max", "step"],
            "definitions": {name: data["strategy_params"] for name, data in strategies.items()},
        },
        "xgb": {
            "sides": list(SIDES),
            "param_order": list(XGB_PARAM_ORDER),
            "params": xgb_params,
            "range_keys": ["min", "max", "step", "log"],
            "default": copy.deepcopy(DEFAULT_XGB_PARAMS),
            "default_wave": copy.deepcopy(WAVE_DEFAULT_XGB_PARAMS),
        },
        "search": {
            "strategy_trials": {"type": "int", "min": 0, "max": MAX_TRIALS, "default": 0},
            "xgb_trials": {
                "type": "object",
                "sides": list(SIDES),
                "min": 0,
                "max": MAX_TRIALS,
                "default": {"B": 0, "S": 0},
            },
            "seed": {"type": "int", "min": 0, "max": 2**32 - 1, "default": DEFAULT_SEED},
            "default": copy.deepcopy(DEFAULT_SEARCH),
        },
        "resources": {
            "threads": {
                "type": "int",
                "min": 1,
                "max": MAX_THREADS,
                "default": DEFAULT_THREADS,
            },
            "max_runtime_seconds": {
                "type": "int",
                "min": 1,
                "max": MAX_RUNTIME_SECONDS,
                "default": DEFAULT_MAX_RUNTIME_SECONDS,
            },
            "max_disk_bytes": {
                "type": "int",
                "min": 1,
                "max": MAX_DISK_BYTES,
                "default": DEFAULT_MAX_DISK_BYTES,
                "optional": True,
            },
            "default": copy.deepcopy(DEFAULT_RESOURCES),
        },
        "defaults": {
            "features": copy.deepcopy(DEFAULT_FEATURES),
            "history_days": DEFAULT_HISTORY_DAYS,
            "windows": list(DEFAULT_WINDOWS),
            "search": copy.deepcopy(DEFAULT_SEARCH),
            "resources": copy.deepcopy(DEFAULT_RESOURCES),
        },
    }
