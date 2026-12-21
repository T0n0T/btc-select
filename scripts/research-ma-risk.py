#!/usr/bin/env python3
"""Exploratory stage-1/stage-2 offline MA-risk study on cropped continuous 15m OHLCV.

Research-only runner: uses the shared NominalMarket contract, makes no web calls,
has no desktop connection, does not activate models, and refuses an existing
output directory. Stage 1 simulates price/MA144 rule entries and matched random
controls; stage 2 fits a walk-forward XGBRegressor only for hard_stop_ma48.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from btc_select.candles import STEP, aggregate
from btc_select.experiment_config import validate_resources
from btc_select.ma_cross_research import calendar_folds
from btc_select.ma_cross_strategy import crossing_events, ma_context
from btc_select.training import _build_xgb_training_params
from btc_select.validation import normalize_ohlcv_frame, to_json_safe

ROOT = Path(__file__).resolve().parents[1]
POLICY_NAMES = (
    "baseline_ma48",
    "hard_stop_ma48",
    "hard_stop_be15",
    "hard_stop_stagnation",
    "structure_invalidity",
    "time_exit",
)
SIDES = ("B", "S")
XGB_KEYS = (
    "n_estimators",
    "max_depth",
    "learning_rate",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
)
STEP_NS = int(STEP.value)
FOUR_HOURS_NS = int(pd.Timedelta(hours=4).value)
DEFAULT_ATR_MULTIPLE = 1.5
DEFAULT_STOP_CAP = 0.025


def _write_json(path: Path, document: Any) -> None:
    text = json.dumps(to_json_safe(document), ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _finite(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{label} must be finite" + (" and positive" if positive else ""))
    return number


def _integer(value: Any, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    return int(value)


def _timestamp(value: Any, label: str) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(value)
    except Exception as exc:
        raise ValueError(f"{label} is not a timestamp") from exc
    if stamp.tzinfo is None:
        raise ValueError(f"{label} must include UTC timezone")
    stamp = stamp.tz_convert("UTC")
    if stamp.floor(pd.Timedelta(hours=4)) != stamp:
        raise ValueError(f"{label} must be a UTC 4h boundary")
    return stamp


def _validate_policy(name: str, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TypeError(f"Policy {name} must be an object")
    if name == "baseline_ma48":
        if set(raw) != {"ma"} or raw.get("ma") != 48:
            raise ValueError("baseline_ma48 must be {'ma': 48}")
        return {"ma": 48}
    if name == "hard_stop_ma48":
        if set(raw) != {"ma", "hard_stop", "atr_multiple", "stop_cap"} or raw.get("ma") != 48 or raw.get("hard_stop") is not True:
            raise ValueError("hard_stop_ma48 must set ma=48, hard_stop=true, atr_multiple and stop_cap")
        stop_cap = _finite(raw["stop_cap"], "stop_cap", positive=True)
        if stop_cap >= 1:
            raise ValueError("stop_cap must be a fraction below 1")
        return {
            "ma": 48,
            "hard_stop": True,
            "atr_multiple": _finite(raw["atr_multiple"], "atr_multiple", positive=True),
            "stop_cap": stop_cap,
        }
    if name == "hard_stop_be15":
        base = _validate_policy("hard_stop_ma48", {k: v for k, v in raw.items() if k != "breakeven_r"}) if set(raw) == {"ma", "hard_stop", "atr_multiple", "stop_cap", "breakeven_r"} else None
        if base is None:
            raise ValueError("hard_stop_be15 must be hard_stop_ma48 plus breakeven_r")
        trigger = _finite(raw["breakeven_r"], "breakeven_r", positive=True)
        if not math.isclose(trigger, 1.5, rel_tol=0, abs_tol=1e-12):
            raise ValueError("hard_stop_be15 requires breakeven_r = 1.5")
        return {**base, "breakeven_r": trigger}
    if name == "hard_stop_stagnation":
        if set(raw) != {"ma", "hard_stop", "atr_multiple", "stop_cap", "stagnation_bars", "min_move_pct"}:
            raise ValueError("hard_stop_stagnation must be hard_stop_ma48 plus stagnation_bars and min_move_pct")
        base = _validate_policy("hard_stop_ma48", {k: raw[k] for k in ("ma", "hard_stop", "atr_multiple", "stop_cap")})
        move = _finite(raw["min_move_pct"], "min_move_pct")
        if not 0 <= move < 100:
            raise ValueError("min_move_pct must be in [0, 100)")
        return {
            **base,
            "stagnation_bars": _integer(raw["stagnation_bars"], "stagnation_bars", minimum=1),
            "min_move_pct": move,
        }
    if name == "structure_invalidity":
        if set(raw) != {"ma", "hard_stop"} or raw.get("ma") != 144 or raw.get("hard_stop") is not True:
            raise ValueError("structure_invalidity must be {'ma': 144, 'hard_stop': true} using default ATR1.5/cap2.5%")
        return {"ma": 144, "hard_stop": True}
    if name == "time_exit":
        if set(raw) != {"ma", "hard_stop", "max_holding_bars"} or raw.get("ma") != 48 or raw.get("hard_stop") is not True:
            raise ValueError("time_exit must be {'ma': 48, 'hard_stop': true, 'max_holding_bars': 18}")
        bars = _integer(raw["max_holding_bars"], "max_holding_bars", minimum=1)
        if bars != 18:
            raise ValueError("time_exit max_holding_bars is frozen at 18 (72h)")
        return {"ma": 48, "hard_stop": True, "max_holding_bars": 18}
    raise ValueError(f"Unexpected policy {name}")


def _load_config(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Cannot read config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise TypeError("Config must be a JSON object")
    allowed = {
        "study", "start_inclusive", "end_exclusive", "fit_start", "followup_days",
        "crossing", "seed", "random_draws", "resources", "costs", "policies", "model",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown config fields: {unknown}")
    cfg: dict[str, Any] = {"study": str(raw.get("study", "ma-risk-4h"))}
    for key in ("start_inclusive", "end_exclusive", "fit_start"):
        cfg[key] = _timestamp(raw.get(key), key)
    followup_days = _integer(raw.get("followup_days"), "followup_days", minimum=1)
    if followup_days > 90:
        raise ValueError("followup_days must be between 1 and 90")
    validation_end = cfg["end_exclusive"] - pd.Timedelta(days=followup_days)
    if not cfg["start_inclusive"] < cfg["fit_start"] < validation_end < cfg["end_exclusive"]:
        raise ValueError("Expected start_inclusive < fit_start < end_exclusive - followup_days < end_exclusive")
    cfg["followup_days"] = followup_days
    if raw.get("crossing") != "price_ma144":
        raise ValueError("crossing must be price_ma144")
    cfg["crossing"] = "price_ma144"
    cfg["seed"] = _integer(raw.get("seed"), "seed", minimum=0)
    cfg["random_draws"] = _integer(raw.get("random_draws"), "random_draws", minimum=1)
    resources = validate_resources(raw.get("resources"))
    if not 1 <= resources["threads"] <= 2:
        raise ValueError("resources.threads must be 1 or 2")
    if resources["max_runtime_seconds"] > 900:
        raise ValueError("resources.max_runtime_seconds must stay at or below 900 (15 minutes)")
    cfg["resources"] = resources

    costs_raw = raw.get("costs")
    if not isinstance(costs_raw, dict) or set(costs_raw) != {"taker_fee", "slippage"}:
        raise ValueError("costs must be exactly {taker_fee, slippage}; no funding, leverage or risk keys")
    taker_fee = _finite(costs_raw["taker_fee"], "costs.taker_fee")
    if not 0 <= taker_fee < 1:
        raise ValueError("costs.taker_fee must be in [0, 1)")
    slippage = _finite(costs_raw["slippage"], "costs.slippage")
    if slippage < 0:
        raise ValueError("costs.slippage must be non-negative")
    cfg["costs"] = {"taker_fee": taker_fee, "slippage": slippage}

    policies_raw = raw.get("policies")
    if not isinstance(policies_raw, dict) or set(policies_raw) != set(POLICY_NAMES):
        raise ValueError(f"policies must be exactly {list(POLICY_NAMES)}")
    cfg["policies"] = {name: _validate_policy(name, policies_raw[name]) for name in POLICY_NAMES}

    model_raw = raw.get("model")
    expected_model = {"policy", "enabled", "fit_window", "min_fit_samples", "prediction_threshold", "xgb"}
    if not isinstance(model_raw, dict) or set(model_raw) != expected_model:
        raise ValueError("model must contain policy, enabled, fit_window, min_fit_samples, prediction_threshold and xgb")
    if model_raw["policy"] != "hard_stop_ma48":
        raise ValueError("model.policy is frozen at hard_stop_ma48")
    if type(model_raw["enabled"]) is not bool:
        raise ValueError("model.enabled must be boolean")
    if model_raw["fit_window"] != "full":
        raise ValueError("model.fit_window must be 'full'")
    threshold = _finite(model_raw["prediction_threshold"], "model.prediction_threshold")
    if threshold != 0.0:
        raise ValueError("model.prediction_threshold is pre-frozen at 0.0")
    xgb_raw = model_raw["xgb"]
    if not isinstance(xgb_raw, dict) or set(xgb_raw) != set(XGB_KEYS):
        raise ValueError(f"model.xgb must contain exactly {list(XGB_KEYS)}")
    xgb = {
        "n_estimators": _integer(xgb_raw["n_estimators"], "xgb.n_estimators", minimum=1),
        "max_depth": _integer(xgb_raw["max_depth"], "xgb.max_depth", minimum=1),
        "learning_rate": _finite(xgb_raw["learning_rate"], "xgb.learning_rate", positive=True),
        "min_child_weight": _finite(xgb_raw["min_child_weight"], "xgb.min_child_weight"),
        "subsample": _finite(xgb_raw["subsample"], "xgb.subsample", positive=True),
        "colsample_bytree": _finite(xgb_raw["colsample_bytree"], "xgb.colsample_bytree", positive=True),
        "reg_lambda": _finite(xgb_raw["reg_lambda"], "xgb.reg_lambda"),
    }
    if xgb["min_child_weight"] < 0 or xgb["reg_lambda"] < 0:
        raise ValueError("xgb min_child_weight and reg_lambda must be non-negative")
    if xgb["subsample"] > 1 or xgb["colsample_bytree"] > 1:
        raise ValueError("xgb subsample and colsample_bytree must be in (0, 1]")
    cfg["model"] = {
        "policy": "hard_stop_ma48",
        "enabled": model_raw["enabled"],
        "fit_window": "full",
        "min_fit_samples": _integer(model_raw["min_fit_samples"], "model.min_fit_samples", minimum=1),
        "prediction_threshold": 0.0,
        "xgb": xgb,
    }
    return cfg


def _read_ohlcv(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".feather", ".arrow"):
        raw = pd.read_feather(path)
    elif suffix == ".parquet":
        raw = pd.read_parquet(path)
    elif suffix == ".csv":
        raw = pd.read_csv(path)
    else:
        try:
            raw = pd.read_feather(path)
        except (OSError, ValueError, TypeError):
            raw = pd.read_csv(path)
    missing = [c for c in ("date", "open", "high", "low", "close", "volume") if c not in raw.columns]
    if missing:
        raise ValueError(f"Data is missing required columns: {missing}")
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"], utc=True, errors="raise").dt.as_unit("ns")
    return raw[["date", "open", "high", "low", "close", "volume"]]


def _load_frame(path: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    if not path.is_file():
        raise ValueError(f"Data file does not exist: {path}")
    raw = _read_ohlcv(path)
    start, end = cfg["start_inclusive"], cfg["end_exclusive"]
    cropped = raw.loc[raw["date"].ge(start) & raw["date"].lt(end)].reset_index(drop=True)
    frame = normalize_ohlcv_frame(cropped)
    expected = pd.date_range(start, end, freq=STEP, inclusive="left").as_unit("ns")
    if not pd.DatetimeIndex(frame["date"]).as_unit("ns").equals(expected):
        raise ValueError("--data must exactly cover the cropped continuous 15m UTC interval")
    prices = frame[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Data contains non-positive or non-finite prices")
    if (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Data contains high below open/close/low")
    if (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Data contains low above open/close/high")
    volume = frame["volume"].to_numpy(dtype=float)
    if not np.isfinite(volume).all() or (volume < 0).any():
        raise ValueError("Data contains invalid volume")
    return frame


def _prepare(frame: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    start, end, fit_start = cfg["start_inclusive"], cfg["end_exclusive"], cfg["fit_start"]
    four_hours = pd.Timedelta(hours=4)
    validation_end = end - pd.Timedelta(days=cfg["followup_days"])
    if not fit_start < validation_end < end:
        raise ValueError("fit_start must precede validation end and end-exclusive cutoff")
    folds = calendar_folds(fit_start, validation_end)
    if not folds or folds[0]["val_start"] != fit_start or folds[-1]["val_end"] != validation_end:
        raise ValueError("Quarterly folds must run from fit_start through end-followup")
    bars = aggregate(frame, "4h").reset_index(drop=True)
    if len(bars) * 16 != len(frame) or bars["date"].iloc[0] != start or bars["date"].iloc[-1] + four_hours != end:
        raise ValueError("Data must aggregate into complete continuous 4h bars")
    context = ma_context(bars)
    feature_cols = [c for c in context.columns if isinstance(c, str) and c.startswith("%-")]
    if not feature_cols:
        raise ValueError("ma_context produced no features")
    feature_matrix = context[feature_cols].to_numpy(dtype=float)
    finite = np.isfinite(feature_matrix).all(axis=1)
    atr_price = context["%-atr_pct_4h"].to_numpy(dtype=float) * context["close"].to_numpy(dtype=float)
    spread = context["%-spread_price_ma144_4h"].to_numpy(dtype=float)
    up_series, down_series = crossing_events(pd.Series(spread))
    up = up_series.to_numpy(dtype=bool)
    down = down_series.to_numpy(dtype=bool)
    distance = context["%-distance_ma200_4h"].to_numpy(dtype=float)
    slope = context["%-slope_ma200_4h"].to_numpy(dtype=float)
    phase = np.select(
        [(distance > 0) & (slope > 0), (distance < 0) & (slope < 0)],
        ["up", "down"],
        default="mixed",
    ).astype(str)
    date4 = pd.DatetimeIndex(context["date"]).as_unit("ns")
    decision_dt = date4 + four_hours
    decision_ns = decision_dt.asi8.astype(np.int64)
    times_ns = pd.DatetimeIndex(frame["date"]).as_unit("ns").asi8.astype(np.int64)
    m = len(context)
    if m > 1 and not np.array_equal(date4[1:].asi8, decision_ns[:-1]):
        raise ValueError("4h bars are not continuous")
    for j in range(m - 1):
        if times_ns[(j + 1) * 16] != decision_ns[j]:
            raise ValueError("15m and 4h boundaries are not aligned")
    validation_end_ns = int(validation_end.as_unit("ns").value)
    fit_start_ns = int(fit_start.as_unit("ns").value)
    end_ns = int(end.as_unit("ns").value)
    period = np.full(m, "outside", dtype=object)
    period[decision_ns < fit_start_ns] = "warmup"
    period[(decision_ns >= fit_start_ns) & (decision_ns < validation_end_ns)] = "validation"
    period[(decision_ns >= validation_end_ns) & (decision_ns < end_ns)] = "followup"
    period[decision_ns == end_ns] = "cutoff"
    fold_of_j = np.full(m, -1, dtype=np.int64)
    for fold in folds:
        lo = int(fold["val_start"].as_unit("ns").value)
        hi = int(fold["val_end"].as_unit("ns").value)
        mask = (decision_ns >= lo) & (decision_ns < hi)
        fold_of_j[mask] = fold["fold_index"]
    return {
        "folds": folds,
        "validation_end": validation_end,
        "validation_end_ns": validation_end_ns,
        "bars": bars,
        "context": context,
        "feature_cols": feature_cols,
        "feature_matrix": feature_matrix,
        "finite": finite,
        "atr_price": atr_price,
        "spread": spread,
        "up": up,
        "down": down,
        "phase": phase,
        "date4_ns": date4.asi8.astype(np.int64),
        "decision_dt": decision_dt,
        "decision_ns": decision_ns,
        "fold_of_j": fold_of_j,
        "period": period,
        "end_ns": end_ns,
        "close4": context["close"].to_numpy(dtype=float),
        "high4": context["high"].to_numpy(dtype=float),
        "low4": context["low"].to_numpy(dtype=float),
        "m": m,
        "n": len(frame),
    }


def _side_view(prep: dict[str, Any], side: str) -> dict[str, Any]:
    spread = prep["spread"]
    eligible = spread > 0 if side == "B" else spread < 0
    signal = prep["up"] if side == "B" else prep["down"]
    finite = prep["finite"]
    decision_ns = prep["decision_ns"]
    m = prep["m"]
    j_index = np.arange(m)
    # Include the last complete 4h decision at the market cutoff so its signal is
    # reported as unfilled in separate inventory, outside validation folds.
    tradable = finite & (j_index <= m - 1) & (decision_ns <= prep["end_ns"])
    validation_mask_j = tradable & (prep["fold_of_j"] >= 0)
    candidate_js = np.flatnonzero(validation_mask_j & eligible).astype(np.int64)
    rule_js = np.flatnonzero(signal & tradable).astype(np.int64)
    rule_val_js = np.flatnonzero(signal & validation_mask_j).astype(np.int64)
    if not np.isin(rule_val_js, candidate_js).all():
        raise ValueError(f"{side} validation rule entry outside eligible candidate pool")
    eligible_series = pd.Series(eligible)
    leg = (~eligible_series).cumsum().to_numpy(dtype=np.int64)
    age_bars = (eligible_series.groupby(leg).cumsum() - 1).to_numpy(dtype=np.int64)
    age_hours = (age_bars * 4).astype(float)
    age_bucket = pd.cut(
        pd.Series(age_hours), bins=[0, 24, 72, np.inf], right=False, labels=["0-24", "24-72", "72+"]
    ).astype(str).to_numpy()
    # Request every validation candidate plus every rule alert (warm-up and follow-up).
    request_js = np.unique(np.concatenate([candidate_js, rule_js])).astype(np.int64)
    request_df = pd.DataFrame(
        {
            "signal_index": request_js,
            "decision_dt": prep["decision_dt"].take(request_js),
            "decision_ns": decision_ns[request_js],
            "atr": prep["atr_price"][request_js],
            "fold": prep["fold_of_j"][request_js],
            "period": prep["period"][request_js],
            "phase": prep["phase"][request_js],
            "age_bucket": age_bucket[request_js],
            "age_hours": age_hours[request_js],
            "leg": leg[request_js],
            "is_rule": np.isin(request_js, rule_js),
            "is_validation_candidate": np.isin(request_js, candidate_js),
        }
    )
    return {
        "side": side,
        "eligible": eligible,
        "leg": leg,
        "age_bucket": age_bucket,
        "age_hours": age_hours,
        "candidate_js": candidate_js,
        "rule_js": rule_js,
        "request_df": request_df,
        "request_pos": {int(j): i for i, j in enumerate(request_js)},
    }


def _features_table(prep: dict[str, Any], side_views: dict[str, dict[str, Any]]) -> pd.DataFrame:
    pieces = []
    for side in SIDES:
        view = side_views[side]
        req = view["request_df"]
        rule_rows = req.loc[req["is_rule"]].reset_index(drop=True)
        if rule_rows.empty:
            continue
        js = rule_rows["signal_index"].to_numpy(dtype=np.int64)
        decision_times = pd.to_datetime(rule_rows["decision_dt"], utc=True).dt.as_unit("ns").reset_index(drop=True)
        piece = pd.DataFrame(
            {
                "side": side,
                "signal_index": js,
                "decision_ns": rule_rows["decision_ns"].to_numpy(dtype=np.int64),
                "decision_time": decision_times,
                "entry_time": decision_times,
                "fold": rule_rows["fold"].to_numpy(dtype=np.int64),
                "period": rule_rows["period"].to_numpy(),
                "phase": rule_rows["phase"].to_numpy(),
                "age_bucket": rule_rows["age_bucket"].to_numpy(),
                "age_hours": rule_rows["age_hours"].to_numpy(dtype=float),
                "atr_4h": prep["atr_price"][js],
            }
        )
        for col_index, col in enumerate(prep["feature_cols"]):
            piece[col] = prep["feature_matrix"][js, col_index]
        pieces.append(piece)
    if not pieces:
        return pd.DataFrame(columns=["side", "signal_index", "decision_ns", "decision_time", "entry_time", "fold", "period", "phase", "age_bucket", "age_hours", "atr_4h", *prep["feature_cols"]])
    return pd.concat(pieces, ignore_index=True).sort_values(["decision_ns", "side"]).reset_index(drop=True)


def _pick(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


def _numeric(df: pd.DataFrame, column: str | None) -> np.ndarray:
    if column is None:
        return np.full(len(df), np.nan, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)


def _fallback_excursions(out: pd.DataFrame, market_ctx: dict[str, Any], side: str) -> tuple[np.ndarray, np.ndarray]:
    """Conservative whole-bar fallback when NominalMarket does not expose MAE/MFE."""
    dates_ns = market_ctx["dates_ns"]
    highs = market_ctx["highs"]
    lows = market_ctx["lows"]
    n = len(out)
    mae = np.full(n, np.nan, dtype=float)
    mfe = np.full(n, np.nan, dtype=float)
    entry_prices = np.where(np.isfinite(out["entry_raw_price"].to_numpy(float)), out["entry_raw_price"].to_numpy(float), out["entry_price"].to_numpy(float))
    entry_times = out["entry_time"]
    exit_times = out["exit_time"]
    status = out["status"].to_numpy()
    for i in range(n):
        if status[i] != "closed" or pd.isna(entry_times.iloc[i]) or pd.isna(exit_times.iloc[i]):
            continue
        entry_price = float(entry_prices[i])
        if not math.isfinite(entry_price) or entry_price <= 0:
            continue
        entry_ns = int(entry_times.iloc[i].as_unit("ns").value)
        exit_ns = int(exit_times.iloc[i].as_unit("ns").value)
        a = int(np.searchsorted(dates_ns, entry_ns, side="left"))
        b = int(np.searchsorted(dates_ns, exit_ns, side="left")) - 1
        if a >= len(dates_ns):
            continue
        if b < a:
            hi = lo = entry_price
        else:
            b = min(b, len(dates_ns) - 1)
            hi = float(highs[a : b + 1].max())
            lo = float(lows[a : b + 1].min())
        if side == "B":
            mfe[i] = max(0.0, (hi - entry_price) / entry_price)
            mae[i] = max(0.0, (entry_price - lo) / entry_price)
        else:
            mfe[i] = max(0.0, (entry_price - lo) / entry_price)
            mae[i] = max(0.0, (hi - entry_price) / entry_price)
    return mae, mfe


def _canonicalize_outcomes(
    raw: pd.DataFrame,
    request: pd.DataFrame,
    frame: pd.DataFrame,
    market_ctx: dict[str, Any],
    side: str,
    policy_effective: dict[str, Any],
    costs: dict[str, Any],
) -> pd.DataFrame:
    """Normalize the public NominalMarket.labels columns without changing its fills."""
    out = raw.reset_index(drop=True).copy()
    req = request.reset_index(drop=True)
    sign = 1.0 if side == "B" else -1.0
    decision_time = pd.to_datetime(req["decision_dt"], utc=True).dt.as_unit("ns").reset_index(drop=True)
    out["decision_time"] = decision_time
    for column in ("entry_time", "exit_time", "label_available_time", "mark_time"):
        if column in out.columns:
            out[column] = pd.to_datetime(out[column], utc=True).dt.as_unit("ns")
    if "entry_time" not in out.columns:
        out["entry_time"] = decision_time
    if "status" not in out.columns:
        out["status"] = np.where(out.get("exit_time", pd.Series(pd.NaT)).notna(), "closed", "right_censored")
    out["status"] = out["status"].astype(str)
    closed_mask = out["status"].eq("closed").to_numpy()
    if "exit_time" not in out.columns:
        raise ValueError("NominalMarket.labels must expose exit_time")
    if closed_mask.any() and out.loc[closed_mask, "exit_time"].isna().any():
        raise ValueError("Closed nominal outcomes must expose exit_time")
    if "exit_reason" not in out.columns:
        reason_col = _pick(out, ("primary_exit_reason", "reason", "exit_reasons"))
        if reason_col is None:
            out["exit_reason"] = None
        elif reason_col == "exit_reasons":
            out["exit_reason"] = out[reason_col].map(
                lambda value: value[0] if isinstance(value, (list, tuple)) and value else value
            )
        else:
            out["exit_reason"] = out[reason_col]
    if "exit_reasons" not in out.columns:
        out["exit_reasons"] = out["exit_reason"].map(
            lambda value: (value,) if isinstance(value, str) and value else (tuple(value) if isinstance(value, (list, tuple)) else ())
        )
    if "gap_stop" not in out.columns:
        out["gap_stop"] = False
    out["gap_stop"] = out["gap_stop"].fillna(False).astype(bool)

    entry_fill_col = _pick(out, ("entry_fill", "entry_price", "fill_entry_price"))
    if entry_fill_col is None:
        raise ValueError("NominalMarket.labels must expose entry price/fill")
    out["entry_price"] = _numeric(out, entry_fill_col)
    entry_raw_col = _pick(out, ("entry_raw_price", "entry_raw", "raw_entry_price", "entry_signal_price"))
    out["entry_raw_price"] = _numeric(out, entry_raw_col) if entry_raw_col else out["entry_price"].to_numpy(float)
    exit_fill_col = _pick(out, ("exit_fill", "exit_price", "fill_exit_price"))
    out["exit_price"] = _numeric(out, exit_fill_col)
    exit_raw_col = _pick(out, ("exit_raw_price", "exit_raw", "raw_exit_price", "exit_signal_price"))
    out["exit_raw_price"] = _numeric(out, exit_raw_col) if exit_raw_col else out["exit_price"].to_numpy(float)

    net_col = _pick(out, ("exit_net_return", "net_return", "net_return_after_costs"))
    if net_col is not None:
        net = _numeric(out, net_col)
    else:
        entry = out["entry_price"].to_numpy(float)
        exit_ = out["exit_price"].to_numpy(float)
        taker = float(costs["taker_fee"])
        with np.errstate(divide="ignore", invalid="ignore"):
            net = np.where(
                closed_mask & np.isfinite(entry) & (entry > 0) & np.isfinite(exit_),
                (sign * (exit_ - entry) - taker * (entry + exit_)) / entry,
                np.nan,
            )
    out["exit_net_return"] = net
    out["net_return"] = net

    raw_entry = out["entry_raw_price"].to_numpy(float)
    raw_exit = out["exit_raw_price"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_return = np.where(
            closed_mask & np.isfinite(raw_entry) & (raw_entry > 0) & np.isfinite(raw_exit),
            sign * (raw_exit - raw_entry) / raw_entry,
            np.nan,
        )
    out["raw_return"] = raw_return
    gross_col = _pick(out, ("gross_return", "gross_exit_return", "exit_gross_return"))
    if gross_col is not None:
        gross = _numeric(out, gross_col)
    else:
        entry = out["entry_price"].to_numpy(float)
        exit_ = out["exit_price"].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            gross = np.where(
                closed_mask & np.isfinite(entry) & (entry > 0) & np.isfinite(exit_),
                sign * (exit_ - entry) / entry,
                np.nan,
            )
    out["gross_return"] = gross
    total_cost_col = _pick(out, ("total_cost", "total_costs", "cost_return"))
    total_cost = _numeric(out, total_cost_col) if total_cost_col else raw_return - net
    out["total_cost"] = total_cost
    fee_col = _pick(out, ("fee_cost", "fees_cost", "total_fee_cost", "fee_return"))
    if fee_col is not None:
        fee_cost = _numeric(out, fee_col)
    else:
        entry = out["entry_price"].to_numpy(float)
        exit_ = out["exit_price"].to_numpy(float)
        taker = float(costs["taker_fee"])
        with np.errstate(divide="ignore", invalid="ignore"):
            fee_cost = np.where(
                closed_mask & np.isfinite(entry) & (entry > 0) & np.isfinite(exit_),
                taker * (entry + exit_) / entry,
                np.nan,
            )
    out["fee_cost"] = fee_cost
    slip_col = _pick(out, ("slippage_cost", "slip_cost", "slippage_return"))
    out["slippage_cost"] = _numeric(out, slip_col) if slip_col else total_cost - fee_cost
    funding_col = _pick(out, ("funding_cost", "funding_return"))
    out["funding_cost"] = _numeric(out, funding_col) if funding_col else 0.0
    risk_col = _pick(out, ("initial_risk_price", "risk_price", "initial_risk", "stop_distance_price"))
    atr = req["atr"].to_numpy(dtype=float)
    if risk_col is not None:
        risk_price = _numeric(out, risk_col)
    else:
        mult = float(policy_effective.get("atr_multiple", DEFAULT_ATR_MULTIPLE) or DEFAULT_ATR_MULTIPLE)
        cap = float(policy_effective.get("stop_cap", DEFAULT_STOP_CAP) or DEFAULT_STOP_CAP)
        entry = np.abs(out["entry_price"].to_numpy(float))
        risk_price = np.minimum(mult * atr, cap * entry)
    out["initial_risk_price"] = risk_price
    risk_return_col = _pick(out, ("initial_risk_return", "initial_risk_fraction", "risk_return", "initial_risk_pct", "risk_pct"))
    entry = out["entry_price"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        risk_return = _numeric(out, risk_return_col) if risk_return_col else risk_price / entry
        risk_return = np.where(np.isfinite(risk_return) & (risk_return > 0), risk_return, np.nan)
    out["initial_risk_return"] = risk_return
    r_col = _pick(out, ("r_multiple", "r_return", "risk_multiple", "r_multiple_net", "r"))
    out["r_multiple"] = _numeric(out, r_col) if r_col else net / risk_return
    hold_col = _pick(out, ("holding_hours", "holding_time_hours", "hours"))
    if hold_col is not None:
        holding_hours = _numeric(out, hold_col)
    else:
        entry_ns = out["entry_time"].astype("int64").to_numpy(dtype=np.int64) if out["entry_time"].dtype.kind == "M" else pd.DatetimeIndex(out["entry_time"]).asi8
        exit_ns = pd.DatetimeIndex(out["exit_time"]).asi8
        holding_hours = np.where(closed_mask & (exit_ns >= 0), (exit_ns - entry_ns) / 3_600_000_000_000.0, np.nan)
    out["holding_hours"] = holding_hours
    observed_col = _pick(out, ("observed_holding_hours", "holding_observed_hours"))
    if observed_col is not None:
        observed_holding = _numeric(out, observed_col)
    else:
        entry_ns_obs = pd.DatetimeIndex(out["entry_time"]).asi8
        exit_ns_obs = pd.DatetimeIndex(out["exit_time"]).asi8
        cutoff_ns = int(pd.DatetimeIndex(frame["date"]).as_unit("ns").asi8[-1]) + STEP_NS
        observed_holding = np.where(
            closed_mask & (exit_ns_obs >= 0),
            (exit_ns_obs - entry_ns_obs) / 3_600_000_000_000.0,
            np.where(
                out["status"].eq("right_censored").to_numpy(dtype=bool) & (entry_ns_obs >= 0),
                (cutoff_ns - entry_ns_obs) / 3_600_000_000_000.0,
                np.nan,
            ),
        )
    out["observed_holding_hours"] = observed_holding
    hold_bars_col = _pick(out, ("holding_bars", "bars_held"))
    out["holding_bars"] = _numeric(out, hold_bars_col) if hold_bars_col else np.nan

    if "label_available_time" not in out.columns:
        out["label_available_time"] = out["exit_time"].where(out["status"].eq("closed"))
    out["label_available_time"] = pd.to_datetime(out["label_available_time"], utc=True).dt.as_unit("ns")

    mae_values = None
    mfe_values = None
    mae_col = _pick(out, ("mae_return", "mae_fraction", "adverse_excursion_return", "mae"))
    mfe_col = _pick(out, ("mfe_return", "mfe_fraction", "favorable_excursion_return", "mfe"))
    if mae_col is not None:
        mae_values = np.abs(_numeric(out, mae_col))
    if mfe_col is not None:
        mfe_values = np.abs(_numeric(out, mfe_col))
    if mae_values is None or mfe_values is None:
        fb_mae, fb_mfe = _fallback_excursions(out, market_ctx, side)
        if mae_values is None:
            mae_values = fb_mae
        else:
            mae_values = np.where(np.isfinite(mae_values), mae_values, fb_mae)
        if mfe_values is None:
            mfe_values = fb_mfe
        else:
            mfe_values = np.where(np.isfinite(mfe_values), mfe_values, fb_mfe)
    # Preserve excursions for every status, including right-censored observations
    # through the cutoff (and unfilled rows stay NaN from the simulator).
    out["mae_return"] = mae_values
    out["mfe_return"] = mfe_values
    out["mae_pct"] = out["mae_return"] * 100.0
    out["mfe_pct"] = out["mfe_return"] * 100.0
    mae_r_existing = _numeric(out, "mae_r") if "mae_r" in out.columns else None
    mfe_r_existing = _numeric(out, "mfe_r") if "mfe_r" in out.columns else None
    with np.errstate(divide="ignore", invalid="ignore"):
        out["mae_r"] = mae_r_existing if mae_r_existing is not None else out["mae_return"] / risk_return
        out["mfe_r"] = mfe_r_existing if mfe_r_existing is not None else out["mfe_return"] / risk_return
    return out


def _simulate_request(
    market: Any,
    request: pd.DataFrame,
    frame: pd.DataFrame,
    market_ctx: dict[str, Any],
    side: str,
    policy_effective: dict[str, Any],
    costs: dict[str, Any],
) -> pd.DataFrame:
    req = request.reset_index(drop=True)
    dates = pd.Series(pd.to_datetime(req["decision_dt"], utc=True).dt.as_unit("ns"))
    atr = pd.Series(req["atr"].to_numpy(dtype=float))
    raw = market.labels(dates, side, atr)
    if not isinstance(raw, pd.DataFrame) or len(raw) != len(req):
        raise ValueError("NominalMarket.labels must return one row per requested decision time")
    raw = raw.reset_index(drop=True)
    if "decision_time" in raw.columns:
        got = pd.to_datetime(raw["decision_time"], utc=True).dt.as_unit("ns").reset_index(drop=True)
        if not got.equals(dates):
            if got.is_unique and set(got) == set(dates):
                raw = raw.set_index(got).reindex(dates).reset_index(drop=True)
            else:
                raise ValueError("NominalMarket.labels decision_time order or values differ from request")
    out = _canonicalize_outcomes(raw, req, frame, market_ctx, side, policy_effective, costs)
    for column in (
        "signal_index", "fold", "period", "phase", "age_bucket", "age_hours",
        "leg", "is_rule", "is_validation_candidate",
    ):
        out[column] = req[column].to_numpy()
    return out


def _safe_mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if values.size else None


def _safe_median(values: np.ndarray) -> float | None:
    return float(np.median(values)) if values.size else None


def _interval(values: np.ndarray) -> list[float] | None:
    if values.size == 0:
        return None
    low, high = np.quantile(values, [0.025, 0.975])
    return [float(low), float(high)]


def _value_counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts().sort_index().items()}


def _arm_summary(df: pd.DataFrame, folds: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts = _value_counts(df["status"]) if len(df) else {}
    net_all = df["exit_net_return"].to_numpy(dtype=float) if len(df) else np.empty(0)
    closed_mask = df["status"].eq("closed").to_numpy(dtype=bool) & np.isfinite(net_all) if len(df) else np.empty(0, dtype=bool)
    closed = df.loc[closed_mask]
    net = closed["exit_net_return"].to_numpy(dtype=float)
    gross = closed["gross_return"].to_numpy(dtype=float)
    r_values = closed["r_multiple"].to_numpy(dtype=float)
    holding = closed["holding_hours"].to_numpy(dtype=float)
    observed_holding_all = df["observed_holding_hours"].to_numpy(dtype=float) if "observed_holding_hours" in df.columns else np.empty(0)
    observed_holding_finite = observed_holding_all[np.isfinite(observed_holding_all)]
    mae_return = closed["mae_return"].to_numpy(dtype=float)
    mfe_return = closed["mfe_return"].to_numpy(dtype=float)
    mae_r = closed["mae_r"].to_numpy(dtype=float)
    mfe_r = closed["mfe_r"].to_numpy(dtype=float)
    costs_total = closed["total_cost"].to_numpy(dtype=float) if len(closed) else np.empty(0)
    fee = closed["fee_cost"].to_numpy(dtype=float) if len(closed) else np.empty(0)
    slippage = closed["slippage_cost"].to_numpy(dtype=float) if len(closed) else np.empty(0)
    funding = closed["funding_cost"].to_numpy(dtype=float) if len(closed) else np.empty(0)
    wins = net > 0
    losses = net < 0
    win_sum = float(net[wins].sum())
    loss_sum = float(-net[losses].sum())
    gross_win_sum = float(gross[wins].sum())
    gross_loss_sum = float(-gross[losses].sum())
    sorted_net = np.sort(net)
    descending = sorted_net[::-1]
    mean_net = _safe_mean(net)
    mean_ex_top3 = float(descending[3:].mean()) if net.size > 3 else None
    positive_sum = float(net[wins].sum())
    top3 = descending[:3]
    top3_positive = float(top3[top3 > 0].sum())
    complete = bool(len(df) and status_counts.get("closed", 0) == len(df))
    per_fold = []
    for fold in folds:
        fid = int(fold["fold_index"])
        part = df.loc[df["fold"].eq(fid)]
        part_closed = part.loc[
            part["status"].eq("closed").to_numpy(dtype=bool)
            & np.isfinite(part["exit_net_return"].to_numpy(dtype=float))
        ] if len(part) else part
        part_net = part_closed["exit_net_return"].to_numpy(dtype=float) if len(part_closed) else np.empty(0)
        part_holding = part_closed["holding_hours"].to_numpy(dtype=float) if len(part_closed) else np.empty(0)
        fold_complete = bool(len(part) == 0 or len(part_closed) == len(part))
        per_fold.append(
            {
                "fold": fid,
                "val_start": fold["val_start"],
                "val_end": fold["val_end"],
                "alerts": len(part),
                "closed": len(part_closed),
                "right_censored": int((part["status"] == "right_censored").sum()) if len(part) else 0,
                "complete": fold_complete,
                "zero_alert": bool(len(part) == 0),
                "mean_net_return": _safe_mean(part_net) if fold_complete else None,
                "observed_mean_net_return": _safe_mean(part_net),
                "median_net_return": _safe_median(part_net),
                "mean_gross_return": _safe_mean(part_closed["gross_return"].to_numpy(dtype=float)) if len(part_closed) else None,
                "mean_r_multiple": _safe_mean(part_closed["r_multiple"].to_numpy(dtype=float)) if len(part_closed) else None,
                "median_r_multiple": _safe_median(part_closed["r_multiple"].to_numpy(dtype=float)) if len(part_closed) else None,
                "mean_holding_hours": _safe_mean(part_holding),
                "exit_reason_counts": _value_counts(part_closed["exit_reason"]) if len(part_closed) else {},
            }
        )
    zero_alert_folds = [f["fold"] for f in per_fold if f["alerts"] == 0]
    active_folds = [f["fold"] for f in per_fold if f["alerts"] > 0]
    positive_folds = [f["fold"] for f in per_fold if f["mean_net_return"] is not None and f["mean_net_return"] > 0]
    return {
        "alerts": len(df),
        "closed": len(closed),
        "right_censored": int(status_counts.get("right_censored", 0)),
        "complete": complete,
        "status_counts": status_counts,
        "exit_reason_counts": _value_counts(closed["exit_reason"]) if len(closed) else {},
        "wins": int(wins.sum()),
        "losses": int(losses.sum()),
        "win_rate": float(wins.mean()) if net.size else None,
        "mean_net_return": mean_net if complete else None,
        "mean_net_return_complete_only": mean_net if complete else None,
        "observed_mean_net_return": mean_net,
        "median_net_return": _safe_median(net),
        "mean_gross_return": _safe_mean(gross),
        "median_gross_return": _safe_median(gross),
        "gross_avg_win": _safe_mean(gross[wins]),
        "gross_avg_loss": _safe_mean(gross[losses]),
        "net_avg_win": _safe_mean(net[wins]),
        "net_avg_loss": _safe_mean(net[losses]),
        "profit_factor": float(win_sum / loss_sum) if loss_sum > 0 else None,
        "gross_profit_factor": float(gross_win_sum / gross_loss_sum) if gross_loss_sum > 0 else None,
        "mean_r_multiple": _safe_mean(r_values),
        "median_r_multiple": _safe_median(r_values),
        "std_r_multiple": float(r_values.std(ddof=1)) if r_values.size > 1 else None,
        "mean_mae_return": _safe_mean(mae_return),
        "median_mae_return": _safe_median(mae_return),
        "mean_mae_pct": _safe_mean(mae_return * 100.0),
        "mean_mae_r": _safe_mean(mae_r),
        "median_mae_r": _safe_median(mae_r),
        "mean_mfe_return": _safe_mean(mfe_return),
        "median_mfe_return": _safe_median(mfe_return),
        "mean_mfe_pct": _safe_mean(mfe_return * 100.0),
        "mean_mfe_r": _safe_mean(mfe_r),
        "median_mfe_r": _safe_median(mfe_r),
        "mean_holding_hours": _safe_mean(holding),
        "median_holding_hours": _safe_median(holding),
        "max_holding_hours": float(holding.max()) if holding.size else None,
        "mean_observed_holding_hours": _safe_mean(observed_holding_finite),
        "median_observed_holding_hours": _safe_median(observed_holding_finite),
        "mean_total_cost": _safe_mean(costs_total),
        "mean_fee_cost": _safe_mean(fee),
        "mean_slippage_cost": _safe_mean(slippage),
        "mean_funding_cost": _safe_mean(funding),
        "total_cost_sum": float(costs_total.sum()) if costs_total.size else None,
        "tail_loss": {
            "worst_net_return": float(sorted_net[0]) if net.size else None,
            "p05_net_return": float(np.quantile(net, 0.05)) if net.size else None,
            "cvar_5pct": float(sorted_net[: max(1, math.ceil(net.size * 0.05))].mean()) if net.size else None,
            "mean_worst_3": float(sorted_net[: min(3, net.size)].mean()) if net.size else None,
        },
        "best3_dependency": {
            "mean_excluding_best3": mean_ex_top3,
            "best3_contribution": float(mean_net - mean_ex_top3) if mean_net is not None and mean_ex_top3 is not None else None,
            "top3_share_of_net_profits": float(top3_positive / positive_sum) if positive_sum > 0 else None,
        },
        "folds": per_fold,
        "zero_alert_folds": zero_alert_folds,
        "zero_alert_quarter_count": len(zero_alert_folds),
        "active_folds": active_folds,
        "active_fold_count": len(active_folds),
        "positive_folds": positive_folds,
        "positive_fold_count": len(positive_folds),
        "total_folds": len(folds),
    }


def _matched_random_controls(
    outcomes: pd.DataFrame,
    folds: list[dict[str, Any]],
    policy_name: str,
    side: str,
) -> dict[str, Any]:
    """Preregistered matched random: quarter, phase, age; equal legs then equal times.

    An unresolved eligible time invalidates its leg; an unresolved leg invalidates
    the matching bucket, so no matched set reports only completed outcomes.
    """
    candidate = outcomes.loc[
        outcomes["is_validation_candidate"].to_numpy(dtype=bool)
        & outcomes["fold"].ge(0).to_numpy(dtype=bool)
    ].copy()
    candidate["resolved"] = (
        candidate["status"].eq("closed").to_numpy(dtype=bool)
        & np.isfinite(candidate["exit_net_return"].to_numpy(dtype=float))
    )
    leg_stats = candidate.groupby(["fold", "phase", "age_bucket", "leg"], observed=True)["exit_net_return"].agg(
        ["mean", "count", "size"]
    )
    leg_stats["value"] = leg_stats["mean"].where(leg_stats["count"].eq(leg_stats["size"]))
    bucket_stats = leg_stats.groupby(level=[0, 1, 2], observed=True)["value"].agg(["mean", "count", "size"])
    bucket_stats["value"] = bucket_stats["mean"].where(bucket_stats["count"].eq(bucket_stats["size"]))
    counts = leg_stats.groupby(level=[0, 1, 2], observed=True).agg(
        eligible_legs=("size", "size"),
        resolved_legs=("value", lambda s: int(np.isfinite(s.to_numpy(dtype=float)).sum())),
        eligible_times=("size", "sum"),
        resolved_times=("count", "sum"),
    )
    bucket_table = bucket_stats.join(counts).reset_index()
    bucket_table = bucket_table.rename(columns={"value": "matched_random_mean", "mean": "leg_mean", "count": "resolved_leg_count", "size": "leg_count"})
    bucket_table["policy"] = policy_name
    bucket_table["side"] = side
    folded = bucket_table.drop(columns=["leg_mean", "resolved_leg_count", "leg_count", "policy", "side"])
    bucket_map: dict[tuple[int, str, str], float] = {}
    for row in folded.itertuples(index=False):
        bucket_map[(int(row.fold), str(row.phase), str(row.age_bucket))] = float(row.matched_random_mean) if pd.notna(row.matched_random_mean) else float("nan")

    rule_val = outcomes.loc[
        outcomes["is_rule"].to_numpy(dtype=bool) & outcomes["fold"].ge(0).to_numpy(dtype=bool)
    ].copy()
    keys = list(zip(rule_val["fold"].astype(int), rule_val["phase"].astype(str), rule_val["age_bucket"].astype(str)))
    matched_values = np.array([bucket_map.get(key, np.nan) for key in keys], dtype=float)
    rule_val["matched_random_mean"] = matched_values
    fold_ids = [int(f["fold_index"]) for f in folds]
    fold_records = []
    fold_random_means: list[float | None] = []
    total_unresolved = 0
    for fid in fold_ids:
        part = rule_val.loc[rule_val["fold"].eq(fid)]
        alerts = len(part)
        complete = bool(alerts and part["status"].eq("closed").all())
        matched_complete = bool(alerts and complete and np.isfinite(part["matched_random_mean"].to_numpy(dtype=float)).all())
        unresolved = int(alerts - int(np.isfinite(part["matched_random_mean"].to_numpy(dtype=float)).sum())) if alerts else 0
        total_unresolved += unresolved
        rule_mean = float(part["exit_net_return"].mean()) if complete else None
        random_mean = float(part["matched_random_mean"].mean()) if matched_complete else None
        excess = float(rule_mean - random_mean) if rule_mean is not None and random_mean is not None else None
        fold_random_means.append(random_mean)
        fold_records.append(
            {
                "fold": fid,
                "alerts": alerts,
                "matched_complete": matched_complete,
                "random_mean": random_mean,
                "random_excess": excess,
                "unresolved_random_alerts": unresolved,
            }
        )
    matched_complete_all = bool(
        len(rule_val) > 0
        and rule_val["status"].eq("closed").all()
        and np.isfinite(matched_values).all()
    )
    matched_mean = float(np.mean(matched_values)) if matched_complete_all else None
    summary = {
        "method": (
            "same quarter/direction/phase/trend-age bucket; equal weight per trend leg, "
            "then equal weight per eligible time within leg; unresolved set invalidates bucket"
        ),
        "weighting": "equal weight per trend leg, then equal weight per eligible time within leg; unresolved set invalidates bucket",
        "matched_complete": matched_complete_all,
        "unresolved_random_alerts": int(total_unresolved),
        "matched_mean": matched_mean,
        "rule_alert_count": len(rule_val),
        "buckets": len(bucket_table),
        "folds": fold_records,
    }
    return {
        "summary": summary,
        "bucket_table": bucket_table,
        "bucket_map": bucket_map,
        "fold_random_means": fold_random_means,
    }


def _block_bootstrap(
    arm_df: pd.DataFrame,
    folds: list[dict[str, Any]],
    random_fold_means: list[float | None],
    draws: int,
    seed: int,
) -> dict[str, Any]:
    """Quarter block bootstrap with replacement over all folds; zero-alert folds stay as blocks.

    If any selected entry is unclosed or lacks an observed return, intervals are
    reported as unavailable instead of filtering to completed entries.
    """
    fold_ids = [int(f["fold_index"]) for f in folds]
    nf = len(fold_ids)
    result: dict[str, Any] = {
        "method": "quarter block bootstrap with replacement over all validation quarters; zero-alert quarters retained",
        "draws": int(draws),
        "fold_count": nf,
        "zero_alert_folds": [
            fid for fid in fold_ids if not bool(arm_df["fold"].eq(fid).any())
        ] if len(arm_df) else list(fold_ids),
    }
    if len(arm_df):
        status_values = arm_df["status"].astype(str)
        unclosed = int((~status_values.eq("closed")).sum())
        returns = arm_df["exit_net_return"].to_numpy(dtype=float)
        incomplete_closed = int((status_values.eq("closed") & ~np.isfinite(returns)).sum())
    else:
        unclosed = 0
        incomplete_closed = 0
    if unclosed or incomplete_closed:
        result.update(
            intervals_available=False,
            valid_draws=0,
            unclosed_entries=unclosed,
            incomplete_closed_returns=incomplete_closed,
            net_return_interval_95=None,
            random_mean_interval_95=None,
            random_excess_interval_95=None,
            note="Selected arm has unclosed or incomplete entries; bootstrap intervals unavailable rather than completed-only filtering.",
        )
        return result
    counts = np.zeros(nf, dtype=float)
    totals = np.zeros(nf, dtype=float)
    random_totals = np.zeros(nf, dtype=float)
    random_available = True
    for i, fid in enumerate(fold_ids):
        part = arm_df.loc[arm_df["fold"].eq(fid)]
        closed_mask = part["status"].eq("closed").to_numpy(dtype=bool) & np.isfinite(part["exit_net_return"].to_numpy(dtype=float))
        net = part.loc[closed_mask, "exit_net_return"].to_numpy(dtype=float) if len(part) else np.empty(0)
        counts[i] = float(len(net))
        totals[i] = float(net.sum()) if len(net) else 0.0
        if len(net):
            random_mean = random_fold_means[i] if i < len(random_fold_means) else None
            if random_mean is None:
                random_available = False
            else:
                random_totals[i] = float(random_mean) * float(len(net))
    if counts.sum() == 0:
        result.update(
            intervals_available=False,
            valid_draws=0,
            unclosed_entries=0,
            incomplete_closed_returns=0,
            net_return_interval_95=None,
            random_mean_interval_95=None,
            random_excess_interval_95=None,
        )
        return result
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, nf, size=(draws, nf))
    denominators = counts[indices].sum(axis=1)
    valid = denominators > 0
    means = totals[indices].sum(axis=1)[valid] / denominators[valid]
    result["intervals_available"] = True
    result["valid_draws"] = int(valid.sum())
    result["unclosed_entries"] = 0
    result["incomplete_closed_returns"] = 0
    result["net_return_interval_95"] = _interval(means)
    if random_available:
        rng_means = random_totals[indices].sum(axis=1)[valid] / denominators[valid]
        result["random_mean_interval_95"] = _interval(rng_means)
        excess_totals = totals - random_totals
        excess_means = excess_totals[indices].sum(axis=1)[valid] / denominators[valid]
        result["random_excess_interval_95"] = _interval(excess_means)
    else:
        result["random_mean_interval_95"] = None
        result["random_excess_interval_95"] = None
    return result


def _stage2_predictions(
    rule_df: pd.DataFrame,
    feature_matrix: np.ndarray,
    folds: list[dict[str, Any]],
    cfg: dict[str, Any],
    check_budget,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]], str]:
    """Walk-forward XGBRegressor strictly purged by label_available_time < fold origin."""
    model_cfg = cfg["model"]
    predictions = np.full(len(rule_df), np.nan, dtype=float)
    records: list[dict[str, Any]] = []
    if len(rule_df) == 0:
        return predictions, records, "no_rule_entries"
    if cfg["policies"] and model_cfg["policy"] != "hard_stop_ma48":
        return predictions, records, "not_preregistered"
    decision_time = pd.to_datetime(rule_df["decision_time"], utc=True)
    decision_ns = pd.DatetimeIndex(decision_time).asi8.astype(np.int64)
    label_time = pd.to_datetime(rule_df["label_available_time"], utc=True)
    has_label = label_time.notna().to_numpy()
    label_ns = np.where(
        has_label,
        pd.DatetimeIndex(label_time).asi8.astype(np.int64),
        np.iinfo(np.int64).min,
    )
    net = rule_df["exit_net_return"].to_numpy(dtype=float)
    status = rule_df["status"].astype(str).to_numpy()
    closed = (status == "closed") & has_label & np.isfinite(net)
    signal_indices = rule_df["signal_index"].to_numpy(dtype=np.int64)
    features = feature_matrix[signal_indices]
    finite_features = np.isfinite(features).all(axis=1)
    if not model_cfg["enabled"]:
        return predictions, records, "disabled"
    from xgboost import XGBRegressor

    params = _build_xgb_training_params(cfg["resources"]["threads"], model_cfg["xgb"], seed)
    params.update(objective="reg:squarederror", eval_metric="rmse")
    min_samples = int(model_cfg["min_fit_samples"])
    for fold in folds:
        check_budget()
        origin_ns = int(fold["val_start"].as_unit("ns").value)
        end_ns = int(fold["val_end"].as_unit("ns").value)
        prior = decision_ns < origin_ns
        label_ok = closed & (label_ns < origin_ns)
        train = prior & label_ok & finite_features & np.isfinite(net)
        test = (decision_ns >= origin_ns) & (decision_ns < end_ns) & finite_features
        purged_closed = prior & closed & ~(label_ns < origin_ns)
        boundary = prior & closed & (label_ns == origin_ns)
        info: dict[str, Any] = {
            "fold": int(fold["fold_index"]),
            "origin": fold["val_start"],
            "val_end": fold["val_end"],
            "fit_rows": int(train.sum()),
            "fit_entries": int(np.unique(decision_ns[train]).size),
            "fit_days": int(np.unique(decision_ns[train] // 86_400_000_000_000).size),
            "train_start": (
                pd.Timestamp(int(decision_ns[train].min()), unit="ns", tz="UTC") if train.any() else None
            ),
            "latest_label_available_time": (
                pd.Timestamp(int(label_ns[train].max()), unit="ns", tz="UTC") if train.any() else None
            ),
            "purged_unclosed": int((prior & ~closed).sum()),
            "purged_closed_not_yet_available": int(purged_closed.sum()),
            "purged_at_exact_origin_label_time": int(boundary.sum()),
            "candidates": int(test.sum()),
            "scorable_candidates": 0,
            "scored": 0,
            "min_fit_samples": min_samples,
            "status": "unfitted",
        }
        records.append(info)
        if info["fit_rows"] < min_samples:
            info["status"] = "insufficient_fit_rows"
            continue
        if info["candidates"] == 0:
            info["status"] = "no_test_rows"
            continue
        _, inverse, counts = np.unique(decision_ns[train], return_inverse=True, return_counts=True)
        weights = 1.0 / counts[inverse].astype(float)
        estimator = XGBRegressor(**params)
        estimator.fit(features[train], net[train] * 100.0, sample_weight=weights)
        test_positions = np.flatnonzero(test)
        values = estimator.predict(features[test_positions]) / 100.0
        predictions[test_positions] = values
        info["scorable_candidates"] = int(np.isfinite(values).sum())
        info["scored"] = len(test_positions)
        info["status"] = "fitted"
    return predictions, records, "enabled"


def _load_nominal_classes():
    from btc_select.nominal_exit import NominalCosts, NominalExitPolicy, NominalMarket

    return NominalCosts, NominalExitPolicy, NominalMarket


def _effective_policy(policy_object: Any, raw: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import asdict, is_dataclass

    effective = asdict(policy_object) if is_dataclass(policy_object) else dict(getattr(policy_object, "__dict__", {}))
    if not effective:
        effective = dict(raw)
    effective.setdefault("atr_multiple", DEFAULT_ATR_MULTIPLE)
    effective.setdefault("stop_cap", DEFAULT_STOP_CAP)
    for key, value in raw.items():
        effective.setdefault(key, value)
    return effective


def _trades_for_output(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "exit_reasons" in out.columns:
        out["exit_reasons"] = out["exit_reasons"].map(
            lambda value: "|".join(str(x) for x in value) if isinstance(value, (list, tuple)) else ("" if value is None else str(value))
        )
    return out


def _features_for_output(features: pd.DataFrame) -> pd.DataFrame:
    out = features.copy()
    if "decision_ns" in out.columns:
        out = out.drop(columns=["decision_ns"])
    for column in ("decision_time", "entry_time"):
        if column in out.columns:
            out[column] = pd.to_datetime(out[column], utc=True).dt.as_unit("ns")
    return out.sort_values(["decision_time", "side"]).reset_index(drop=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    output = args.output
    if output.exists():
        raise FileExistsError(f"Output directory already exists and is refused: {output}")
    cfg = _load_config(args.config)
    if not args.data.is_file():
        raise FileNotFoundError(f"Data file does not exist: {args.data}")
    resources = cfg["resources"]
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(resources["threads"])
    frame = _load_frame(args.data, cfg)
    prep = _prepare(frame, cfg)
    NominalCosts, NominalExitPolicy, NominalMarket = _load_nominal_classes()
    costs_object = NominalCosts(**cfg["costs"])
    policy_objects: dict[str, Any] = {}
    policy_effective: dict[str, dict[str, Any]] = {}
    for policy_name in POLICY_NAMES:
        raw_policy = cfg["policies"][policy_name]
        policy_object = NominalExitPolicy(**raw_policy)
        policy_objects[policy_name] = policy_object
        policy_effective[policy_name] = _effective_policy(policy_object, raw_policy)
    markets = {
        name: NominalMarket(frame, policy=policy_objects[name], costs=costs_object)
        for name in POLICY_NAMES
    }
    market_ctx = {
        "dates_ns": pd.DatetimeIndex(frame["date"]).as_unit("ns").asi8.astype(np.int64),
        "highs": frame["high"].to_numpy(dtype=float),
        "lows": frame["low"].to_numpy(dtype=float),
        "closes": frame["close"].to_numpy(dtype=float),
    }
    side_views = {side: _side_view(prep, side) for side in SIDES}

    def check_budget() -> None:
        if time.monotonic() - started > resources["max_runtime_seconds"]:
            raise TimeoutError("Research runtime budget exhausted")
        if output.is_dir():
            used = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
            if used > resources["max_disk_bytes"]:
                raise ValueError("Research disk budget exceeded")

    if output.exists():
        raise FileExistsError(f"Output directory already exists and is refused: {output}")
    output.mkdir(parents=True, exist_ok=False)
    check_budget()
    folds_out = [
        {"fold_index": int(f["fold_index"]), "val_start": f["val_start"], "val_end": f["val_end"]}
        for f in prep["folds"]
    ]
    results: dict[str, Any] = {
        "status": "running",
        "study": cfg["study"],
        "config": cfg,
        "data": {
            "path": str(args.data.resolve()),
            "sha256": _checksum(args.data),
            "rows": len(frame),
            "timeframe": "15m",
            "continuous": True,
            "start_inclusive": cfg["start_inclusive"],
            "end_exclusive": cfg["end_exclusive"],
            "source": "cropped continuous 15m UTC OHLCV; features computed after physical crop",
        },
        "validation_end": prep["validation_end"],
        "followup_days": cfg["followup_days"],
        "folds": folds_out,
        "crossing": {
            "name": "price_ma144",
            "definition": "strict 4h close/MA144 crossing, B=up and S=down; confirmed at 4h close and entered at next 15m open",
        },
        "features": prep["feature_cols"],
        "feature_count": len(prep["feature_cols"]),
        "effective_policies": policy_effective,
        "model": {
            **cfg["model"],
            "threshold_comparison": "strict >",
            "purge": "label_available_time < fold origin (strict)",
            "feature_source": "25 ma_context 4h features known at the decision close; common finite mask",
            "note": "Only hard_stop_ma48 is fitted. Other rule policies have no model fits.",
        },
        "policies": {},
        "followup": {},
        "cutoff_signals": {},
        "open_positions": [],
        "cutoff_inventory": [],
        "files": {},
        "limitations": [
            "Exploratory rolling research on previously inspected history; no model activation, desktop connection or web calls.",
            "Single-alert nominal returns of one unit of entry notional; overlapping positions are not compounded into a portfolio.",
            "Costs include 5bp taker fee and 2bp adverse slippage per side; funding is excluded in stages 1 and 2 and belongs to the separate stress stage.",
            "Entries and normal exits fill at the next 15m open; hard stops fill at the stop or gap open with adverse slippage; intrabar label availability is conservative at interval end.",
            "Initial risk D = min(1.5 * 4h ATR(14) at decision, 2.5% * actual entry price); R uses D / actual entry price and includes fees/slippage in net return.",
            "Matched random controls preserve quarter, direction, observable MA200 phase and trend-age bucket, weight trend legs equally then times within leg; unresolved sets invalidate the bucket mean.",
            "Right-censored trades remain in counts and statuses and are not silently treated as completed returns; their raw excursions and observed holding hours are preserved. Follow-up signals, cutoff-unfilled signals and open positions are listed separately.",
            "Block bootstrap resamples validation quarters with replacement and keeps zero-alert quarters in the fold set; intervals are not multiple-comparison adjusted.",
            "Stage 2 model fits are frozen only for hard_stop_ma48; strict purge requires label_available_time < fold origin and at least 30 prior closed rule outcomes.",
        ],
    }
    trades_frames: list[pd.DataFrame] = []
    random_frames: list[pd.DataFrame] = []
    opportunities_frames: list[pd.DataFrame] = []
    open_positions: list[dict[str, Any]] = []
    cutoff_inventory: list[dict[str, Any]] = []

    for policy_index, policy_name in enumerate(POLICY_NAMES):
        policy_result: dict[str, Any] = {
            "definition": cfg["policies"][policy_name],
            "effective_policy": policy_effective[policy_name],
            "sides": {},
        }
        for side_index, side in enumerate(SIDES):
            check_budget()
            print(f"simulating {policy_name} {side}", flush=True)
            request = side_views[side]["request_df"]
            outcomes = _simulate_request(
                markets[policy_name],
                request,
                frame,
                market_ctx,
                side,
                policy_effective[policy_name],
                cfg["costs"],
            )
            matched = _matched_random_controls(outcomes, prep["folds"], policy_name, side)
            fold_values = outcomes["fold"].to_numpy(dtype=np.int64)
            matched_col = np.full(len(outcomes), np.nan, dtype=float)
            for i in np.flatnonzero(fold_values >= 0):
                key = (int(outcomes["fold"].iat[i]), str(outcomes["phase"].iat[i]), str(outcomes["age_bucket"].iat[i]))
                matched_col[i] = matched["bucket_map"].get(key, np.nan)
            outcomes = outcomes.assign(matched_random_mean=matched_col)
            rule_all = outcomes.loc[outcomes["is_rule"].to_numpy(dtype=bool)].copy().reset_index(drop=True)
            rule_val = rule_all.loc[rule_all["fold"].ge(0)].copy().reset_index(drop=True)
            rule_summary = _arm_summary(rule_val, prep["folds"])
            random_summary = dict(matched["summary"])
            rule_mean = rule_summary["mean_net_return"]
            if random_summary["matched_complete"] and rule_mean is not None and random_summary["matched_mean"] is not None:
                random_summary["rule_mean"] = rule_mean
                random_summary["random_excess"] = float(rule_mean - random_summary["matched_mean"])
            else:
                random_summary["rule_mean"] = rule_mean
                random_summary["random_excess"] = None
            random_summary["random_mean"] = random_summary.get("matched_mean")
            random_summary["matched_mean"] = random_summary.get("matched_mean")
            random_summary["bootstrap_resamples_with_replacement"] = cfg["random_draws"]
            rule_summary["random_mean"] = random_summary.get("matched_mean")
            rule_summary["random_excess"] = random_summary.get("random_excess")
            fold_random = {int(f["fold"]): f for f in random_summary["folds"]}
            for fold_rec in rule_summary["folds"]:
                rf = fold_random.get(int(fold_rec["fold"]), {})
                fold_rec["random_mean"] = rf.get("random_mean")
                fold_rec["random_excess"] = rf.get("random_excess")
                fold_rec["random_matched_complete"] = rf.get("matched_complete", False)
            rule_summary["random_controls"] = random_summary
            rule_summary["bootstrap"] = _block_bootstrap(
                rule_val,
                prep["folds"],
                matched["fold_random_means"],
                cfg["random_draws"],
                cfg["seed"] + policy_index * 100 + side_index * 10,
            )

            if policy_name == cfg["model"]["policy"] and cfg["model"]["enabled"]:
                predictions, fits, model_status = _stage2_predictions(
                    rule_all,
                    prep["feature_matrix"],
                    prep["folds"],
                    cfg,
                    check_budget,
                    cfg["seed"],
                )
                scorable = np.isfinite(predictions)
                selected = scorable & (predictions > float(cfg["model"]["prediction_threshold"]))
                rule_all = rule_all.assign(
                    predicted_net_return=predictions,
                    model_scorable=scorable,
                    model_selected=selected,
                )
                model_val = rule_all.loc[rule_all["model_selected"].to_numpy(dtype=bool) & rule_all["fold"].ge(0)].copy().reset_index(drop=True)
                model_summary = _arm_summary(model_val, prep["folds"])
                # Recompute the matched random benchmark from the selected model
                # alerts themselves, not from all rule alerts.
                model_fold_random_means: list[float | None] = []
                for fold in prep["folds"]:
                    fid = int(fold["fold_index"])
                    part = model_val.loc[model_val["fold"].eq(fid)]
                    if (
                        len(part)
                        and part["status"].eq("closed").all()
                        and np.isfinite(part["matched_random_mean"].to_numpy(dtype=float)).all()
                    ):
                        model_fold_random_means.append(float(part["matched_random_mean"].mean()))
                    else:
                        model_fold_random_means.append(None)
                model_matched_complete = bool(
                    len(model_val)
                    and model_val["status"].eq("closed").all()
                    and np.isfinite(model_val["matched_random_mean"].to_numpy(dtype=float)).all()
                )
                model_random_mean = (
                    float(model_val["matched_random_mean"].mean()) if model_matched_complete else None
                )
                model_mean = model_summary["mean_net_return"]
                model_excess = (
                    float(model_mean - model_random_mean)
                    if model_mean is not None and model_random_mean is not None
                    else None
                )
                model_summary["random_benchmark"] = {
                    "source": "matched random controls recomputed from selected model alerts only (same quarter/phase/age buckets, equal legs then times)",
                    "random_mean": model_random_mean,
                    "matched_mean": model_random_mean,
                    "random_excess": model_excess,
                    "matched_complete": model_matched_complete,
                    "note": "Model arm is a subset of rule entries and inherits the same exit policy, costs and initial risk.",
                }
                model_summary["random_mean"] = model_random_mean
                model_summary["random_excess"] = model_excess
                for idx, fold_rec in enumerate(model_summary["folds"]):
                    rm = model_fold_random_means[idx]
                    fold_rec["random_mean"] = rm
                    fold_rec["random_excess"] = (
                        float(fold_rec["mean_net_return"] - rm)
                        if fold_rec["mean_net_return"] is not None and rm is not None
                        else None
                    )
                model_summary["bootstrap"] = _block_bootstrap(
                    model_val,
                    prep["folds"],
                    model_fold_random_means,
                    cfg["random_draws"],
                    cfg["seed"] + 500_000 + policy_index * 100 + side_index * 10,
                )
                stage2_out: dict[str, Any] = {
                    "status": model_status,
                    "policy": policy_name,
                    "model_enabled": bool(cfg["model"]["enabled"]),
                    "prediction_threshold": 0.0,
                    "threshold_comparison": "strict >",
                    "purge": "label_available_time < fold origin (strict)",
                    "min_fit_samples": cfg["model"]["min_fit_samples"],
                    "fits": fits,
                    "model": model_summary,
                    "model_entries": int(model_val.shape[0]),
                    "scorable_candidates": int((rule_all["model_scorable"].to_numpy(dtype=bool) & rule_all["fold"].ge(0).to_numpy(dtype=bool)).sum()),
                    "scored_candidates_in_folds": int(sum(int(f.get("scored", 0)) for f in fits)),
                    "note": "Predictions are generated only from prior closed rule outcomes with label_available_time strictly before the fold origin; model arm uses identical rule trades/outcomes.",
                }
            else:
                rule_all = rule_all.assign(
                    predicted_net_return=np.nan,
                    model_scorable=False,
                    model_selected=False,
                )
                if policy_name == cfg["model"]["policy"]:
                    stage2_out = {
                        "status": "disabled",
                        "policy": policy_name,
                        "model_enabled": False,
                        "model": None,
                        "fits": [],
                        "model_entries": 0,
                        "note": "Model fitting is disabled in the frozen config; rule-only stage 1 outputs are produced.",
                    }
                else:
                    stage2_out = {
                        "status": "not_preregistered",
                        "policy": policy_name,
                        "model_enabled": False,
                        "model": None,
                        "fits": [],
                        "model_entries": 0,
                        "note": "Model fitting is frozen only for hard_stop_ma48; no model arm is fitted for other policies.",
                    }

            policy_result["sides"][side] = {
                "stage1": {"rule": rule_summary, "random_controls": random_summary},
                "stage2": stage2_out,
            }
            rule_all = rule_all.assign(
                policy=policy_name,
                side=side,
                rule=True,
                in_validation=rule_all["fold"].ge(0).to_numpy(dtype=bool),
            )
            trades_frames.append(rule_all)
            opportunity = outcomes.copy()
            opportunity["policy"] = policy_name
            opportunity["side"] = side
            opportunity["rule"] = opportunity["is_rule"].astype(bool)
            opportunity["predicted_net_return"] = np.nan
            opportunity["model_selected"] = False
            rule_mask_opp = opportunity["is_rule"].to_numpy(dtype=bool)
            if rule_mask_opp.any():
                rule_index = pd.Series(
                    rule_all["predicted_net_return"].to_numpy(dtype=float),
                    index=rule_all["signal_index"].to_numpy(dtype=np.int64),
                )
                selected_index = pd.Series(
                    rule_all["model_selected"].to_numpy(dtype=bool),
                    index=rule_all["signal_index"].to_numpy(dtype=np.int64),
                )
                sig_opp = opportunity.loc[rule_mask_opp, "signal_index"].to_numpy(dtype=np.int64)
                opportunity.loc[rule_mask_opp, "predicted_net_return"] = rule_index.reindex(sig_opp).to_numpy(dtype=float)
                opportunity.loc[rule_mask_opp, "model_selected"] = selected_index.reindex(sig_opp).to_numpy(dtype=bool)
            opportunity["model_scorable"] = np.isfinite(opportunity["predicted_net_return"].to_numpy(dtype=float))
            opportunities_frames.append(opportunity)
            bucket_table = matched["bucket_table"].copy()
            rule_counts = rule_val.groupby(["fold", "phase", "age_bucket"]).size().to_dict()
            bucket_table["rule_entries"] = [
                int(rule_counts.get((int(row.fold), str(row.phase), str(row.age_bucket)), 0))
                for row in bucket_table.itertuples(index=False)
            ]
            bucket_table["zero_alert_bucket"] = bucket_table["rule_entries"].eq(0)
            random_frames.append(bucket_table)
            followup = rule_all.loc[rule_all["period"].eq("followup")]
            results["followup"][f"{policy_name}:{side}"] = {
                "entries": len(followup),
                "closed": int(followup["status"].eq("closed").sum()),
                "right_censored": int(followup["status"].eq("right_censored").sum()),
                "signals": [
                    {
                        "decision_time": row.decision_time,
                        "entry_time": row.entry_time,
                        "status": row.status,
                        "exit_time": row.exit_time,
                        "exit_reason": row.exit_reason,
                        "exit_net_return": row.exit_net_return,
                    }
                    for row in followup.itertuples(index=False)
                ],
            }
            open_rows = rule_all.loc[rule_all["status"].eq("right_censored")]
            for row in open_rows.itertuples(index=False):
                open_positions.append(
                    {
                        "policy": policy_name,
                        "side": side,
                        "period": row.period,
                        "decision_time": row.decision_time,
                        "entry_time": row.entry_time,
                        "entry_price": row.entry_price,
                        "status": row.status,
                        "mark_price": getattr(row, "mark_price", None),
                        "mae_return": getattr(row, "mae_return", None),
                        "mfe_return": getattr(row, "mfe_return", None),
                        "observed_holding_hours": getattr(row, "observed_holding_hours", None),
                    }
                )
            cutoff_rows = rule_all.loc[rule_all["period"].eq("cutoff")]
            results["cutoff_signals"][f"{policy_name}:{side}"] = {
                "entries": len(cutoff_rows),
                "unfilled": int(cutoff_rows["status"].eq("unfilled").sum()),
                "signals": [
                    {
                        "decision_time": row.decision_time,
                        "status": row.status,
                        "exit_reason": row.exit_reason,
                        "entry_price": row.entry_price,
                    }
                    for row in cutoff_rows.itertuples(index=False)
                ],
            }
            for row in cutoff_rows.itertuples(index=False):
                cutoff_inventory.append(
                    {
                        "policy": policy_name,
                        "side": side,
                        "period": row.period,
                        "decision_time": row.decision_time,
                        "status": row.status,
                        "reason": "market cutoff; next 15m open unavailable",
                    }
                )
            check_budget()
        results["policies"][policy_name] = policy_result

    results["open_positions"] = to_json_safe(open_positions)
    results["cutoff_inventory"] = to_json_safe(cutoff_inventory)
    if trades_frames:
        trades = pd.concat(trades_frames, ignore_index=True)
    else:
        trades = pd.DataFrame()
    preferred_trade_columns = [
        "policy", "side", "rule", "in_validation", "period", "fold", "phase", "age_bucket",
        "age_hours", "leg", "signal_index", "decision_time", "entry_time", "exit_time",
        "label_available_time", "status", "exit_reason", "exit_reasons", "gap_stop",
        "entry_price", "entry_raw_price", "initial_risk_price", "initial_risk_return",
        "exit_price", "exit_raw_price", "exit_net_return", "net_return", "gross_return",
        "fee_cost", "slippage_cost", "funding_cost", "total_cost", "holding_hours",
        "observed_holding_hours", "holding_bars", "r_multiple", "mae_return", "mfe_return", "mae_pct", "mfe_pct",
        "mae_r", "mfe_r", "matched_random_mean", "predicted_net_return", "model_scorable",
        "model_selected", "mark_price", "mark_time",
    ]
    trade_columns = [c for c in preferred_trade_columns if c in trades.columns]
    extra_trade_columns = [c for c in trades.columns if c not in trade_columns]
    if extra_trade_columns:
        trade_columns.extend(extra_trade_columns)
    trades = _trades_for_output(trades[trade_columns]) if trade_columns else trades
    trades.to_csv(output / "trades.csv", index=False, float_format="%.10g")
    check_budget()

    features_df = _features_table(prep, side_views)
    features_out = _features_for_output(features_df)
    features_out.to_csv(output / "features.csv", index=False, float_format="%.10g")
    check_budget()

    if random_frames:
        random_out = pd.concat(random_frames, ignore_index=True)
    else:
        random_out = pd.DataFrame()
    random_columns = [
        "policy", "side", "fold", "phase", "age_bucket", "eligible_legs", "resolved_legs",
        "eligible_times", "resolved_times", "matched_random_mean", "rule_entries",
        "zero_alert_bucket",
    ]
    random_columns = [c for c in random_columns if c in random_out.columns]
    if random_columns:
        random_out = random_out[random_columns].sort_values(["policy", "side", "fold", "phase", "age_bucket"]).reset_index(drop=True)
    random_out.to_csv(output / "random_controls.csv", index=False, float_format="%.10g")
    check_budget()

    if opportunities_frames:
        opportunities = pd.concat(opportunities_frames, ignore_index=True)
    else:
        opportunities = pd.DataFrame()
    opportunity_columns = [
        "policy", "side", "rule", "is_rule", "is_validation_candidate", "period", "fold",
        "phase", "age_bucket", "age_hours", "leg", "signal_index", "decision_time",
        "entry_time", "exit_time", "label_available_time", "status", "exit_reason",
        "exit_reasons", "gap_stop", "trigger_time", "entry_price", "entry_raw_price",
        "initial_risk_price", "initial_risk_return", "initial_stop_price",
        "initial_risk_reference_only", "exit_price", "exit_raw_price", "exit_net_return",
        "net_return", "raw_return", "gross_return", "fee_cost", "slippage_cost",
        "funding_cost", "total_cost", "holding_hours", "observed_holding_hours",
        "holding_bars", "r_multiple", "mae_return", "mfe_return", "mae_pct", "mfe_pct",
        "mae_r", "mfe_r", "ambiguous_bars", "breakeven_armed", "breakeven_time",
        "matched_random_mean", "predicted_net_return", "model_scorable",
        "model_selected", "mark_price", "mark_time", "unrealized_return",
    ]
    opportunity_columns = [c for c in opportunity_columns if c in opportunities.columns]
    extra_opportunity = [c for c in opportunities.columns if c not in opportunity_columns]
    opportunity_columns.extend(extra_opportunity)
    opportunities = _trades_for_output(opportunities[opportunity_columns]) if opportunity_columns else opportunities
    opportunities.to_csv(output / "opportunities.csv", index=False, float_format="%.10g")
    check_budget()

    results["files"] = {
        "results": "results.json",
        "trades": "trades.csv",
        "random_controls": "random_controls.csv",
        "features": "features.csv",
        "opportunities": "opportunities.csv",
        "chart": "chart.html",
    }
    results["trade_rows"] = len(trades)
    results["feature_rows"] = len(features_out)
    results["random_control_rows"] = len(random_out)
    results["opportunity_rows"] = len(opportunities)
    results["runtime_seconds"] = float(time.monotonic() - started)
    results["status"] = "completed"
    chart = _render_chart(results, cfg)
    (output / "chart.html").write_text(chart, encoding="utf-8")
    _write_json(output / "results.json", results)
    check_budget()
    print(
        f"completed {len(trades)} rule trade rows across {len(POLICY_NAMES)} policies; "
        f"elapsed {time.monotonic() - started:.1f}s -> {output}",
        flush=True,
    )
    return results


def _fmt_pct(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value) * 100:+.{digits}f}%"


def _fmt_pp(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value) * 100:+.{digits}f}pp"


def _fmt_num(value: float | None, digits: int = 2) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def _fmt_range(interval: list[float] | None) -> str:
    if not interval or len(interval) != 2:
        return "—"
    return f"[{interval[0] * 100:+.3f}%, {interval[1] * 100:+.3f}%]"


def _chart_arms(results: dict[str, Any], policy: str, side: str) -> list[tuple[str, dict[str, Any]]]:
    entry = results["policies"][policy]["sides"][side]
    arms = [("rule", entry["stage1"]["rule"])]
    stage2 = entry["stage2"]
    if stage2.get("status") != "not_preregistered" and stage2.get("model") is not None and stage2.get("model_enabled", True):
        arms.append(("model", stage2["model"]))
    return arms


def _bar_svg(results: dict[str, Any], side: str) -> str:
    rows = []
    for policy in POLICY_NAMES:
        entry = results["policies"][policy]["sides"][side]
        random_mean = entry["stage1"]["random_controls"].get("matched_mean")
        for arm_key, summary in _chart_arms(results, policy, side):
            ci = (summary.get("bootstrap") or {}).get("net_return_interval_95")
            rows.append(
                {
                    "label": f"{policy} · {arm_key}",
                    "mean": summary.get("mean_net_return"),
                    "ci": ci,
                    "random": random_mean if arm_key == "rule" else None,
                }
            )
    width, left, right = 960, 186, 90
    plot_w = width - left - right
    values = []
    for row in rows:
        for value in (row["mean"], row["random"]):
            if value is not None and math.isfinite(float(value)):
                values.append(float(value))
        if row["ci"]:
            values.extend(float(x) for x in row["ci"] if math.isfinite(float(x)))
    if not values:
        return f'<p class="empty">No {html.escape(side)} validation outcomes to plot.</p>'
    vmin, vmax = min(min(values), 0.0), max(max(values), 0.0)
    if math.isclose(vmin, vmax):
        vmin, vmax = -0.01, 0.01
    pad = (vmax - vmin) * 0.08
    vmin, vmax = vmin - pad, vmax + pad
    top, row_h = 30, 27
    height = top + len(rows) * row_h + 26

    def xmap(value: float) -> float:
        return left + (value - vmin) / (vmax - vmin) * plot_w

    zero_x = xmap(0.0)
    parts = [
        f'<svg class="bars" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(side)} mean net return by policy and arm">',
        '<rect x="0" y="0" width="100%" height="100%" class="plotbg"/>',
    ]
    for tick in np.linspace(0.0, 1.0, 6):
        value = vmin + tick * (vmax - vmin)
        x = xmap(value)
        parts.append(f'<line x1="{x:.2f}" y1="{top - 8}" x2="{x:.2f}" y2="{height - 22}" class="grid"/>')
        parts.append(f'<text x="{x:.2f}" y="{height - 7}" text-anchor="middle" class="axis">{value * 100:+.1f}%</text>')
    parts.append(f'<line x1="{zero_x:.2f}" y1="{top - 8}" x2="{zero_x:.2f}" y2="{height - 22}" class="zero"/>')
    for i, row in enumerate(rows):
        y = top + i * row_h
        mid = y + 13
        label = html.escape(row["label"])
        mean = row["mean"]
        parts.append(f'<text x="{left - 10}" y="{mid + 4}" text-anchor="end" class="rowlabel">{label}</text>')
        tooltip = f"{row['label']}: mean {_fmt_pct(mean)}, 95% block CI {_fmt_range(row['ci'])}"
        if row["random"] is not None:
            tooltip += f", matched random {_fmt_pct(row['random'])}"
        parts.append(f"<g><title>{html.escape(tooltip)}</title>")
        if mean is not None and math.isfinite(float(mean)):
            x_val = xmap(float(mean))
            x_start, x_end = sorted((zero_x, x_val))
            fill_class = "pos" if float(mean) >= 0 else "neg"
            parts.append(
                f'<rect x="{x_start:.2f}" y="{y + 5}" width="{max(1.5, abs(x_end - x_start)):.2f}" '
                f'height="16" rx="2" class="bar {fill_class}"/>'
            )
        if row["ci"]:
            lo, hi = float(row["ci"][0]), float(row["ci"][1])
            if math.isfinite(lo) and math.isfinite(hi):
                x_lo, x_hi = sorted((xmap(lo), xmap(hi)))
                parts.append(f'<line x1="{x_lo:.2f}" y1="{mid}" x2="{x_hi:.2f}" y2="{mid}" class="ci"/>')
                parts.append(f'<line x1="{x_lo:.2f}" y1="{mid - 5}" x2="{x_lo:.2f}" y2="{mid + 5}" class="ci"/>')
                parts.append(f'<line x1="{x_hi:.2f}" y1="{mid - 5}" x2="{x_hi:.2f}" y2="{mid + 5}" class="ci"/>')
        if row["random"] is not None and math.isfinite(float(row["random"])):
            xr = xmap(float(row["random"]))
            parts.append(
                f'<path d="M {xr:.2f} {mid - 5} L {xr + 4.5:.2f} {mid} L {xr:.2f} {mid + 5} '
                f'L {xr - 4.5:.2f} {mid} Z" class="randmark"/>'
            )
        value_text = _fmt_pct(mean)
        if row["ci"]:
            value_text += f"  {_fmt_range(row['ci'])}"
        parts.append(
            f'<text x="{width - 6}" y="{mid + 4}" text-anchor="end" class="value">{html.escape(value_text)}</text>'
        )
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def _heatmap_table(results: dict[str, Any], side: str) -> str:
    model_policy = results["config"]["model"]["policy"]
    columns: list[tuple[str, str, str]] = [(policy, "rule", f"{policy} R") for policy in POLICY_NAMES]
    model_entry = results["policies"][model_policy]["sides"][side]["stage2"]
    if model_entry.get("model_enabled", False) and model_entry.get("model") is not None:
        columns.append((model_policy, "model", f"{model_policy} M"))
    cells: list[tuple[float | None, int, bool]] = []
    for fold in results["folds"]:
        fid = int(fold["fold_index"])
        for policy, arm_key, _ in columns:
            entry = results["policies"][policy]["sides"][side]
            summary = entry["stage1"]["rule"] if arm_key == "rule" else entry["stage2"].get("model")
            if summary is None:
                cells.append((None, 0, True))
                continue
            part = next((f for f in summary["folds"] if int(f["fold"]) == fid), None)
            if part is None:
                cells.append((None, 0, True))
            else:
                cells.append((part.get("mean_net_return"), int(part.get("alerts", 0)), bool(part.get("zero_alert", False))))
    magnitudes = [abs(v) for v, _, _ in cells if v is not None and math.isfinite(float(v))]
    max_abs = max(magnitudes) if magnitudes else 0.01
    head = "".join(f"<th>{html.escape(label)}</th>" for _, _, label in columns)
    rows_html = []
    cell_index = 0
    for fold in results["folds"]:
        start = str(fold["val_start"])[:10]
        end = str(fold["val_end"])[:10]
        row_cells = []
        for _policy, _arm_key, _label in columns:
            value, alerts, zero = cells[cell_index]
            cell_index += 1
            if zero or alerts == 0:
                text, style, cls = "0 alerts", "", "heat zero"
            elif value is None or not math.isfinite(float(value)):
                text, style, cls = "—", "", "heat na"
            else:
                intensity = min(1.0, abs(float(value)) / max_abs) * 0.34
                color = (
                    f"rgba(30, 138, 92, {intensity:.3f})" if float(value) >= 0
                    else f"rgba(194, 76, 60, {intensity:.3f})"
                )
                style, text, cls = f' style="background:{color}"', _fmt_pct(value, 2), "heat"
            row_cells.append(f'<td class="{cls}"{style} title="{alerts} alerts">{text}</td>')
        rows_html.append(f'<tr><th class="foldhead">{start} → {end}</th>{"".join(row_cells)}</tr>')
    return (
        '<div class="tablewrap"><table class="heatgrid">'
        f'<thead><tr><th>Validation quarter</th>{head}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )


def _summary_table(results: dict[str, Any], side: str) -> str:
    rows = []
    for policy in POLICY_NAMES:
        entry = results["policies"][policy]["sides"][side]
        arms = [("rule", entry["stage1"]["rule"])]
        stage2 = entry["stage2"]
        if stage2.get("status") != "not_preregistered" and stage2.get("model") is not None and stage2.get("model_enabled", True):
            arms.append(("model", stage2["model"]))
        for arm_key, summary in arms:
            bootstrap = summary.get("bootstrap") or {}
            random_controls = entry["stage1"]["random_controls"]
            if arm_key == "rule":
                random_mean = random_controls.get("matched_mean")
                excess = random_controls.get("random_excess")
                matched_complete = random_controls.get("matched_complete")
            else:
                benchmark = summary.get("random_benchmark") or {}
                random_mean = benchmark.get("random_mean")
                excess = benchmark.get("random_excess")
                matched_complete = benchmark.get("matched_complete")
            tail = summary.get("tail_loss") or {}
            best3 = summary.get("best3_dependency") or {}
            rows.append(
                "<tr>"
                f"<td>{html.escape(policy)}</td><td>{arm_key}</td>"
                f"<td class=num>{summary['alerts']}</td><td class=num>{summary['closed']}</td>"
                f"<td class=num>{summary['right_censored']}</td>"
                f"<td class=num>{summary['zero_alert_quarter_count']}/{summary['total_folds']}</td>"
                f"<td class=num>{_fmt_pct(summary['mean_net_return'])}</td>"
                f"<td class=num>{_fmt_range(bootstrap.get('net_return_interval_95'))}</td>"
                f"<td class=num>{_fmt_pct(summary['median_net_return'])}</td>"
                f"<td class=num>{_fmt_num(summary['win_rate'] * 100 if summary['win_rate'] is not None else None, 1)}%</td>"
                f"<td class=num>{_fmt_num(summary['profit_factor'])}</td>"
                f"<td class=num>{_fmt_num(summary['mean_r_multiple'])}</td>"
                f"<td class=num>{_fmt_num(summary['mean_holding_hours'], 1)}</td>"
                f"<td class=num>{_fmt_pct(summary['mean_mae_return'], 2)}</td>"
                f"<td class=num>{_fmt_pct(summary['mean_mfe_return'], 2)}</td>"
                f"<td class=num>{_fmt_pct(summary['mean_total_cost'])}</td>"
                f"<td class=num>{_fmt_pct(tail.get('worst_net_return'))}</td>"
                f"<td class=num>{_fmt_pct(best3.get('mean_excluding_best3'))}</td>"
                f"<td class=num>{_fmt_pct(random_mean)}</td>"
                f"<td class=num>{_fmt_pp(excess)}</td>"
                f"<td class=num>{'yes' if matched_complete else 'no'}</td>"
                "</tr>"
            )
    return (
        '<div class="tablewrap"><table class="summary">'
        "<thead><tr><th>Policy</th><th>Arm</th><th>Alerts</th><th>Closed</th><th>Right-cens</th>"
        "<th>Zero qtrs</th><th>Mean net</th><th>95% block CI</th><th>Median net</th>"
        "<th>Win</th><th>PF</th><th>Mean R</th><th>Hours</th><th>MAE</th><th>MFE</th>"
        "<th>Cost</th><th>Worst</th><th>Mean ex-best3</th><th>Matched random</th>"
        "<th>Random excess</th><th>Matched complete</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _render_chart(results: dict[str, Any], cfg: dict[str, Any]) -> str:
    folds = results["folds"]
    fold_count = len(folds)
    start = str(cfg["start_inclusive"])[:19]
    end = str(cfg["end_exclusive"])[:19]
    fit_start = str(cfg["fit_start"])[:19]
    validation_end = str(results["validation_end"])[:19]
    followup = cfg["followup_days"]
    costs = cfg["costs"]
    sections = []
    fit_rows = []
    model_policy = cfg["model"]["policy"]
    for side in SIDES:
        sections.append(f"<h3>{side} direction</h3>{_summary_table(results, side)}")
        entry = results["policies"][model_policy]["sides"][side]
        fits = entry["stage2"].get("fits", [])
        model_enabled = bool(entry["stage2"].get("model_enabled", False))
        fitted = sum(1 for f in fits if f.get("status") == "fitted")
        scored = sum(int(f.get("scored", 0)) for f in fits)
        fit_rows_min = min((int(f.get("fit_rows", 0)) for f in fits if f.get("status") == "fitted"), default=0)
        fit_rows_max = max((int(f.get("fit_rows", 0)) for f in fits if f.get("status") == "fitted"), default=0)
        fit_rows.append(
            f"<tr><td>{side}</td><td>{html.escape(model_policy)}</td>"
            f"<td class=num>{'yes' if model_enabled else 'no (disabled)'}</td>"
            f"<td class=num>{fitted}/{len(fits)}</td>"
            f"<td class=num>{scored}</td><td class=num>{fit_rows_min}–{fit_rows_max}</td>"
            f"<td class=num>{entry['stage2'].get('model_entries', 0) if model_enabled else 0}</td>"
            f"<td class=num>{entry['stage2'].get('scorable_candidates', 0) if model_enabled else 0}</td></tr>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BTC 4h MA144 MA-risk exploration</title>
<style>
:root{{color-scheme:light dark;--bg:#f7f6f2;--panel:#ffffff;--ink:#1c2420;--sub:#5b6660;--line:#cbd3cc;--pos:#1a7f64;--neg:#c24c3c;--grid:#dce2dc;--focus:#2c6f9e}}
@media (prefers-color-scheme: dark){{:root{{--bg:#111714;--panel:#17201c;--ink:#e8eee9;--sub:#a5b3aa;--line:#33413a;--pos:#4bb596;--neg:#e3796a;--grid:#2a3530;--focus:#73b3dd}}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;font-size:13px;line-height:1.45}}
main{{max-width:1140px;margin:0 auto;padding:22px 16px 42px}}
h1{{font-size:21px;margin:0 0 6px}}h2{{font-size:16px;margin:26px 0 8px}}h3{{font-size:13px;margin:16px 0 6px;color:var(--sub)}}
p{{margin:7px 0}}.lead,.note,.meta{{color:var(--sub);font-size:12px}}.cards{{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px;min-width:150px}}
.card b{{display:block;font-size:14px}}.legend{{display:flex;gap:15px;flex-wrap:wrap;color:var(--sub);font-size:12px;margin:4px 0 8px}}
.legend span{{display:inline-flex;align-items:center;gap:5px}}.swatch{{width:13px;height:13px;border-radius:3px;display:inline-block}}
.swatch.pos{{background:var(--pos)}}.swatch.neg{{background:var(--neg)}}.diamond{{width:9px;height:9px;background:var(--ink);transform:rotate(45deg);display:inline-block}}
svg.bars{{width:100%;height:auto;background:var(--panel);border:1px solid var(--line);border-radius:9px}}
.plotbg{{fill:transparent}}.grid{{stroke:var(--grid);stroke-width:1}}.zero{{stroke:var(--ink);stroke-width:1.4}}
.bar.pos{{fill:var(--pos)}}.bar.neg{{fill:var(--neg)}}.ci{{stroke:var(--ink);stroke-width:1.3}}.randmark{{fill:var(--ink);opacity:.72}}
.rowlabel{{fill:var(--ink);font-size:11px}}.axis{{fill:var(--sub);font-size:10px}}.value{{fill:var(--ink);font-size:10px;font-variant-numeric:tabular-nums}}
.tablewrap{{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:9px}}
table{{border-collapse:collapse;width:100%;font-size:11px;font-variant-numeric:tabular-nums}}
th,td{{padding:6px 7px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
th{{position:sticky;top:0;background:var(--panel);font-weight:650}}td.num{{text-align:right}}
table.summary td:first-child{{font-weight:600}}
table.heatgrid{{min-width:100%}}.heatgrid th.foldhead{{min-width:185px}}
td.heat{{text-align:right;min-width:64px}}td.heat.zero{{text-align:center;color:var(--sub)}}td.heat.na{{text-align:center;color:var(--sub)}}
.empty{{color:var(--sub)}}code{{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:1px 4px}}
</style>
</head>
<body><main>
<h1>BTC 4h price/MA144 MA-risk exploration</h1>
<p class="lead">Exploratory preregistered stage-1/stage-2 offline research. No desktop connection, no web calls, no model activation. Single-alert nominal returns; overlapping positions are not compounded into a portfolio.</p>
<div class="cards">
<div class="card"><span>Data</span><b>{start} → {end}</b><span class="meta">continuous 15m UTC, {results['data']['rows']:,} bars</span></div>
<div class="card"><span>Validation</span><b>{fold_count} calendar quarters</b><span class="meta">{fit_start} → {validation_end}; {followup}d follow-up to cutoff</span></div>
<div class="card"><span>Entry</span><b>price/MA144 B/S</b><span class="meta">4h close confirmation; next 15m open fill</span></div>
<div class="card"><span>Costs</span><b>{costs['taker_fee']*100:.2f}% / side + {costs['slippage']*10000:.1f}bp / side</b><span class="meta">no funding, no leverage in stages 1–2</span></div>
<div class="card"><span>Initial risk</span><b>D = min(1.5×ATR14, 2.5%×entry)</b><span class="meta">R = net return / (D / actual entry)</span></div>
<div class="card"><span>Bootstrap</span><b>{cfg['random_draws']:,} quarter blocks</b><span class="meta">with replacement; zero-alert quarters retained</span></div>
</div>
<p class="note">Policies: {html.escape(', '.join(POLICY_NAMES))}. Exits use the shared <code>NominalMarket</code> contract: next-open fills after 4h confirmation, gap-aware hard stops with adverse slippage, SMA exits, optional breakeven/stagnation/time exits. Model fitting is frozen only for <code>{html.escape(model_policy)}</code>; other rule policies have no model fits.</p>

<h2>Mean net return by policy and arm</h2>
<div class="legend"><span><i class="swatch pos"></i>positive mean net</span><span><i class="swatch neg"></i>negative mean net</span><span>whiskers: 95% quarter-block bootstrap interval</span><span><i class="diamond"></i>matched random mean (equal legs then times, same quarter/phase/age)</span></div>
<h3>B direction (price / MA144 long entries)</h3>{_bar_svg(results, 'B')}
<h3>S direction (price / MA144 short entries)</h3>{_bar_svg(results, 'S')}

<h2>Per-quarter mean net return (zero-alert quarters retained)</h2>
<p class="note">Cells show mean net return for each validation quarter; <code>0 alerts</code> marks a zero-alert quarter. R = rule arm, M = model arm (only {html.escape(model_policy)}).</p>
<h3>B direction</h3>{_heatmap_table(results, 'B')}
<h3>S direction</h3>{_heatmap_table(results, 'S')}

<h2>Validation summary statistics</h2>
<p class="note">Net return includes fees and slippage. Mean/median over closed outcomes; right-censored and zero-alert counts retained. Gross win/loss, R, MAE/MFE, holding hours, exit reasons, tail loss, best-3 dependency, full matched-random buckets and fit records are in results.json, trades.csv and random_controls.csv.</p>
{''.join(sections)}

<h2>Stage-2 walk-forward model fits ({html.escape(model_policy)} only)</h2>
<p class="note">Each fold fits only prior closed rule outcomes with <code>label_available_time &lt; fold origin</code> strictly. Features are decision-time 4h MA context only; a model arm alert needs predicted net return strictly &gt; 0.0. Other policies have no model fits.</p>
<div class="tablewrap"><table class="summary">
<thead><tr><th>Side</th><th>Policy</th><th>Enabled</th><th>Fitted folds</th><th>Scored</th><th>Fit rows range</th><th>Model alerts</th><th>Scorable</th></tr></thead>
<tbody>{''.join(fit_rows)}</tbody></table></div>

<h2>Method and limitations</h2>
<ul>
<li>Cropped continuous 15m UTC OHLCV is validated first; 25 prior 4h MA-context features are computed after cropping with a common finite mask. Entry is a strict price/MA144 4h crossing confirmed at the close and filled at the next 15m open.</li>
<li>Initial risk D = min(atr_multiple × 4h ATR14 at decision, stop_cap × actual entry price); defaults 1.5× and 2.5% apply to all six policies for normalization. Fees/slippage enter the net return numerator; no leverage or isolated-margin liquidation is applied here (separate stress stage).</li>
<li>Hard stops use trade-price 15m extremes and gap to the open when the bar opens beyond the stop, then deduct adverse slippage. BE15 enables a cost-covering breakeven on the next bar after 1.5D favorable excursion, never retroactively in the triggering bar. Stagnation checks the first six complete 4h closes for a best favorable gross move above 1%. Structure invalidity uses 4h close against SMA144. Time exit caps away at 18 complete 4h bars. Normal exits fill at the next 15m open.</li>
<li>Matched random controls preserve quarter, direction, observable MA200 distance/slope phase and trend-age bucket (&lt;24h, 24–72h, ≥72h); within bucket, trend legs are weighted equally then times within each leg. Any unresolved eligible time invalidates its leg and bucket mean rather than taking only completed outcomes.</li>
<li>Quarter-block bootstrap resamples all validation quarters with replacement and keeps zero-alert quarters as zero-count blocks; intervals are not multiple-comparison adjusted. The last 14 days only follow existing positions; signals and open positions before the cutoff are listed separately in results.json/trades.csv.</li>
</ul>
</main></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Exploratory stage-1/stage-2 offline MA-risk runner on cropped continuous 15m OHLCV. "
            "Uses the shared NominalMarket contract; writes a new unique output directory; "
            "no desktop connection, no web calls, no model activation."
        ),
        epilog=(
            "Exploration only. Stage 1 simulates price/MA144 rule entries and matched random controls; "
            "stage 2 fits walk-forward XGBRegressor only for hard_stop_ma48. "
            "No desktop connection or model registration is performed."
        ),
    )
    parser.add_argument("--data", type=Path, required=True, help="Cropped continuous 15m UTC OHLCV feather/csv")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing paths are refused")
    parser.add_argument("--config", type=Path, default=ROOT / "examples/ma-risk-4h.json", help="Frozen JSON config")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()




