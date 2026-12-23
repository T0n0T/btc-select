"""Chronological rolling validation, purging, and comparison utilities."""

from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=15)
ONE_YEAR = pd.Timedelta(days=365)
THREE_MONTHS = pd.Timedelta(days=90)
PURGE_WINDOW = pd.Timedelta(hours=24)

TIERS: tuple[str, ...] = ("50", "55", "60", "65", "70", "75", "80")
DEFAULT_TIER = "70"
WAVE_DEFAULT_TIER = "50"
MIN_ALERTS_PASS = 30
MIN_WILSON_LOW = 0.50

MIN_FIT_SAMPLES = 16
MIN_CAL_SAMPLES = 8
MIN_CLASS_SAMPLES_FIT = 2
MIN_CLASS_SAMPLES_CAL = 2

# Total history includes the unchanged final 365-day holdout. A fold's fit window
# is a separate choice and must stay within this history.
DEFAULT_HISTORY_DAYS = 3 * ONE_YEAR.days
MIN_HISTORY_DAYS = (2 * ONE_YEAR + THREE_MONTHS).days


def validate_history_days(value):
    if value == "full" or (type(value) is int and value >= MIN_HISTORY_DAYS):
        return value
    raise ValueError(f"history_days 必须是至少 {MIN_HISTORY_DAYS} 的整数或 full（含最近 365 天封存）")


def history_start(first, end_exclusive, days):
    """Cap the requested range by data availability before computing a timedelta."""
    if validate_history_days(days) == "full" or days >= (end_exclusive - first).days + 1:
        return first
    return max(first, end_exclusive - pd.Timedelta(days=days))


def training_history(frame, days, *, research_boundary=None):
    """Apply the same trailing limit to full and physically separated research inputs."""
    validate_history_days(days)
    if frame.empty:
        return frame
    end = frame.date.iloc[-1] + STEP if research_boundary is None else research_boundary + ONE_YEAR
    start = history_start(frame.date.iloc[0], end, days)
    return frame.loc[frame.date >= start].reset_index(drop=True)


WINDOW_SPECS: dict[str, pd.Timedelta | None] = {
    "1y": pd.Timedelta(days=365),
    "2y": pd.Timedelta(days=730),
    "3y": pd.Timedelta(days=1095),
    "full": None,
}


def to_json_safe(value: Any) -> Any:
    """Recursively convert objects into strict JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        ts = value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
        return ts.isoformat()
    if isinstance(value, pd.Timedelta):
        return value.total_seconds()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, np.ndarray):
        return [to_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    if pd.isna(value):
        return None
    return str(value)


def normalize_ohlcv_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a chronologically sorted, 15m-aligned UTC-ns copy with a clean RangeIndex."""
    cols = ["date", "open", "high", "low", "close", "volume"]
    if frame is None or frame.empty:
        out = pd.DataFrame(columns=cols)
        out["date"] = pd.to_datetime(out["date"], utc=True).astype("datetime64[ns, UTC]")
        for col in ("open", "high", "low", "close", "volume"):
            out[col] = out[col].astype(np.float64)
        return out
    df = frame[cols].copy()
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.as_unit("ns")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    df = df.dropna(subset=cols)
    df = df[df["date"].dt.floor("15min") == df["date"]]
    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def empty_side_metrics(acceptance_mode: str = "standard") -> dict[str, dict[str, Any]]:
    """Return zeroed tier metrics matching signals.evaluate schema."""
    min_alerts = 8 if acceptance_mode == "wave" else MIN_ALERTS_PASS
    return {
        tier: {
            "hits": 0,
            "total": 0,
            "rate": 0.0,
            "low": 0.0,
            "high": 0.0,
            "passed": False,
            "min_alerts": min_alerts,
            "acceptance_mode": acceptance_mode,
            "avg_return": None,
            "total_return": None,
            "rr": None,
            "profit_factor": None,
            "max_drawdown": None,
        }
        for tier in TIERS
    }


def empty_metrics(acceptance_mode: str = "standard") -> dict[str, dict[str, dict[str, Any]]]:
    """Return empty B/S tier metrics matching signals.evaluate schema."""
    return {
        "B": empty_side_metrics(acceptance_mode),
        "S": empty_side_metrics(acceptance_mode),
    }


def compute_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """Compute Brier score for finite binary labels and probabilities."""
    if y_true.size == 0 or y_prob.size == 0:
        return None
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    if not np.any(mask):
        return None
    diff = y_prob[mask] - y_true[mask]
    return float(np.mean(diff * diff))


def split_research_and_sealed(
    frame: pd.DataFrame,
    *,
    sealed_span: pd.Timedelta = ONE_YEAR,
) -> dict[str, Any]:
    """Split normalized OHLCV frame into research pool and untouched final 1-year sealed set."""
    if frame.empty:
        return {
            "research": frame.copy(),
            "sealed": frame.copy(),
            "data_start": None,
            "data_end": None,
            "sealed_start": None,
            "sealed_end": None,
            "research_start": None,
            "research_end": None,
        }

    data_start = frame["date"].iloc[0]
    data_end = frame["date"].iloc[-1]
    sealed_end_excl = data_end + STEP
    sealed_start = sealed_end_excl - sealed_span

    research = frame.loc[frame["date"] < sealed_start].reset_index(drop=True)
    sealed = frame.loc[frame["date"] >= sealed_start].reset_index(drop=True)

    return {
        "research": research,
        "sealed": sealed,
        "data_start": data_start,
        "data_end": data_end,
        "sealed_start": sealed_start,
        "sealed_end": data_end,
        "research_start": research["date"].iloc[0] if not research.empty else None,
        "research_end": research["date"].iloc[-1] if not research.empty else None,
    }


def build_rolling_folds(
    research_start: pd.Timestamp,
    sealed_start: pd.Timestamp,
    *,
    min_train: pd.Timedelta = ONE_YEAR,
    val_span: pd.Timedelta = THREE_MONTHS,
) -> list[dict[str, Any]]:
    """Build chronological non-overlapping 3-month validation folds anchored before sealed_start."""
    if research_start is None or sealed_start is None:
        return []

    raw_folds: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cursor_end = sealed_start
    while True:
        val_start = cursor_end - val_span
        if val_start - research_start < min_train:
            break
        raw_folds.append((val_start, cursor_end))
        cursor_end = val_start

    raw_folds.reverse()
    folds: list[dict[str, Any]] = []
    for idx, (val_start, val_end) in enumerate(raw_folds):
        pre_span = val_start - research_start
        eligible = []
        for win_name, win_span in WINDOW_SPECS.items():
            if win_span is None:
                if pre_span >= min_train:
                    eligible.append(win_name)
            elif pre_span >= win_span:
                eligible.append(win_name)
        folds.append(
            {
                "fold_index": idx,
                "val_start": val_start,
                "val_end": val_end,
                "pre_span": pre_span,
                "eligible_windows": eligible,
            }
        )
    return folds


def window_train_bounds(
    research_start: pd.Timestamp,
    val_start: pd.Timestamp,
    window_name: str,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Compute (fit_start, cal_start, val_start) bounds inside a fold's training window."""
    span = WINDOW_SPECS[window_name]
    train_start = research_start if span is None else max(research_start, val_start - span)
    total_train = val_start - train_start
    cal_span = min(pd.Timedelta(days=120), max(pd.Timedelta(days=90), total_train // 4))
    cal_start = val_start - cal_span
    return train_start, cal_start, val_start


def summarize_window_eligibility(
    folds: list[dict[str, Any]],
    research_start: pd.Timestamp | None,
    sealed_start: pd.Timestamp | None,
    *,
    windows: list[str] | tuple[str, ...] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[int]]:
    """Determine eligible folds per window and common folds shared across eligible windows."""
    max_pre_days = 0.0
    if research_start is not None and sealed_start is not None and folds:
        max_pre_days = max((f["val_start"] - research_start).total_seconds() / 86400.0 for f in folds)

    selected_windows = list(WINDOW_SPECS) if windows is None else list(windows)
    eligibility: dict[str, dict[str, Any]] = {}
    eligible_sets: list[set[int]] = []

    for win_name in selected_windows:
        win_span = WINDOW_SPECS[win_name]
        req_days = int(win_span.days) if win_span is not None else int(ONE_YEAR.days)
        fold_ids = [f["fold_index"] for f in folds if win_name in f["eligible_windows"]]
        if not fold_ids:
            missing_days = max(0.0, req_days - max_pre_days)
            reason = (
                f"Insufficient history for '{win_name}' window: max pre-validation span "
                f"{max_pre_days:.1f}d < required {req_days}d (missing {missing_days:.1f}d)."
            )
            eligibility[win_name] = {
                "status": "skipped",
                "reason": reason,
                "required_days": req_days,
                "eligible_fold_indices": [],
            }
        else:
            eligibility[win_name] = {
                "status": "eligible",
                "reason": "",
                "required_days": req_days,
                "eligible_fold_indices": fold_ids,
            }
            eligible_sets.append(set(fold_ids))

    if not eligible_sets:
        return eligibility, []
    common = sorted(set.intersection(*eligible_sets))
    return eligibility, common


def merge_and_evaluate(
    scored_frames: list[pd.DataFrame],
    evaluate_fn: Callable[[pd.DataFrame], dict[str, Any]],
) -> dict[str, Any]:
    """Concatenate chronological out-of-sample scored slices and evaluate via signals.evaluate."""
    non_empty = [df for df in scored_frames if df is not None and not df.empty]
    if not non_empty:
        return empty_metrics()
    merged = (
        pd.concat(non_empty, axis=0, ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return evaluate_fn(merged)


def _score_wave_side_metrics(
    side_metrics: dict[str, dict[str, Any]],
    *,
    brier: float | None = None,
    tier: str = WAVE_DEFAULT_TIER,
) -> float:
    """Rank rolling-validation performance for low-frequency wave strategies by fee-adjusted PnL + edge."""
    m = side_metrics.get(tier, {})
    m55 = side_metrics.get("55", {})
    total = int(m.get("total", 0))
    rate = float(m.get("rate", 0.0))
    raw_avg = m.get("avg_return")
    avg_ret = float(raw_avg) if (raw_avg is not None and math.isfinite(float(raw_avg))) else None
    raw_pf = m.get("profit_factor")
    if raw_pf is not None and math.isfinite(float(raw_pf)):
        pf = min(float(raw_pf), 3.0)
    else:
        pf = 2.0 if (avg_ret is not None and avg_ret > 0.0 and total > 0) else 0.0

    # Small bonus if 55% tier also maintains positive expectancy with meaningful alerts.
    t55 = int(m55.get("total", 0))
    a55 = m55.get("avg_return")
    bonus_55 = 0.0
    if t55 >= 15 and a55 is not None and math.isfinite(float(a55)) and float(a55) > 0.0:
        bonus_55 = min(float(a55) * 100.0, 2.0) * 5.0

    brier_val = min(max(float(brier), 0.0), 0.5) if (brier is not None and math.isfinite(brier)) else None
    target_alerts = MIN_ALERTS_PASS
    tier_rate = int(tier) / 100.0

    if total >= target_alerts and avg_ret is not None and avg_ret > 0.0 and rate >= tier_rate:
        # Band 1: full sample sufficiency, hits target win rate, and positive fee-adjusted expectancy.
        base = (
            200.0
            + min(avg_ret * 100.0, 5.0) * 20.0
            + (rate - tier_rate) * 100.0
            + pf * 10.0
            + 0.05 * min(total, 120)
            + bonus_55
        )
        brier_weight = 2.0
    elif total >= target_alerts and avg_ret is not None and avg_ret > 0.0:
        # Band 2: >=30 alerts with positive net expectancy via favorable R:R even if rate slightly < tier.
        base = (
            120.0
            + min(avg_ret * 100.0, 5.0) * 25.0
            + (rate - 0.45) * 60.0
            + pf * 8.0
            + 0.03 * min(total, 120)
            + bonus_55
        )
        brier_weight = 4.0
    elif total >= 10 and avg_ret is not None and avg_ret > 0.0:
        # Band 3: positive net expectancy with partial sample coverage.
        credibility = total / float(target_alerts)
        base = (
            40.0
            + credibility * (min(avg_ret * 100.0, 4.0) * 20.0 + pf * 6.0)
            - 0.8 * float(target_alerts - total)
        )
        brier_weight = 8.0
    elif total < 10:
        # Band 4: too few alerts at target tier; prefer better calibration (lower Brier).
        base = -25.0 + 0.5 * total
        brier_weight = 12.0
    else:
        # Band 5: >=10 alerts with negative fee-adjusted expectancy.
        neg_pct = max(avg_ret * 100.0, -5.0) if avg_ret is not None else -1.0
        base = -35.0 + neg_pct * 15.0 + min(0.0, (rate - 0.45) * 40.0)
        brier_weight = 10.0

    if brier_val is not None:
        base -= brier_weight * brier_val
    return float(base)


def score_side_metrics(
    side_metrics: dict[str, dict[str, Any]],
    *,
    num_folds: int,
    brier: float | None = None,
    tier: str = DEFAULT_TIER,
    acceptance_mode: str = "standard",
) -> float:
    """Rank rolling-validation performance: passed -> viable>=30 -> positive-edge -> honest-zero -> overconfident."""
    if acceptance_mode == "wave":
        return _score_wave_side_metrics(side_metrics, brier=brier, tier=tier)
    m = side_metrics.get(tier, {})
    m60 = side_metrics.get("60", {})
    hits = int(m.get("hits", 0))
    total = int(m.get("total", 0))
    rate = float(m.get("rate", 0.0))
    low = float(m.get("low", 0.0))
    passed = bool(m.get("passed", False))

    total_60 = int(m60.get("total", 0))
    rate_60 = float(m60.get("rate", 0.0))

    # The same minimum applies whether the study has one fold or many.
    target_alerts = MIN_ALERTS_PASS
    brier_val = min(max(float(brier), 0.0), 0.5) if (brier is not None and math.isfinite(brier)) else None

    if passed:
        # Band 1: fully passes sample-count, tier hit-rate, and Wilson lower-bound acceptance.
        # Even a 0.5 percentage point hit-rate improvement wins over all tie-breakers.
        base = 200.0 + rate * 100.0 + low * 0.50 + 0.002 * min(total, 200)
        brier_weight = 0.25
    elif total >= target_alerts and rate >= MIN_WILSON_LOW:
        # Band 2: sufficient alerts with genuine positive edge (>= 50%), below full tier acceptance.
        base = 80.0 + rate * 100.0 + low * 5.0 + 0.01 * min(total, 200)
        brier_weight = 2.0
    elif total > 0 and rate >= MIN_WILSON_LOW:
        # Band 3: positive edge (>= 50%) but fewer than 30 alerts; shrink small-sample rate.
        shortfall = float(target_alerts - total)
        credibility = min(total, 15) / 15.0
        base = 20.0 + credibility * (rate - MIN_WILSON_LOW) * 30.0 + low * 25.0 - 0.8 * shortfall
        brier_weight = 10.0
    elif total == 0:
        # Band 4: conservative/honest zero alerts at target tier (better than sub-50% false alarms).
        if total_60 > 0 and rate_60 >= MIN_WILSON_LOW:
            base = -15.0 + (rate_60 - MIN_WILSON_LOW) * 20.0 + 0.05 * min(total_60, 60)
        else:
            base = -25.0
        brier_weight = 10.0
    else:
        # Band 5: overconfident sub-50% alerts at target tier; penalize rate deficit and misses.
        misses = max(0, total - hits)
        deficit = MIN_WILSON_LOW - rate
        base = -35.0 - deficit * 60.0 - 0.4 * min(misses, 50)
        brier_weight = 10.0

    if brier_val is not None:
        base -= brier_weight * brier_val
    return float(base)


def score_joint_metrics(
    metrics: dict[str, dict[str, dict[str, Any]]],
    *,
    active_sides: tuple[str, ...],
    num_folds: int,
    brier_by_side: dict[str, float | None] | None = None,
    tier: str = DEFAULT_TIER,
    acceptance_mode: str = "standard",
) -> float:
    """Aggregate Spec 5.3 optimization scores across active sides."""
    if not active_sides:
        return -1000.0
    brier_map = brier_by_side or {}
    scores = [
        score_side_metrics(
            metrics[side],
            num_folds=num_folds,
            brier=brier_map.get(side),
            tier=tier,
            acceptance_mode=acceptance_mode,
        )
        for side in active_sides
    ]
    return float(sum(scores) / len(scores))
