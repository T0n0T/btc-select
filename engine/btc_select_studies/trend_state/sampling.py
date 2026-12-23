"""Causal training-row sampling for the TrendState research ablation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MODES = ("S0_full", "S1_every6", "S2_random", "S3_cusum", "S4_structure", "S5_weighted")
CLASSES = (0, 1, 2)
DEFAULT_INTERVAL = 6
DEFAULT_EVENT_WEIGHT = 4.0


@dataclass(frozen=True)
class SamplePlan:
    mode: str
    full_rows: int
    selected_rows: int
    event_rows: int
    event_fraction: float
    weight_min: float
    weight_max: float
    class_counts: dict[str, int]


def cusum_events(x: pd.DataFrame, *, threshold_mult: float = 1.0) -> pd.Series:
    """Return causal price-change events using the current ATR scale.

    The accumulator is reset immediately after an event. It uses only the
    current close-to-close return and ATR already available at that decision,
    so future rows cannot change an earlier flag.
    """
    if threshold_mult <= 0 or not np.isfinite(threshold_mult):
        raise ValueError("threshold_mult must be positive and finite")
    required = {"close", "%-atr_pct_4h"}
    if not required.issubset(x.columns):
        raise ValueError("CUSUM requires close and %-atr_pct_4h")
    close = x["close"].to_numpy(float)
    atr = x["%-atr_pct_4h"].to_numpy(float)
    if len(close) == 0 or not np.isfinite(close).all() or not np.isfinite(atr).all() or (close <= 0).any():
        raise ValueError("CUSUM inputs must be finite and positive")
    changes = np.r_[0.0, np.diff(np.log(close))]
    flags = np.zeros(len(x), dtype=bool)
    positive = negative = 0.0
    for i in range(1, len(x)):
        threshold = max(float(atr[i]) * threshold_mult, 1e-12)
        positive = max(0.0, positive + changes[i] - threshold)
        negative = min(0.0, negative + changes[i] + threshold)
        if positive > 0.0 or negative < 0.0:
            flags[i] = True
            positive = negative = 0.0
    return pd.Series(flags, index=x.index, name="cusum")


def causal_event_frame(x: pd.DataFrame, structure: pd.Series) -> pd.DataFrame:
    """Build the event columns used by S3-S5 with strict index validation."""
    cusum = cusum_events(x)
    structure = structure.reindex(x.index, fill_value=False).astype(bool)
    return pd.DataFrame(
        {
            "cusum": cusum,
            "structure": structure,
            "structure_or_cusum": cusum | structure,
        },
        index=x.index,
    )


def _ensure_classes(selected: pd.DatetimeIndex, fit: pd.DataFrame) -> pd.DatetimeIndex:
    """Add the first missing class without using any future target information."""
    chosen = set(selected)
    values = fit.loc[fit.index.isin(chosen), "class"]
    missing = [label for label in CLASSES if label not in set(values.dropna().astype(int))]
    additions = []
    for label in missing:
        rows = fit.index[fit["class"].astype(int).eq(label) & ~fit.index.isin(chosen)]
        if len(rows):
            additions.append(rows[0])
    if additions:
        selected = selected.append(pd.DatetimeIndex(additions)).sort_values()
    return selected


def _uniform_indices(index: pd.DatetimeIndex, count: int) -> pd.DatetimeIndex:
    if count <= 0 or not len(index):
        return index[:0]
    positions = np.linspace(0, len(index) - 1, num=min(count, len(index)), dtype=int)
    return index[np.unique(positions)]


def select_training_rows(
    fit: pd.DataFrame,
    mode: str,
    events: pd.DataFrame | None = None,
    *,
    seed: int = 42,
    interval: int = DEFAULT_INTERVAL,
    event_weight: float = DEFAULT_EVENT_WEIGHT,
) -> tuple[pd.DatetimeIndex, pd.Series | None, SamplePlan]:
    """Select rows from a settled fitting block only.

    S1 and S2 have the same target count. S3 and S4 prioritize their causal
    events and fill the remaining quota with uniformly spaced background rows.
    S5 keeps every row and raises the event weight. Calibration rows are never
    passed to this function.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown sampling mode: {mode}")
    if fit.empty or not fit.index.is_monotonic_increasing or fit.index.has_duplicates:
        raise ValueError("fit must be a non-empty, sorted, unique index")
    if interval < 1 or event_weight < 1 or not np.isfinite(event_weight):
        raise ValueError("Invalid sampling parameters")
    if not fit["class"].isin(CLASSES).all():
        raise ValueError("fit contains invalid classes")

    full = fit.index
    if mode == "S0_full":
        selected = full
        weights = None
        event_count = 0
    elif mode == "S1_every6":
        selected = _ensure_classes(full[::interval], fit)
        weights = None
        event_count = 0
    elif mode == "S2_random":
        target = len(_ensure_classes(full[::interval], fit))
        rng = np.random.default_rng(seed)
        selected = pd.DatetimeIndex(rng.choice(full, size=min(target, len(full)), replace=False)).sort_values()
        selected = _ensure_classes(selected, fit)
        weights = None
        event_count = 0
    elif mode in ("S3_cusum", "S4_structure"):
        if events is None:
            raise ValueError(f"{mode} requires causal event flags")
        column = "cusum" if mode == "S3_cusum" else "structure"
        flags = events.reindex(full, fill_value=False)[column].astype(bool).to_numpy()
        event_index = full[flags]
        target = len(_ensure_classes(full[::interval], fit))
        if len(event_index) > target:
            rng = np.random.default_rng(seed)
            selected = pd.DatetimeIndex(rng.choice(event_index, size=target, replace=False)).sort_values()
        else:
            background = full[~flags]
            selected = event_index.append(_uniform_indices(background, target - len(event_index))).sort_values()
        selected = _ensure_classes(selected, fit)
        event_count = int(events.reindex(selected, fill_value=False)[column].astype(bool).sum())
        weights = None

    elif mode == "S5_weighted":
        if events is None:
            raise ValueError("S5_weighted requires causal event flags")
        flags = events.reindex(full, fill_value=False).structure_or_cusum.astype(bool)
        selected = full
        weights = pd.Series(np.where(flags.to_numpy(), event_weight, 1.0), index=full, name="weight")
        event_count = int(flags.sum())
    selected = selected.sort_values()
    event_column = {
        "S3_cusum": "cusum",
        "S4_structure": "structure",
        "S5_weighted": "structure_or_cusum",
    }.get(mode)
    selected_event = (
        int(events.reindex(selected, fill_value=False)[event_column].astype(bool).sum())
        if events is not None and event_column is not None
        else 0
    )
    selected_weights = weights.reindex(selected) if weights is not None else None
    class_counts = fit.loc[selected, "class"].astype(int).value_counts().sort_index().to_dict()
    plan = SamplePlan(
        mode=mode,
        full_rows=len(full),
        selected_rows=len(selected),
        event_rows=selected_event if mode != "S5_weighted" else event_count,
        event_fraction=selected_event / len(selected) if len(selected) else 0.0,
        weight_min=float(selected_weights.min()) if selected_weights is not None else 1.0,
        weight_max=float(selected_weights.max()) if selected_weights is not None else 1.0,
        class_counts={str(key): int(value) for key, value in class_counts.items()},
    )
    return selected, selected_weights, plan
