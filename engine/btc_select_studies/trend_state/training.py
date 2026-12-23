"""Expanding single-contract forecasts, independent of replay and state selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from .sampling import MODES, select_training_rows

CALIBRATION = pd.Timedelta(days=90)
TEMPERATURES = (2 / 3, 1.0, 1.5, 2.0, 3.0, 5.0)
ROUNDS = 64
PARAMS = {
    "tree_method": "hist",
    "device": "cpu",
    "nthread": 1,
    "seed": 42,
    "max_depth": 2,
    "eta": 0.05,
    "min_child_weight": 20,
    "lambda": 5.0,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
}
CLASSES = ("down", "flat", "up")


def temperature_scale(probabilities, temperature):
    logits = np.log(np.clip(probabilities.astype(float), 1e-15, 1)) / temperature
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def log_loss(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())


def training_split(target: pd.DataFrame, start: pd.Timestamp):
    """Both feature time and realized target time must precede the next partition."""
    cal_start = start - CALIBRATION
    fit = target.loc[(target.index < cal_start) & (target.end < cal_start)]
    cal = target.loc[(target.index >= cal_start) & (target.index < start) & (target.end < start)]
    if fit.empty or cal.empty or fit.isna().any().any() or cal.isna().any().any():
        raise ValueError("Missing training or calibration observations")
    if fit["class"].nunique() < 3:
        raise ValueError("Fitting requires all three classes")
    return fit, cal


def predict_block(
    x: pd.DataFrame,
    target: pd.DataFrame,
    index: pd.DatetimeIndex,
    *,
    sampling_mode: str = "S0_full",
    sampling_events: pd.DataFrame | None = None,
    sampling_seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Fit a fresh pair of shallow trees. The held-out block supplies only features."""
    if sampling_mode not in MODES:
        raise ValueError(f"Unknown sampling mode: {sampling_mode}")
    fit, cal = training_split(target, index[0])
    selected, weights, sample_plan = select_training_rows(
        fit,
        sampling_mode,
        sampling_events,
        seed=sampling_seed,
    )
    train = fit.loc[selected]
    columns = x.filter(regex="^%-").columns.tolist()

    def matrix(times, label=None):
        return xgb.DMatrix(x.loc[times, columns], label=label, nthread=1)

    fit_matrix = matrix(train.index, train["class"])
    if weights is not None:
        fit_matrix.set_weight(weights.to_numpy(float))
    classifier = xgb.train({**PARAMS, "objective": "multi:softprob", "num_class": 3}, fit_matrix, ROUNDS)
    fit_matrix.set_label(train.y)
    regressor = xgb.train({**PARAMS, "objective": "reg:squarederror"}, fit_matrix, ROUNDS)
    cal_prob = classifier.predict(matrix(cal.index))
    y_cal = cal["class"].to_numpy(int)
    losses = [log_loss(y_cal, temperature_scale(cal_prob, t)) for t in TEMPERATURES]
    temperature = TEMPERATURES[int(np.argmin(losses))]
    test = matrix(index)
    raw = classifier.predict(test).astype(float)
    scaled = temperature_scale(raw, temperature)
    prior = (np.bincount(train["class"].to_numpy(int), minlength=3) + 1) / (len(train) + 3)
    pred = pd.DataFrame(index=index)
    for i, name in enumerate(CLASSES):
        pred[f"raw_{name}"] = raw[:, i]
        pred[f"p_{name}"] = scaled[:, i]
        pred[f"prior_{name}"] = prior[i]
    pred["direction_score"] = scaled[:, 2] - scaled[:, 0]
    pred["predicted_y"] = regressor.predict(test).astype(float)
    pred["prior_y"] = fit.y.median()
    pred["expected_return"] = pred.predicted_y * x.loc[index, "%-atr_pct_4h"]

    def stats(rows):
        return {"rows": len(rows), "first": rows.index[0], "last": rows.index[-1], "last_end": rows.end.max()}

    return pred, {
        "fit": stats(fit),
        "fit_rows_used": len(train),
        "sampling": {
            "mode": sample_plan.mode,
            "full_rows": sample_plan.full_rows,
            "selected_rows": sample_plan.selected_rows,
            "event_rows": sample_plan.event_rows,
            "event_fraction": sample_plan.event_fraction,
            "weight_min": sample_plan.weight_min,
            "weight_max": sample_plan.weight_max,
            "class_counts": sample_plan.class_counts,
        },
        "calibration": stats(cal),
        "forecast_from": index[0],
        "forecast_last": index[-1],
        "temperature": temperature,
        "calibration_losses": losses,
        "classifier_gain": classifier.get_score(importance_type="gain"),
        "regressor_gain": regressor.get_score(importance_type="gain"),
    }
