"""Forecast diagnostics on common fully settled labels, never used to select policies."""

import numpy as np
import pandas as pd

from .replay import paired_interval, quarters
from .training import CLASSES


def skill(delta, groups):
    return {"improvement": np.mean(delta), "quarter_ci95": paired_interval(delta, groups)}


def classification(frame):
    y = frame.actual_class.to_numpy(int)
    truth = np.eye(3)[y]
    results, losses = {}, {}
    for kind in ("prior", "raw", "p"):
        probs = frame[[f"{kind}_{name}" for name in CLASSES]].to_numpy()
        ll = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-15, 1))
        brier = ((truth - probs) ** 2).sum(axis=1)
        losses[kind] = (ll, brier)
        confidence = probs.max(axis=1)
        hit = probs.argmax(axis=1) == y
        bins = []
        for bucket in range(10):
            mask = np.minimum((confidence * 10).astype(int), 9) == bucket
            if mask.any():
                bins.append(
                    {
                        "lower": bucket / 10,
                        "n": mask.sum(),
                        "mean_p": confidence[mask].mean(),
                        "hit": hit[mask].mean(),
                    }
                )
        results[kind] = {
            "log_loss": ll.mean(),
            "brier": brier.mean(),
            "confidence_bins": bins,
            "ece": sum(abs(row["hit"] - row["mean_p"]) * row["n"] for row in bins) / len(y),
            "class_mean": probs.mean(axis=0),
        }
    groups = quarters(frame.index)
    results["class_frequency"] = truth.mean(axis=0)
    for i, metric in enumerate(("log_loss", "brier")):
        results[f"{metric}_vs_prior"] = skill(losses["prior"][i] - losses["p"][i], groups)
        results[f"{metric}_vs_raw"] = skill(losses["raw"][i] - losses["p"][i], groups)
    # Decompose log loss so correctly predicting FLAT cannot masquerade as directional skill.
    # Conditional losses are scored only ex post on observations outside the ATR band.
    active = y != 1
    components = {}
    for kind in ("prior", "p"):
        down, flat, up = (frame[f"{kind}_{c}"].to_numpy() for c in CLASSES)
        movement = -np.log(np.where(active, down + up, flat))
        direction = -np.log((np.where(y == 2, up, down) / (up + down))[active])
        components[kind] = (movement, direction)
    results["movement_vs_prior"] = skill(components["prior"][0] - components["p"][0], groups)
    results["direction_n"] = active.sum()
    results["direction_vs_prior"] = (
        skill(components["prior"][1] - components["p"][1], groups[active]) if active.any() else None
    )
    return results


def rank_ic(score, realized):
    if score.nunique() < 2 or realized.nunique() < 2:
        return None
    return score.rank().corr(realized.rank())


def score_quality(frame, column, hours):
    score = frame[column]
    groups = quarters(frame.index)
    quantile = score.groupby(groups).rank(pct=True, method="average")
    # Tied scores stay together. Bins describe the held-out predictions retrospectively.
    bins = np.ceil(quantile * 5).astype(int)
    grouped = []
    for q in range(1, 6):
        part = frame.loc[bins == q]
        grouped.append({"n": len(part), "return": part.actual_return.mean(), "next": part.market.mean()})
    returns = np.array([g["return"] for g in grouped])
    stride = max(1, hours // 4)
    by_quarter = {}
    for quarter, part in frame.groupby(groups):
        by_quarter[quarter] = {
            "n": len(part),
            "rank_ic": rank_ic(part[column], part.actual_return),
            "next_ic": rank_ic(part[column], part.market),
        }
    result = {
        "rank_ic": rank_ic(score, frame.actual_return),
        "next_ic": rank_ic(score, frame.market),
        "quintiles": grouped,
        "monotone": bool((np.diff(returns) >= 0).all()),
        "top_minus_bottom": returns[-1] - returns[0],
        "by_quarter": by_quarter,
        "disjoint_ic_by_offset": [
            rank_ic(score.iloc[k::stride], frame.actual_return.iloc[k::stride]) for k in range(stride)
        ],
    }
    for metric in ("rank_ic", "next_ic"):
        values = [row[metric] for row in by_quarter.values() if row[metric] is not None]
        if values:
            result[f"{metric}_quarter_mean"] = np.mean(values)
            result[f"{metric}_quarter_ci95"] = paired_interval(values, np.arange(len(values)))
    return result


def prediction_summary(prediction: pd.DataFrame, market: pd.Series, hours: int) -> dict:
    if not prediction.index.equals(market.index):
        raise ValueError("Forecast and replay clocks differ")
    valid = prediction.actual_y.notna()
    frame = prediction.loc[valid].join(market.rename("market"))
    err = (frame.actual_y - frame.predicted_y).abs()
    naive = (frame.actual_y - frame.prior_y).abs()
    return {
        "n": len(frame),
        "purged": (~valid).sum(),
        "classification": classification(frame),
        "regression": {
            "mae_atr": err.mean(),
            "prior_mae_atr": naive.mean(),
            "mae_vs_prior": skill(naive - err, quarters(frame.index)),
            "mae_return": (frame.expected_return - frame.actual_return).abs().mean(),
        },
        "class_score": score_quality(frame, "direction_score", hours),
        "reg_score": score_quality(frame, "predicted_y", hours),
        "return_score": score_quality(frame, "expected_return", hours),
    }
