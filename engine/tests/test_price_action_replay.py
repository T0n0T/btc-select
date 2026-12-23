"""Strategy-defined alert trends survive rolling evaluation and incremental replay."""

import json

import numpy as np
import pandas as pd

from btc_select.runtime.replay import close_times, replay
from btc_select.ml.signals import TIERS, first_alerts, metric


def test_explicit_ineligible_direction_stays_suppressed():
    frame = pd.DataFrame({"trend": ["down"] * 3, "prob_B": [0.9] * 3, "alert_eligible_B": False})
    assert not first_alerts(frame, "B", 0.7).any()


def test_trend_following_replay_retains_deduplication_between_batches(tmp_path, monkeypatch):
    frame = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=10, freq="15min", tz="UTC"),
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0,
    })
    times = close_times(frame).tolist()

    def predict(data, *_):
        out = data.assign(trend="up", prob_B=0.9, prob_S=0.9, enter_long=1, enter_short=1, atr_4h=1.0)
        out.loc[out.index.isin([4, 5]), "trend"] = "down"
        out.loc[0, "enter_long"] = 0
        out["alert_eligible_B"] = out["trend"].eq("up")
        out["alert_eligible_S"] = out["trend"].eq("down")
        return out

    monkeypatch.setattr("btc_select.ml.training.predict", predict)
    metrics = {s: {str(t): metric(30, 30, t) for t in TIERS} for s in ("B", "S")}
    timeline = [{"time": times[0], "version": "test", "strategy": "SwingBreakoutRetest", "report": json.dumps({"metrics": metrics})}]
    cursor = {"time": 0, "trend": "flat", "sent": False}
    collected = []
    for i in (2, 5, 8):
        cursor, alerts, _ = replay(frame, "BTC", tmp_path, timeline, {0: 70}, cursor, [], times[i], True)
        collected.extend((a[1], a[2]) for a in alerts)
    assert collected == [(times[1], "B"), (times[4], "S"), (times[6], "B")]
    assert cursor["trend"] == "up" and cursor["sent"]


def test_rolling_aggregation_preserves_strategy_eligibility(monkeypatch):
    from btc_select.ml import training

    data = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=400, freq="15min", tz="UTC"),
        "close": 100.0, "atr_4h": 1.0, "trend": "up", "enter_long": 1, "enter_short": 0,
        "alert_eligible_B": True, "alert_eligible_S": False, "%-test": 1.0,
    })
    monkeypatch.setattr(training, "with_labels", lambda df, **_: df.assign(label_B=1.0, label_S=0.0, ret_B=0.01, ret_S=-0.01))
    monkeypatch.setattr(training, "_fit_and_calibrate_side", lambda *_, **__: ({}, {
        "status": "trained", "reason": "", "fit_samples": 30, "calibration_samples": 10, "calibration_mode": "holdout",
    }))
    monkeypatch.setattr(training, "_score_candidates_with_bundle", lambda df, *_: np.full(len(df), 0.9))
    folds = [{"fold_index": i, "val_start": data.iloc[a]["date"], "val_end": data.iloc[b]["date"]} for i, (a, b) in enumerate(((200, 300), (300, 399)))]
    result = training._evaluate_rolling_side_on_folds(data, folds, side="B", window_name="full", pair="BTC/USDT:USDT", feature_cols=["%-test"], xgb_params={}, threads=1, research_start=data.iloc[0]["date"])
    assert all(f["metrics"]["70"]["total"] == 1 for f in result["fold_records"])
    assert result["metrics"]["70"]["total"] == 1
