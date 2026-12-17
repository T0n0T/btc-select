import numpy as np
import pandas as pd

from btc_select.candles import aggregate, to_chart
from btc_select.signals import evaluate, first_alerts, metric, with_labels


def history():
    dates = pd.date_range("2026-01-01", periods=193, freq="15min", tz="UTC")
    return pd.DataFrame(
        dict(
            date=dates,
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1.0,
            atr_4h=4.0,
        )
    )


def test_aggregate_uses_complete_utc_intervals():
    frame = history()
    frame = pd.concat([frame, frame.iloc[:1]]).sample(frac=1, random_state=42)
    assert aggregate(frame, "1d").volume.tolist() == [96, 96]
    assert len(aggregate(frame, "4h")) == 12
    partial = frame[frame.date != frame.date.min() + pd.Timedelta(minutes=15)]
    assert len(aggregate(partial, "4h")) == 11
    assert len(aggregate(partial, "1d")) == 1
    assert to_chart(frame, "15m")[0]["time"] == 1767225600


def test_labels_use_signal_relative_closes_and_require_complete_horizon():
    frame = history()
    for sign, side in [(1, "B"), (-1, "S")]:
        frame.close = 100.0
        frame.loc[[17, 33, 49, 97], "close"] = 100 + sign * 2
        labels = with_labels(frame)["label_" + side]
        assert labels.iloc[1] == 1
        assert labels.iloc[0] == 0
        assert np.isnan(labels.iloc[-96])
        assert np.isnan(with_labels(frame.drop(index=20))["label_" + side].loc[1])


def test_first_crossing_and_new_trend():
    frame = pd.DataFrame(
        dict(
            trend=["down"] * 3 + ["flat", "down", "up"],
            prob_B=[0.61, 0.72, 0.91, 0.85, 0.72, 0.9],
            prob_S=[0.75] * 6,
            label_B=[0, 1, 0, 0, 1, 0],
            label_S=[1] * 6,
        )
    )
    assert first_alerts(frame, "B", 0.70).tolist() == [
        False,
        True,
        False,
        False,
        True,
        False,
    ]
    assert first_alerts(frame, "B", 0.70, True).sum() == 1
    scores = evaluate(frame)
    assert scores["B"]["70"]["hits"] == 2
    assert scores["B"]["60"]["hits"] == 1
    assert scores["S"]["70"]["total"] == 1
    assert metric(21, 30, 70)["passed"]
    assert not metric(20, 30, 70)["passed"]
    assert not metric(29, 29, 70)["passed"]


def test_search_prioritizes_hit_rate_when_sufficient():
    from btc_select.validation import score_side_metrics

    def rank(hits, total):
        return score_side_metrics({"70": metric(hits, total, 70)}, num_folds=2)

    assert rank(32, 40) > rank(45, 60) > rank(29, 29)
