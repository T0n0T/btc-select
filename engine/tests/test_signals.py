import numpy as np
import pandas as pd

from btc_select.runtime.candles import aggregate, to_chart
from btc_select.ml.signals import (
    WAVE_LABEL_VERSION,
    apply_wave_acceptance,
    evaluate,
    first_alerts,
    metric,
    pnl_stats,
    with_labels,
)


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
    assert len(aggregate(frame, "1h")) == 48
    assert aggregate(frame, "1h").volume.tolist() == [4.0] * 48
    assert aggregate(frame, "1d").volume.tolist() == [96, 96]
    assert len(aggregate(frame, "4h")) == 12
    partial = frame[frame.date != frame.date.min() + pd.Timedelta(minutes=15)]
    assert len(aggregate(partial, "1h")) == 47
    assert len(aggregate(partial, "4h")) == 11
    assert len(aggregate(partial, "1d")) == 1
    bars_15m = to_chart(frame, "15m")
    assert bars_15m[0]["time"] == 1767225600
    bars_1h = to_chart(frame, "1h")
    assert bars_1h[0]["time"] == 1767225600
    assert bars_1h[1]["time"] - bars_1h[0]["time"] == 3600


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


def test_first_alerts_uses_strategy_eligibility_for_trend_following():
    frame = pd.DataFrame(
        {
            "trend": ["up", "up", "down", "up"],
            "alert_eligible_B": [True, True, False, True],
            "alert_eligible_S": [False, False, True, False],
            "enter_long": [1, 1, 0, 1],
            "enter_short": [0, 0, 1, 0],
            "prob_B": [0.8] * 4,
            "prob_S": [0.8] * 4,
            "label_B": [1.0] * 4,
            "label_S": [1.0] * 4,
        }
    )
    assert first_alerts(frame, "B", 0.7).tolist() == [True, False, False, True]
    assert first_alerts(frame, "S", 0.7).tolist() == [False, False, True, False]
    assert first_alerts(frame, "B", 0.7, already_sent=True).tolist() == [False, False, False, True]
    assert evaluate(frame)["B"]["70"]["total"] == 2


def test_search_prioritizes_hit_rate_when_sufficient():
    from btc_select.ml.validation import score_side_metrics

    def rank(hits, total, brier=None):
        return score_side_metrics({"70": metric(hits, total, 70)}, num_folds=2, brier=brier)

    assert rank(32, 40) > rank(45, 60) > rank(21, 30) > rank(29, 29)
    # Viable >=50% with >=30 samples beats insufficient samples, but sub-50% overconfidence loses
    # to both positive-edge small samples and honest zero-alert models.
    assert rank(21, 30) > rank(18, 30) > rank(29, 29) > rank(5, 9, 0.235) > rank(0, 0, 0.221)
    assert rank(0, 0, 0.221) > rank(6, 17, 0.253) > rank(11, 33, 0.263) > rank(11, 35, 0.235)
    # Better calibration breaks ties when neither model emits alerts at 70%.
    assert rank(0, 0, 0.220) > rank(0, 0, 0.245)


def test_wave_atr_barrier_labels_tie_break_and_purge():
    n = 320
    dates = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    df = pd.DataFrame(
        dict(
            date=dates,
            open=100.0,
            high=100.5,
            low=99.5,
            close=100.0,
            volume=10.0,
            atr_4h=2.0,
        )
    )
    # Row 0 (B): TP = 100 + 2.5*2 = 105, SL = 100 - 2.0*2 = 96 -> TP hit at bar 5
    df.loc[5, "high"] = 106.0
    # Row 10 (B): both SL and TP hit in same candle 12 -> conservative rule: SL wins
    df.loc[12, "high"] = 106.0
    df.loc[12, "low"] = 95.0
    # Row 20 (S): TP = 95, SL = 104 -> TP hit at bar 25
    df.loc[25, "low"] = 94.0

    labeled = with_labels(df, label_mode=WAVE_LABEL_VERSION)
    assert labeled["label_B"].iloc[0] == 1.0
    assert np.isclose(labeled["ret_B"].iloc[0], 0.05 - 0.001)
    assert labeled["label_B"].iloc[10] == 0.0
    assert np.isclose(labeled["ret_B"].iloc[10], -0.04 - 0.001)
    assert labeled["label_S"].iloc[20] == 1.0
    assert np.isclose(labeled["ret_S"].iloc[20], 0.05 - 0.001)
    # Last 288 rows must be purged (NaN)
    assert labeled["label_B"].iloc[-288:].isna().all()
    assert labeled["ret_B"].iloc[-288:].isna().all()


def test_pnl_stats_and_wave_joint_acceptance():
    stats = pnl_stats(np.array([0.04, -0.02, 0.03, -0.01]))
    assert np.isclose(stats["avg_return"], 0.01)
    assert np.isclose(stats["rr"], 0.035 / 0.015)
    assert np.isclose(stats["profit_factor"], 0.07 / 0.03)
    assert stats["max_drawdown"] < 0.0
    assert stats["total_return"] > 0.0

    # Construct sealed (12 trades, 7 hits = 58.3%, positive return) + rolling (40 trades, 22 hits = 55%, positive return)
    sealed_good = {
        side: {
            str(t): metric(7, 12, t, returns=np.array([0.04] * 7 + [-0.03] * 5), acceptance_mode="wave")
            for t in (50, 55, 60, 65, 70, 75, 80)
        }
        for side in ("B", "S")
    }
    rolling_good = {
        side: {
            str(t): metric(22, 40, t, returns=np.array([0.03] * 22 + [-0.02] * 18), acceptance_mode="wave")
            for t in (50, 55, 60, 65, 70, 75, 80)
        }
        for side in ("B", "S")
    }
    rolling_bad = {
        side: {
            str(t): metric(15, 40, t, returns=np.array([0.02] * 15 + [-0.03] * 25), acceptance_mode="wave")
            for t in (50, 55, 60, 65, 70, 75, 80)
        }
        for side in ("B", "S")
    }
    joint_ok = apply_wave_acceptance(sealed_good, rolling_good)
    assert joint_ok["B"]["50"]["passed"] is True
    assert joint_ok["B"]["55"]["passed"] is True
    assert joint_ok["B"]["60"]["passed"] is False  # 58.3% < 60%
    assert joint_ok["B"]["50"]["rolling_total"] == 40

    # Even if sealed 1y looks good, negative rolling OOS rejects joint acceptance.
    joint_rejected = apply_wave_acceptance(sealed_good, rolling_bad)
    assert joint_rejected["B"]["50"]["passed"] is False


def test_wave_scoring_prefers_positive_expectancy():
    from btc_select.ml.validation import score_side_metrics

    pos_30 = {"50": metric(17, 32, 50, returns=np.array([0.03] * 17 + [-0.02] * 15), acceptance_mode="wave")}
    neg_30 = {"50": metric(17, 32, 50, returns=np.array([0.01] * 17 + [-0.03] * 15), acceptance_mode="wave")}
    zero = {"50": metric(0, 0, 50, acceptance_mode="wave")}
    assert (
        score_side_metrics(pos_30, num_folds=4, brier=0.24, tier="50", acceptance_mode="wave")
        > score_side_metrics(zero, num_folds=4, brier=0.24, tier="50", acceptance_mode="wave")
        > score_side_metrics(neg_30, num_folds=4, brier=0.24, tier="50", acceptance_mode="wave")
    )
