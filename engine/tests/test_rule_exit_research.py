import numpy as np
import pandas as pd
import pytest

from btc_select import rule_exit_research as research
from btc_select.experiment_config import DEFAULT_XGB_PARAMS
from btc_select.rule_exit import DAY


def test_regression_can_attribute_signals_to_their_actual_close_boundary(monkeypatch):
    origin = pd.Timestamp("2026-01-01", tz="UTC")
    step = pd.Timedelta(minutes=15)
    dates = pd.date_range("2025-12-01", periods=18, freq="D", tz="UTC").append(
        pd.DatetimeIndex([origin - step, origin + pd.Timedelta(hours=4) - step])
    )
    data = pd.DataFrame({"date": dates, "enter_long": 1, "alert_eligible_B": True, "%-feat": np.arange(20)})

    class Market:
        def labels(self, times, side):
            return pd.DataFrame(dict(status="closed", entry_time=times + step,
                                     exit_time=times + DAY, exit_net_return=.01), index=times.index)

    class Estimator:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y, sample_weight):
            np.testing.assert_array_equal(x[:, 0], np.arange(18))

        def predict(self, x):
            np.testing.assert_array_equal(x[:, 0], [18])
            return np.array([1.])

    monkeypatch.setattr(research, "XGBRegressor", Estimator)
    forecast, records = research.regression_scores(
        data, Market(), [{"fold_index": 1, "val_start": origin, "val_end": origin + pd.Timedelta(hours=4)}],
        side="B", selected={"features": ["%-feat"], "model": {"features": "all", "window": "1y", "xgb": "x"}},
        settings={"feature_sets": {"all": {}}, "resources": {"threads": 1}, "xgb_sets": {"x": DEFAULT_XGB_PARAMS}, "seed": 1},
        check_budget=lambda: None, decision_offset=step,
    )
    assert forecast.dropna().index.tolist() == [origin - step]
    assert records[0]["fit_entries"] == 18 and records[0]["scored"] == 1


@pytest.mark.parametrize("target,expected", [("exit_net_return", -1.25), ("best_4h_return", 2.5)])
def test_regression_purges_actual_future_exit_and_keeps_unresolved_predictions(monkeypatch, target, expected):
    origin = pd.Timestamp("2026-01-01", tz="UTC")
    dates = pd.date_range(origin - 21 * DAY, origin + DAY, freq="1D")
    data = pd.DataFrame(
        {
            "date": dates.insert(1, dates[0] + pd.Timedelta(hours=4)),
            "enter_long": 1,
            "alert_eligible_B": True,
            "%-feat": np.arange(24),
        }
    )
    labels = pd.DataFrame(
        {
            "status": "closed",
            "entry_time": data.date.dt.normalize() + DAY,
            "exit_time": data.date.dt.normalize() + 3 * DAY,
            "exit_day": data.date.dt.normalize() + 2 * DAY,
            "exit_net_return": -0.0125,
            "best_4h_return": 0.025,
        }
    )
    labels.loc[2, ["exit_time", "exit_day"]] = [
        origin + 4 * DAY,
        origin + 3 * DAY,
    ]  # Very long hold in the training window.
    labels.loc[22:, ["status", "exit_time", "exit_day", "exit_net_return"]] = [
        "right_censored",
        pd.NaT,
        pd.NaT,
        np.nan,
    ]

    class Market:
        def labels(self, times, side):
            assert side == "B"
            return labels.loc[times.index]

    class Estimator:
        def __init__(self, **kwargs):
            assert kwargs["objective"] == "reg:squarederror"

        def fit(self, x, y, sample_weight):
            assert x[:, 0].tolist() == [0, 1, *range(3, 20)]
            np.testing.assert_allclose(y, expected)
            assert sample_weight.tolist() == [0.5, 0.5] + [1.0] * 17

        def predict(self, x):
            np.testing.assert_array_equal(x[:, 0], [22, 23])
            return np.array([1.5, -3.5])

    monkeypatch.setattr(research, "XGBRegressor", Estimator)
    forecast, records = research.regression_scores(
        data,
        Market(),
        [{"fold_index": 1, "val_start": origin, "val_end": origin + 2 * DAY}],
        side="B",
        selected={"features": ["%-feat"], "model": {"features": "all", "window": "1y", "xgb": "x"}},
        settings={
            "feature_sets": {"all": {}},
            "resources": {"threads": 1},
            "xgb_sets": {"x": DEFAULT_XGB_PARAMS},
            "seed": 1,
        },
        check_budget=lambda: None,
        target_column=target,
    )
    np.testing.assert_allclose(forecast.dropna(), [0.015, -0.035])
    assert records[0]["latest_exit_time"] == origin
    assert records[0]["purged"] == 3 and records[0]["fit_days"] == 18


def _pool():
    return pd.DataFrame(
        {
            "fold": [0, 0, 1, 1],
            "leg": [1, 1, 2, 2],
            "rule": [True, False, True, False],
            "status": ["closed", "closed", "closed", "right_censored"],
            "exit_reason": ["A", "A", "B", None],
            "exit_reasons": [["A", "B"], ["A"], ["B"], []],
            "exit_net_return": [0.04, -0.02, 0.02, np.nan],
            "holding_days": [4, 8, 2, None],
            "entry_time": pd.date_range("2025-06-01", periods=4, freq="1D", tz="UTC"),
            "signal_24h_net": [0.01, -0.01, np.nan, 0],
            "next_open_24h_net": [0.03, -0.01, -0.01, -0.01],
        }
    )


def test_paired_returns_use_identical_signals_and_random_controls_include_censored_draws():
    pool = _pool()
    summary = research.compare(pool, "rule", draws=5000, seed=9, tests=24)
    assert summary["alerts"] == summary["closed"] == 2
    assert summary["mean"] == pytest.approx(0.03)
    assert summary["paired"]["count"] == 1
    assert summary["paired"]["entry_delta"] == pytest.approx(0.02)
    assert summary["paired"]["exit_delta"] == pytest.approx(0.01)
    assert summary["all_reason_counts"] == {"A": 1, "B": 2}
    assert summary["exit_reason_counts"] == {"A": 1, "B": 1}
    assert summary["valid_draws"] == 5000
    # Draw a censored second leg half of the time. The first leg then has weight 1 rather than 1/2.
    assert summary["random_mean"] == pytest.approx(0.0125, abs=0.001)
    assert not summary["research_screen_passed"]


def test_random_legs_are_never_reused_across_folds_and_empty_outcomes_stay_missing():
    pool = _pool()
    impossible = research.compare(pool.assign(leg=1), "rule", draws=100, seed=9, tests=24)
    assert impossible["control_status"] == "no_valid_matches"
    pool["rule"] = [False, False, False, True]
    summary = research.compare(pool, "rule", draws=100, seed=9, tests=24)
    assert summary["alerts"] == 1 and summary["closed"] == 0
    assert summary["status_counts"] == {"right_censored": 1}
    assert summary["mean"] is summary["random_mean"] is None and not summary["research_screen_passed"]


def test_first_alert_is_chosen_before_outcome_filtering_and_zero_forecast_does_not_qualify():
    scores = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=4, freq="4h", tz="UTC"),
            "fold": [0, 0, 1, 1],
            "leg_B": 0,
            "alert_eligible_B": True,
            "random_opportunity": True,
            "prob_B": [0.1, 0.9, 0.9, 0.8],
            "ret_B": [np.nan, np.nan, 0.5, 0.5],
            "enter_long": 1,
        }
    )

    class Market:
        def labels(self, dates, side):
            return pd.DataFrame({"status": ["right_censored", "right_censored", "closed", "closed"]})

    expected = pd.Series([0.0, -1.0, 2.0, 3.0], index=scores.date)
    opportunities = research._opportunities(scores, Market(), "B", 0.5, expected)
    assert opportunities.index[opportunities.rule].tolist() == [0]
    assert opportunities.index[opportunities.model].tolist() == [1]
    assert opportunities.index[opportunities.regression].tolist() == [2]


def test_funding_excludes_entry_and_exit_rollovers_and_missing_settlements_fail():
    idx = pd.date_range("2024-01-01", periods=10, freq="8h", tz="UTC").as_unit("ns")
    frame = pd.DataFrame({"date": idx - pd.Timedelta(minutes=15), "close": np.arange(100, 110)})
    rates = pd.Series([0.99, 0.01, 0, -0.01, 0.01, 0, 0.01, 0.01, 0.01, 0.99], index=idx)
    pool = pd.DataFrame(
        {
            "entry_time": [idx[0], idx[3], idx[6]],
            "entry_price": [100.0, 110.0, 120.0],
            "status": ["closed", "closed", "right_censored"],
            "exit_time": [idx[6], idx[9], pd.NaT],
        },
        index=[3, 8, 19],
    )
    cost = research.funding_costs(pool, "B", frame, rates)
    assert cost.loc[3] == pytest.approx((101 - 103 + 104) * 0.01 / 100)
    assert cost.loc[8] == pytest.approx((104 + 106 + 107 + 108) * 0.01 / 110)
    assert pd.isna(cost.loc[19])
    pd.testing.assert_series_equal(-cost, research.funding_costs(pool, "S", frame, rates))
    with pytest.raises(ValueError, match="settlements"):
        research.funding_costs(pool, "B", frame, rates.drop(idx[5]))
    with pytest.raises(ValueError, match="close"):
        research.funding_costs(pool, "B", frame.drop(index=2), rates)


def test_folds_without_eligible_opportunities_are_retained_in_stability_denominator():
    result = research.compare(_pool(), "rule", draws=100, seed=8, tests=24, fold_ids=[0, 1, 2])
    assert result["total_folds"] == 3 and result["active_folds"] == 2
    assert result["folds"][-1] == {"fold": 2, "alerts": 0, "closed": 0, "mean": None, "random_mean": None}
