"""Matched candidate accounting and strict final-label-time fold boundaries."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[2] / "scripts/research-ma-risk.py"
    spec = importlib.util.spec_from_file_location("ma_risk_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_random_control_is_equal_leg_weighted_and_never_drops_unknown_paths(runner):
    data = pd.DataFrame(dict(
        is_validation_candidate=True, is_rule=[True, False, True], fold=0,
        phase="up", age_bucket="0-24", leg=[1, 1, 2],
        status="closed", exit_net_return=[0.04, 0.0, -0.01],
    ))
    folds = [dict(fold_index=0)]
    result = runner._matched_random_controls(data, folds, "hard_stop_ma48", "B")
    assert result["summary"]["matched_mean"] == pytest.approx(0.005)
    data.loc[1, ["status", "exit_net_return"]] = ["right_censored", np.nan]
    result = runner._matched_random_controls(data, folds, "hard_stop_ma48", "B")
    assert result["summary"]["matched_mean"] is None
    assert result["summary"]["unresolved_random_alerts"] == 2


def test_model_purges_final_label_at_and_after_fold_origin(runner):
    origin = pd.Timestamp("2024-01-01", tz="UTC")
    data = pd.DataFrame(dict(
        decision_time=pd.to_datetime(["2023-11-01", "2023-11-02", "2023-11-03", "2024-01-01"], utc=True),
        label_available_time=[origin - pd.Timedelta(seconds=1), origin, origin + pd.Timedelta(seconds=1), pd.NaT],
        status=["closed", "closed", "closed", "right_censored"], exit_net_return=[0.02, -0.01, 0.03, np.nan],
        signal_index=range(4),
    ))
    for column in ("decision_time", "label_available_time"):
        data[column] = pd.to_datetime(data[column], utc=True).dt.as_unit("ns")
    cfg = dict(model=dict(enabled=True, policy="hard_stop_ma48", prediction_threshold=0.0, min_fit_samples=30,
                          xgb=dict(n_estimators=1, max_depth=1, learning_rate=0.05, min_child_weight=5,
                                   subsample=0.8, colsample_bytree=0.8, reg_lambda=5)),
               policies={"hard_stop_ma48": {}}, resources=dict(threads=2))
    predictions, fits, _ = runner._stage2_predictions(data, np.ones((4, 2)),
        [dict(fold_index=0, val_start=origin, val_end=origin + pd.Timedelta(days=90))], cfg, lambda: None, 42)
    assert fits[0]["fit_rows"] == 1
    assert fits[0]["purged_at_exact_origin_label_time"] == 1
    assert fits[0]["candidates"] == 1
    assert np.isnan(predictions).all()


def test_bootstrap_refuses_incomplete_selected_outcomes_and_keeps_zero_quarters(runner):
    data = pd.DataFrame(dict(fold=[0, 1], status=["closed", "right_censored"], exit_net_return=[0.02, np.nan]))
    folds = [dict(fold_index=i) for i in range(3)]
    result = runner._block_bootstrap(data, folds, [0.0, 0.0, None], 100, 42)
    assert result["zero_alert_folds"] == [2]
    assert result["net_return_interval_95"] is None


def test_last_confirmed_cross_is_kept_as_unfilled_inventory(runner):
    dates = pd.date_range("2023-01-01T04:00Z", periods=3, freq="4h").as_unit("ns")
    prep = dict(spread=np.array([-1.0, -1.0, 1.0]), up=np.array([False, False, True]), down=np.zeros(3, dtype=bool),
                finite=np.ones(3, dtype=bool), decision_ns=dates.asi8, decision_dt=dates, m=3,
                end_ns=dates[-1].value,
                fold_of_j=np.array([0, 0, -1]), atr_price=np.ones(3), phase=np.array(["down"] * 3),
                period=np.array(["validation", "validation", "followup"]))
    view = runner._side_view(prep, "B")
    assert 2 in view["rule_js"]
    assert view["request_df"].loc[view["request_df"].signal_index.eq(2), "is_rule"].all()


def test_incomplete_arm_reports_only_explicit_observed_mean(runner):
    data = pd.DataFrame(dict(
        fold=[0, 0], status=["closed", "right_censored"],
        exit_reason=["ma", None], exit_net_return=[0.02, np.nan],
    ))
    for column in ("gross_return", "r_multiple", "holding_hours", "mae_return",
                   "mfe_return", "mae_r", "mfe_r", "total_cost", "fee_cost",
                   "slippage_cost", "funding_cost"):
        data[column] = [0.01, np.nan]
    origin = pd.Timestamp("2024-01-01", tz="UTC")
    folds = [dict(fold_index=0, val_start=origin, val_end=origin + pd.Timedelta(days=90))]
    result = runner._arm_summary(data, folds)
    assert result["complete"] is False
    assert result["alerts"] == 2
    assert result["right_censored"] == 1
    assert result["mean_net_return"] is None
    assert result["observed_mean_net_return"] == pytest.approx(0.02)
    assert result["folds"][0]["mean_net_return"] is None
