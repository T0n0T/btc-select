"""Known-accounting examples for offline distribution and uncertainty reports."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest


def load_script():
    path = Path(__file__).resolve().parents[2] / "scripts/analyze-ma-risk.py"
    spec = importlib.util.spec_from_file_location("nominal_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows():
    return pd.DataFrame(dict(
        status=["closed"] * 4, exit_net_return=[0.04, -0.02, 0.0, 0.02],
        r_return=[2.0, -1.0, 0.0, 1.0], exit_reason="ma", gap_stop=False,
        ambiguous_bars=0, fold=[0, 0, 1, 1],
    ))


def test_payoff_and_profit_factor_remain_different_metrics():
    report = load_script().describe(rows())
    assert report["payoff_ratio"] == pytest.approx(1.5)
    assert report["profit_factor"] == pytest.approx(3.0)
    assert report["mean"] == pytest.approx(0.01)
    assert report["mean_r"] == pytest.approx(0.5)
    assert report["zero_after_costs"] == 1


def test_unsettled_alert_invalidates_complete_mean_and_keeps_count():
    data = rows()
    data.loc[3, ["status", "exit_net_return", "r_return"]] = ["right_censored", float("nan"), float("nan")]
    report = load_script().describe(data)
    assert report["alerts"] == 4 and report["closed"] == 3
    assert report["settlement_ratio"] == 0.75
    assert report["mean"] is None
    assert report["observed_mean"] == pytest.approx(0.02 / 3)


def test_paired_bootstrap_keeps_zero_quarter_and_identical_selection_is_zero():
    data = rows()
    folds = [dict(fold_index=i) for i in range(3)]
    result = load_script().bootstrap_comparison(data, data, folds, draws=500)
    assert result["mean_improvement"] == 0
    assert result["interval_95"].tolist() == [0, 0]
    assert result["effective_draws"] <= 500
