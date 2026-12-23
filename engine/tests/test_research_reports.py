"""Hand-checkable tests for whitelisted research report projection and comparison."""

from __future__ import annotations

import copy
import json
import math

import pytest

from btc_select.research.reports import config_changes, compare_reports, project_report

TIERS = ("50", "55", "60", "65", "70", "75", "80")
STANDARD_LABEL = "six-4h-from-signal-v1"
WAVE_LABEL = "atr-tp25-sl20-72h-v1"
FOLD_A = ("2024-01-01T00:00:00+00:00", "2024-04-01T00:00:00+00:00")  # 91 days
FOLD_B = ("2024-04-01T00:00:00+00:00", "2024-07-01T00:00:00+00:00")  # 91 days
FOLD_C = ("2024-07-01T00:00:00+00:00", "2024-10-01T00:00:00+00:00")  # 92 days
DAYS_PER_MONTH = 30.4375
Z = 1.959963984540054


def wilson_ref(hits: int, total: int) -> tuple[float | None, float | None, float | None]:
    """Independent 95% Wilson score interval matching signals.metric."""
    if total <= 0:
        return None, None, None
    rate = hits / total
    z2 = Z * Z
    mid = (hits + z2 / 2) / (total + z2)
    half = Z * math.sqrt(total * rate * (1 - rate) + z2 / 4) / (total + z2)
    return rate, max(0.0, mid - half), min(1.0, mid + half)


def side_stats(
    hits: int,
    total: int,
    *,
    avg_return: float | None = None,
    candidates: int | None = None,
    labeled: int | None = None,
    status: str = "trained",
    reason: str = "",
    window: str = "1y",
    brier: float | None = None,
    brier_samples: int | None = None,
) -> dict:
    rate = hits / total if total else 0.0
    metric = {
        "hits": hits,
        "total": total,
        "rate": rate,
        "low": 0.0,
        "high": 0.0,
        "passed": False,
        "min_alerts": 30,
        "acceptance_mode": "standard",
        "avg_return": avg_return,
        "total_return": 0.01 if avg_return is not None else None,
        "rr": 1.2 if avg_return is not None else None,
        "profit_factor": 1.1 if avg_return is not None else None,
        "max_drawdown": -0.05 if avg_return is not None else None,
    }
    return {
        "hits": hits,
        "total": total,
        "rate": rate,
        "avg_return": avg_return,
        "candidates": candidates,
        "labeled": labeled,
        "status": status,
        "reason": reason,
        "window": window,
        "brier": brier,
        "brier_samples": brier_samples,
        "metrics": {tier: dict(metric) for tier in TIERS},
    }


def side_record(index: int, start: str, end: str, stats: dict) -> dict:
    record = {
        "fold_index": index,
        "train_start": "2021-01-01T00:00:00+00:00",
        "train_end": end,
        "fit_start": "2021-01-01T00:00:00+00:00",
        "fit_end": "2023-07-01T00:00:00+00:00",
        "cal_start": "2023-07-01T00:00:00+00:00",
        "cal_end": start,
        "val_start": start,
        "val_end": end,
        "window": stats["window"],
        "status": stats["status"],
        "reason": stats["reason"],
        "fit_samples": 120,
        "cal_samples": 40,
        "calibration_mode": "holdout",
        "val_candidates": stats["candidates"] if stats["candidates"] is not None else 20,
        "val_labeled_candidates": stats["labeled"] if stats["labeled"] is not None else 15,
        "metrics": stats["metrics"],
    }
    if stats["brier"] is not None:
        record["brier"] = stats["brier"]
    if stats["brier_samples"] is not None:
        record["brier_samples"] = stats["brier_samples"]
    return record


def make_fold(
    index: int,
    dates: tuple[str, str],
    *,
    b: dict | None = None,
    s: dict | None = None,
    extra: dict | None = None,
) -> dict:
    start, end = dates
    b_stats = b or side_stats(5, 10, avg_return=0.01)
    s_stats = s or side_stats(4, 10, avg_return=0.002)
    fold = {
        "fold_index": index,
        "val_start": start,
        "val_end": end,
        "is_common_fold": True,
        "use_czsc": True,
        "params": {"ma_period": 144},
        "purge_hours": 24,
        "sides": {
            "B": side_record(index, start, end, b_stats),
            "S": side_record(index, start, end, s_stats),
        },
    }
    if extra:
        fold.update(extra)
    return fold


def default_config(max_depth_b: int = 4) -> dict:
    return {
        "schema_version": 1,
        "study_id": "study_btc_01",
        "strategy": "Baseline",
        "features": {"czsc": "auto"},
        "windows": ["1y", "2y", "full"],
        "xgb": {"B": {"max_depth": max_depth_b}, "S": {"max_depth": 4}},
        "search": {"strategy_trials": 4, "xgb_trials": {"B": 3, "S": 3}, "seed": 42},
        "resources": {"threads": 2, "max_runtime_seconds": 1800},
        "params": {"ma_period": 144},
    }


def make_report(
    folds: list[dict],
    *,
    snapshot_id: str = "snap_001",
    symbol: str = "BTC",
    label_version: str = STANDARD_LABEL,
    acceptance_mode: str = "standard",
    tier: int = 70,
    rules_version: str = "rules-v1",
    config: dict | None = None,
    rolling_validation: dict | None = None,
    selection: dict | None = None,
) -> dict:
    return {
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "symbol": symbol,
        "label_version": label_version,
        "acceptance_mode": acceptance_mode,
        "tier": tier,
        "rules_version": rules_version,
        "config": config if config is not None else default_config(),
        "selection": selection
        if selection is not None
        else {
            "chosen_use_czsc": True,
            "chosen_window": {"B": "1y", "S": "1y"},
            "best_params": {"ma_period": 144},
            "xgb_params": {"B": {"max_depth": 4}, "S": {"max_depth": 4}},
            "optuna_trials_requested": 3,
            "optuna_trials_completed": 3,
            "optuna_best_value": 1.25,
        },
        "rolling_validation": rolling_validation if rolling_validation is not None else {"total_folds": len(folds)},
        "folds": folds,
    }


def rolling_metrics(hits_b: int, total_b: int, hits_s: int, total_s: int) -> dict:
    def tier_metric(hits: int, total: int) -> dict:
        rate = hits / total if total else 0.0
        return {
            "hits": hits,
            "total": total,
            "rate": rate,
            "low": 0.4,
            "high": 0.8,
            "passed": False,
            "min_alerts": 30,
            "acceptance_mode": "standard",
            "avg_return": None,
            "total_return": None,
            "rr": None,
            "profit_factor": None,
            "max_drawdown": None,
        }

    return {
        side: {tier: tier_metric(hits_b if side == "B" else hits_s, total_b if side == "B" else total_s) for tier in TIERS}
        for side in ("B", "S")
    }


def test_project_report_whitelists_paginates_and_redacts_sealed_logs_paths():
    config = {
        "schema_version": 1,
        "study_id": "study_btc_01",
        "strategy": "Baseline",
        "hypothesis": "try narrower trees; notes at /home/agent/private/notes.txt",
        "features": {"czsc": "auto", "secret_path": "/home/agent/features.json"},
        "windows": ["1y", "2y", "full", "invalid"],
        "xgb": {
            "B": {"max_depth": {"min": 2, "max": 4, "step": 1}, "n_estimators": 120, "device": "cuda"},
            "S": {"max_depth": 4},
            "X": {"max_depth": 9},
        },
        "search": {"strategy_trials": 4, "xgb_trials": {"B": 3, "S": 3}, "seed": 42, "log": "/tmp/search.log"},
        "resources": {"threads": 2, "max_runtime_seconds": 1800, "path": "/tmp/output"},
        "params": {"ma_period": 144, "bad_key": "/home/x"},
        "use_czsc": True,
        "log_path": "/home/agent/.btc-select/run.log",
    }
    folds = [
        make_fold(
            0,
            FOLD_A,
            s=side_stats(
                4,
                10,
                avg_return=0.002,
                brier=0.22,
                brier_samples=12,
                reason="ok but log /home/alice/secret/fold.log",
            ),
        ),
        make_fold(1, FOLD_B),
        make_fold(2, FOLD_C),
    ]
    folds[0]["sides"]["B"]["metrics"]["70"]["raw_debug"] = "hidden"
    folds[0]["sides"]["B"]["unknown_side_key"] = "/home/alice/secret"
    folds[0]["raw_fold_log"] = "hidden raw log"
    rolling = {
        "total_folds": 3,
        "common_fold_indices": [0, 1],
        "metrics": rolling_metrics(10, 20, 7, 20),
        "brier": {"B": 0.21, "S": 0.25},
        "window_comparison": {
            "1y": {
                "status": "eligible",
                "reason": "",
                "required_days": 365,
                "eligible_folds": 3,
                "common_folds_evaluated": 2,
                "common_metrics": rolling_metrics(10, 20, 7, 20),
                "calibration_brier": {"B": 0.21, "S": 0.25},
                "hidden_path": "/home/agent/window.json",
            }
        },
        "czsc_comparison": {
            "on": {
                "status": "eligible",
                "reason": "",
                "use_czsc": True,
                "folds_evaluated": 2,
                "metrics": rolling_metrics(10, 20, 7, 20),
                "raw_log": "/home/agent/czsc.log",
            },
            "off": {
                "status": "skipped",
                "reason": "disabled",
                "use_czsc": False,
                "folds_evaluated": 0,
                "metrics": rolling_metrics(0, 0, 0, 0),
            },
        },
        "sealed_metrics": {"B": {"70": {"hits": 99, "total": 100}}},
    }
    selection = {
        "chosen_use_czsc": True,
        "chosen_window": {"B": "1y", "S": "2y"},
        "best_params": {"ma_period": 144},
        "xgb_params": {"B": {"max_depth": 4}, "S": {"max_depth": 4}},
        "optuna_trials_requested": 3,
        "optuna_trials_completed": 3,
        "optuna_best_value": 1.25,
        "history": [{"stage": "xgb", "trial": 1, "params": {"max_depth": 4}, "value": 1.1, "log_file": "/home/x"}],
        "secret_field": "/home/agent/secret",
    }
    report = make_report(folds, rolling_validation=rolling, selection=selection)
    report.update(
        {
            "schema_version": 1,
            "strategy": "Baseline",
            "use_czsc": True,
            "status": "completed",
            "started_at": "2026-12-20T01:00:00+00:00",
            "finished_at": "2026-12-20T01:05:00+00:00",
            "duration_seconds": 300.0,
            "research_range": {
                "start": "2021-01-01T00:00:00+00:00",
                "end": "2024-12-31T23:45:00+00:00",
                "bars": 140000,
                "purge_hours": 24,
                "sealed_start": "2024-01-01T00:00:00+00:00",
            },
            "versions": {"freqtrade": "2026.11", "xgboost": "2.1.0", "venv_path": "/home/agent/.venv"},
            "sealed_test": {"status": "evaluated", "metrics": {"B": {"70": {"hits": 99}}}},
            "metrics": {"B": {"70": {"hits": 99, "total": 100}}},
            "details": "sealed 70%: B: 99/100",
            "sides": {"B": {"model_file": "side_B/inference.json", "reason": "/home/agent/model"}},
            "data_range": {"sealed_start": "2024-01-01T00:00:00+00:00", "sealed_bars": 35000},
            "raw_log": "line1\nline2",
            "log_lines": ["/home/agent/run.log"],
            "output_path": "/home/agent/reports/run_1",
        }
    )
    original_report = copy.deepcopy(report)
    original_config = copy.deepcopy(config)

    page = project_report(report, config, offset=1, limit=1)

    assert report == original_report
    assert config == original_config
    assert page["total"] == 3
    assert page["offset"] == 1
    assert page["limit"] == 1
    assert page["has_more"] is True
    assert [fold["fold_index"] for fold in page["folds"]] == [1]
    assert page["snapshot_id"] == "snap_001"
    assert page["symbol"] == "BTC"
    assert page["rules_version"] == "rules-v1"
    assert page["tier"] == 70
    assert page["status"] == "completed"
    assert page["research_range"] == {
        "start": "2021-01-01T00:00:00+00:00",
        "end": "2024-12-31T23:45:00+00:00",
        "bars": 140000,
        "purge_hours": 24,
    }
    assert page["versions"] == {"freqtrade": "2026.11", "xgboost": "2.1.0"}

    assert page["config"] == {
        "schema_version": 1,
        "study_id": "study_btc_01",
        "strategy": "Baseline",
        "hypothesis": "try narrower trees; notes at <path>",
        "features": {"czsc": "auto"},
        "windows": ["1y", "2y", "full"],
        "xgb": {
            "B": {"max_depth": {"min": 2, "max": 4, "step": 1}, "n_estimators": 120},
            "S": {"max_depth": 4},
        },
        "search": {"strategy_trials": 4, "xgb_trials": {"B": 3, "S": 3}, "seed": 42},
        "resources": {"threads": 2, "max_runtime_seconds": 1800},
        "params": {"ma_period": 144},
        "use_czsc": True,
    }
    assert page["selection"]["history"] == [
        {"stage": "xgb", "trial": 1, "params": {"max_depth": 4}, "value": 1.1}
    ]
    assert "secret_field" not in page["selection"]
    assert page["rolling_validation"]["brier"] == {"B": 0.21, "S": 0.25}
    assert page["rolling_validation"]["metrics"]["B"]["70"]["hits"] == 10
    assert "sealed_metrics" not in page["rolling_validation"]
    assert "hidden_path" not in page["rolling_validation"]["window_comparison"]["1y"]
    assert "raw_log" not in page["rolling_validation"]["czsc_comparison"]["on"]

    first = project_report(report, config, offset=0, limit=1)
    fold0 = first["folds"][0]
    assert set(fold0) == {
        "fold_index",
        "val_start",
        "val_end",
        "is_common_fold",
        "use_czsc",
        "params",
        "purge_hours",
        "sides",
    }
    side_b = fold0["sides"]["B"]
    side_s = fold0["sides"]["S"]
    assert side_b["reason"] == ""
    assert side_s["reason"] == "ok but log <path>"
    assert set(side_b["metrics"]["70"]) == {
        "hits",
        "total",
        "rate",
        "low",
        "high",
        "passed",
        "min_alerts",
        "acceptance_mode",
        "avg_return",
        "total_return",
        "rr",
        "profit_factor",
        "max_drawdown",
    }
    assert "raw_debug" not in side_b["metrics"]["70"]
    assert "unknown_side_key" not in side_b
    assert "raw_fold_log" not in fold0
    assert side_s["brier"] == 0.22
    assert side_s["brier_samples"] == 12

    tail = project_report(report, config, offset=2, limit=1)
    assert [fold["fold_index"] for fold in tail["folds"]] == [2]
    assert tail["has_more"] is False
    empty = project_report(report, config, offset=99, limit=10)
    assert empty["folds"] == []
    assert empty["total"] == 3
    assert empty["has_more"] is False

    dumped = json.dumps(page, ensure_ascii=False)
    for forbidden in (
        "/home",
        "sealed_test",
        "sealed_start",
        "sealed_metrics",
        "raw_log",
        "log_lines",
        "model_file",
        "inference.json",
        "venv_path",
        "secret_path",
        "secret_field",
        "log_path",
        "hidden_path",
        "details",
        "data_range",
    ):
        assert forbidden not in dumped

    with pytest.raises(ValueError):
        project_report(report, config, offset=-1)
    with pytest.raises(ValueError):
        project_report(report, config, limit=0)
    with pytest.raises(ValueError):
        project_report(report, config, offset=True)
    with pytest.raises(TypeError):
        project_report([], config)


def test_compare_reports_aligns_dates_pools_counts_and_reports_evidence():
    base_folds = [
        make_fold(
            0,
            FOLD_A,
            b=side_stats(2, 2, avg_return=0.02, candidates=10, labeled=5),
            s=side_stats(1, 10, avg_return=-0.002, candidates=12, labeled=11),
        ),
        make_fold(
            1,
            FOLD_B,
            b=side_stats(8, 18, avg_return=0.01, candidates=25, labeled=20),
            s=side_stats(6, 10, avg_return=0.003, candidates=14, labeled=12),
        ),
    ]
    cand_folds = [
        make_fold(
            5,
            FOLD_A,
            b=side_stats(2, 2, avg_return=0.03, candidates=10, labeled=5),
            s=side_stats(4, 10, avg_return=0.004, candidates=12, labeled=11),
        ),
        make_fold(
            7,
            FOLD_B,
            b=side_stats(10, 18, avg_return=0.015, candidates=25, labeled=20),
            s=side_stats(6, 10, avg_return=0.001, candidates=14, labeled=12),
        ),
        make_fold(8, FOLD_C, b=side_stats(9, 10, avg_return=0.05), s=side_stats(9, 10, avg_return=0.05)),
    ]
    baseline = make_report(base_folds)
    candidate = make_report(cand_folds, config=default_config(max_depth_b=3))
    original_baseline = copy.deepcopy(baseline)
    original_candidate = copy.deepcopy(candidate)

    result = compare_reports(baseline, candidate, tier=70)

    assert baseline == original_baseline
    assert candidate == original_candidate
    assert result["comparable"] is True
    assert result["reason"] == ""
    assert result["changes"] == [{"field": "xgb.B.max_depth", "before": 4, "after": 3}]
    assert result["coverage"]["common_date_folds"] == 2
    assert result["coverage"]["paired_side_folds"] == {"B": 2, "S": 2}
    assert [fold["fold_index"] for fold in result["coverage"]["unmatched_candidate_folds"]] == [8]
    assert result["coverage"]["unmatched_baseline_folds"] == []

    b = result["metrics"]["B"]
    assert b["baseline"]["sample_count"] == 20
    assert b["baseline"]["total"] == 20
    assert b["baseline"]["hits"] == 10
    assert b["baseline"]["rate"] == 0.5
    assert b["baseline"]["alerts_per_month"] == pytest.approx(20 * DAYS_PER_MONTH / 182)
    assert b["candidate"]["sample_count"] == 20
    assert b["candidate"]["hits"] == 12
    assert b["candidate"]["rate"] == 0.6
    expected_low, expected_high = wilson_ref(10, 20)[1], wilson_ref(10, 20)[2]
    assert b["baseline"]["wilson_low"] == pytest.approx(expected_low)
    assert b["baseline"]["wilson_high"] == pytest.approx(expected_high)
    assert b["baseline"]["wilson_low"] == pytest.approx(0.2993, abs=0.0005)
    assert b["baseline"]["wilson_high"] == pytest.approx(0.7007, abs=0.0005)
    assert b["delta"]["rate"] == pytest.approx(0.1)
    assert b["delta"]["hits"] == 2
    assert b["baseline"]["net_expectancy"] == pytest.approx(0.011)
    assert b["candidate"]["net_expectancy"] == pytest.approx(0.0165)
    assert b["delta"]["net_expectancy"] == pytest.approx(0.0055)
    assert b["baseline"]["avg_return"] == pytest.approx(0.011)
    assert b["baseline"]["worst_fold"]["fold_index"] == 1
    assert b["baseline"]["worst_fold"]["rate"] == pytest.approx(8 / 18)
    assert b["candidate"]["worst_fold"]["fold_index"] == 7
    assert b["delta"]["worst_fold"]["baseline_fold_index"] == 0
    assert b["delta"]["worst_fold"]["candidate_fold_index"] == 5
    assert b["delta"]["worst_fold"]["delta_rate"] == pytest.approx(0.0)
    assert b["baseline"]["worst_expectancy_fold"]["fold_index"] == 1
    assert b["baseline"]["worst_expectancy_fold"]["avg_return"] == pytest.approx(0.01)
    assert b["candidate"]["worst_expectancy_fold"]["fold_index"] == 7
    assert b["delta"]["worst_expectancy_fold"]["baseline_fold_index"] == 1
    assert b["delta"]["worst_expectancy_fold"]["candidate_fold_index"] == 7
    assert b["delta"]["worst_expectancy_fold"]["delta_avg_return"] == pytest.approx(0.005)
    assert b["delta"]["degraded"] is False
    assert b["delta"]["improved"] is True
    assert b["delta"]["verdict"] == "improved"
    assert b["baseline"]["brier"] is None
    assert b["delta"]["brier"] is None

    s = result["metrics"]["S"]
    assert s["baseline"]["sample_count"] == 20
    assert s["baseline"]["hits"] == 7
    assert s["baseline"]["rate"] == 0.35
    assert s["candidate"]["hits"] == 10
    assert s["candidate"]["rate"] == 0.5
    assert s["delta"]["rate"] == pytest.approx(0.15)
    assert s["baseline"]["net_expectancy"] == pytest.approx(0.0005)
    assert s["candidate"]["net_expectancy"] == pytest.approx(0.0025)
    assert s["delta"]["net_expectancy"] == pytest.approx(0.002)

    assert result["degraded"] is False
    assert result["degraded_sides"] == []
    assert result["improved_sides"] == ["B", "S"]

    assert len(result["folds"]) == 2
    assert result["folds"][0]["baseline_fold_index"] == 0
    assert result["folds"][0]["candidate_fold_index"] == 5
    assert result["folds"][0]["B"]["paired"] is True
    assert result["folds"][0]["B"]["baseline"]["alerts_per_month"] == pytest.approx(2 * DAYS_PER_MONTH / 91)
    assert result["folds"][0]["B"]["candidate"]["alerts_per_month"] == pytest.approx(2 * DAYS_PER_MONTH / 91)
    assert result["folds"][1]["B"]["delta"]["hits"] == 2
    assert result["folds"][1]["B"]["delta"]["rate"] == pytest.approx(2 / 18)
    assert result["folds"][1]["B"]["delta"]["avg_return"] == pytest.approx(0.005)
    assert result["folds"][0]["B"]["baseline"]["val_candidates"] == 10
    assert result["folds"][0]["B"]["baseline"]["val_labeled_candidates"] == 5
    assert result["folds"][0]["B"]["baseline"]["dedup_removed"] == 3

    limitations = result["limitations"]
    assert "unmatched_folds_excluded_from_aggregation" in limitations
    assert "brier_unavailable:B" in limitations
    assert "profit_factor_rr_total_return_max_drawdown_not_pooled_from_fold_counts" in limitations


def test_compare_reports_reports_one_side_degradation_without_hiding_other_side_gain():
    base_folds = [
        make_fold(
            0,
            FOLD_A,
            b=side_stats(8, 10, avg_return=0.02),
            s=side_stats(5, 10, avg_return=0.001),
        ),
        make_fold(
            1,
            FOLD_B,
            b=side_stats(8, 10, avg_return=0.02),
            s=side_stats(5, 10, avg_return=0.001),
        ),
    ]
    cand_folds = [
        make_fold(
            0,
            FOLD_A,
            b=side_stats(3, 10, avg_return=0.002),
            s=side_stats(8, 10, avg_return=0.004),
        ),
        make_fold(
            1,
            FOLD_B,
            b=side_stats(4, 10, avg_return=0.003),
            s=side_stats(8, 10, avg_return=0.004),
        ),
    ]
    result = compare_reports(make_report(base_folds), make_report(cand_folds), tier=70)
    assert result["comparable"] is True
    assert result["changes"] == []
    assert result["degraded"] is True
    assert result["degraded_sides"] == ["B"]
    assert result["improved_sides"] == ["S"]

    b = result["metrics"]["B"]
    assert b["baseline"]["rate"] == 0.8
    assert b["candidate"]["rate"] == 0.35
    assert b["delta"]["verdict"] == "degraded"
    assert b["delta"]["degraded"] is True
    assert b["delta"]["degraded_fields"] == ["hits", "net_expectancy", "rate", "wilson_low"]
    assert b["baseline"]["worst_fold"]["fold_index"] == 0
    assert b["candidate"]["worst_fold"]["fold_index"] == 0
    assert b["delta"]["worst_fold"]["delta_rate"] == pytest.approx(-0.5)

    s = result["metrics"]["S"]
    assert s["delta"]["verdict"] == "improved"
    assert s["delta"]["degraded"] is False
    assert s["delta"]["improved"] is True

    assert result["folds"][0]["B"]["delta"]["degraded"] is True
    assert result["folds"][0]["B"]["delta"]["degraded_fields"] == [
        "avg_return",
        "hits",
        "rate",
        "wilson_low",
    ]
    assert result["folds"][0]["S"]["delta"]["degraded"] is False


def test_compare_reports_wave_mode_reports_pooled_net_expectancy_and_frequency():
    base_folds = [
        make_fold(0, FOLD_A, b=side_stats(7, 10, avg_return=0.004), s=side_stats(6, 10, avg_return=-0.003))
    ]
    cand_folds = [
        make_fold(0, FOLD_A, b=side_stats(7, 10, avg_return=0.006), s=side_stats(6, 10, avg_return=-0.001))
    ]
    baseline = make_report(
        base_folds,
        label_version=WAVE_LABEL,
        acceptance_mode="wave",
        tier=50,
    )
    candidate = make_report(
        cand_folds,
        label_version=WAVE_LABEL,
        acceptance_mode="wave",
        tier=50,
    )
    result = compare_reports(baseline, candidate, tier=50)
    assert result["comparable"] is True
    assert result["acceptance_mode"] == "wave"
    b = result["metrics"]["B"]
    assert b["baseline"]["net_expectancy"] == pytest.approx(0.004)
    assert b["candidate"]["net_expectancy"] == pytest.approx(0.006)
    assert b["delta"]["net_expectancy"] == pytest.approx(0.002)
    assert b["baseline"]["avg_return"] == pytest.approx(0.004)
    assert b["baseline"]["alerts_per_month"] == pytest.approx(10 * DAYS_PER_MONTH / 91)
    assert b["baseline"]["sample_sufficient"] is False
    assert b["baseline"]["passed"] is None
    assert b["baseline"]["worst_expectancy_fold"]["fold_index"] == 0
    assert b["baseline"]["worst_expectancy_fold"]["avg_return"] == pytest.approx(0.004)
    assert b["candidate"]["passed"] is None
    s = result["metrics"]["S"]
    assert s["baseline"]["net_expectancy"] == pytest.approx(-0.003)
    assert s["candidate"]["net_expectancy"] == pytest.approx(-0.001)
    assert s["delta"]["net_expectancy"] == pytest.approx(0.002)
    assert result["degraded"] is False
    assert "wave_acceptance_requires_sealed_holdout_and_is_not_judged_here" in result["limitations"]
    assert result["folds"][0]["B"]["delta"]["avg_return"] == pytest.approx(0.002)


def test_compare_reports_missing_side_data_is_null_and_not_success():
    base_folds = [
        make_fold(
            0,
            FOLD_A,
            b=side_stats(5, 10, avg_return=0.01),
            s=side_stats(4, 10, avg_return=0.002),
        )
    ]
    cand_folds = [
        make_fold(
            0,
            FOLD_A,
            b=side_stats(0, 0, avg_return=None, status="insufficient", reason="insufficient fit samples"),
            s=side_stats(6, 10, avg_return=0.003),
        )
    ]
    result = compare_reports(make_report(base_folds), make_report(cand_folds), tier=70)
    assert result["comparable"] is True
    b = result["metrics"]["B"]
    assert b["baseline"]["folds_evaluated"] == 0
    assert b["baseline"]["sample_count"] is None
    assert b["baseline"]["rate"] is None
    assert b["baseline"]["wilson_low"] is None
    assert b["candidate"]["sample_count"] is None
    assert b["delta"]["rate"] is None
    assert b["delta"]["degraded"] is None
    assert b["delta"]["verdict"] == "insufficient_data"
    assert result["coverage"]["paired_side_folds"] == {"B": 0, "S": 1}
    assert result["coverage"]["missing_side_data"]["B"]["only_baseline"][0]["fold_index"] == 0
    evidence_b = result["folds"][0]["B"]
    assert evidence_b["paired"] is False
    assert evidence_b["baseline"]["evaluated"] is True
    assert evidence_b["candidate"]["evaluated"] is False
    assert evidence_b["candidate"]["reason"] == "insufficient fit samples"
    assert evidence_b["delta"] is None
    assert "side_coverage_difference:B" in result["limitations"]
    assert "no_paired_side_folds:B" in result["limitations"]
    s = result["metrics"]["S"]
    assert s["baseline"]["rate"] == 0.4
    assert s["candidate"]["rate"] == 0.6
    assert s["delta"]["rate"] == pytest.approx(0.2)
    assert result["improved_sides"] == ["S"]


def test_compare_reports_zero_alert_folds_keep_null_rate_and_brier():
    folds_base = [make_fold(0, FOLD_A, b=side_stats(0, 0, avg_return=None), s=side_stats(0, 0, avg_return=None))]
    folds_cand = [make_fold(0, FOLD_A, b=side_stats(0, 0, avg_return=None), s=side_stats(0, 0, avg_return=None))]
    result = compare_reports(make_report(folds_base), make_report(folds_cand), tier=70)
    assert result["comparable"] is True
    for side in ("B", "S"):
        summary = result["metrics"][side]["baseline"]
        assert summary["folds_evaluated"] == 1
        assert summary["sample_count"] == 0
        assert summary["hits"] == 0
        assert summary["rate"] is None
        assert summary["wilson_low"] is None
        assert summary["wilson_high"] is None
        assert summary["brier"] is None
        assert summary["net_expectancy"] is None
        assert summary["alerts_per_month"] == 0.0
        assert summary["sample_sufficient"] is False
        assert summary["passed"] is False
        delta = result["metrics"][side]["delta"]
        assert delta["rate"] is None
        assert delta["brier"] is None
        assert delta["degraded"] is None
        assert delta["verdict"] == "insufficient_data"
    assert result["degraded"] is None
    assert result["degraded_sides"] == []


def test_compare_reports_pools_brier_by_fold_weights_and_degradation():
    base_folds = [
        make_fold(
            0,
            FOLD_A,
            b=side_stats(8, 10, avg_return=0.01, brier=0.20, brier_samples=10),
            s=side_stats(5, 10, avg_return=0.001),
        ),
        make_fold(
            1,
            FOLD_B,
            b=side_stats(8, 10, avg_return=0.01, brier=0.24, brier_samples=30),
            s=side_stats(5, 10, avg_return=0.001),
        ),
    ]
    cand_folds = [
        make_fold(
            0,
            FOLD_A,
            b=side_stats(8, 10, avg_return=0.01, brier=0.18, brier_samples=10),
            s=side_stats(5, 10, avg_return=0.001),
        ),
        make_fold(
            1,
            FOLD_B,
            b=side_stats(8, 10, avg_return=0.01, brier=0.22, brier_samples=30),
            s=side_stats(5, 10, avg_return=0.001),
        ),
    ]
    result = compare_reports(make_report(base_folds), make_report(cand_folds), tier=70)
    b = result["metrics"]["B"]
    assert b["baseline"]["brier"] == pytest.approx((0.20 * 10 + 0.24 * 30) / 40)
    assert b["candidate"]["brier"] == pytest.approx((0.18 * 10 + 0.22 * 30) / 40)
    assert b["baseline"]["brier_denominator"] == 40
    assert b["candidate"]["brier_denominator"] == 40
    assert b["baseline"]["brier_source"] == "fold_weighted"
    assert b["delta"]["brier"] == pytest.approx(-0.02)
    assert "brier" in b["delta"]["improved_fields"]
    assert result["metrics"]["S"]["baseline"]["brier"] is None
    assert "brier_unavailable:S" in result["limitations"]
    assert result["folds"][0]["B"]["baseline"]["brier"] == 0.20
    assert result["folds"][1]["B"]["candidate"]["brier"] == 0.22

    worse_cand = [
        dict(
            fold,
            sides={
                "B": {
                    **fold["sides"]["B"],
                    "brier": fold["sides"]["B"]["brier"] + 0.05,
                },
                "S": fold["sides"]["S"],
            },
        )
        for fold in cand_folds
    ]
    worse = compare_reports(make_report(base_folds), make_report(worse_cand), tier=70)
    assert worse["metrics"]["B"]["delta"]["brier"] == pytest.approx(0.03)
    assert worse["metrics"]["B"]["delta"]["degraded"] is True
    assert "brier" in worse["metrics"]["B"]["delta"]["degraded_fields"]


def test_compare_reports_uses_report_brier_only_when_coverage_matches():
    base_folds = [
        make_fold(
            0,
            FOLD_A,
            b=side_stats(8, 10, avg_return=0.01, labeled=12),
            s=side_stats(5, 10, avg_return=0.001, labeled=8),
        ),
        make_fold(
            1,
            FOLD_B,
            b=side_stats(8, 10, avg_return=0.01, labeled=9),
            s=side_stats(5, 10, avg_return=0.001, labeled=7),
        ),
    ]
    cand_folds = [
        make_fold(
            0,
            FOLD_A,
            b=side_stats(8, 10, avg_return=0.01, labeled=12),
            s=side_stats(5, 10, avg_return=0.001, labeled=8),
        ),
        make_fold(
            1,
            FOLD_B,
            b=side_stats(8, 10, avg_return=0.01, labeled=9),
            s=side_stats(5, 10, avg_return=0.001, labeled=7),
        ),
    ]
    base_rv = {"total_folds": 2, "brier": {"B": 0.25, "S": 0.30}}
    cand_rv = {"total_folds": 2, "brier": {"B": 0.20, "S": 0.30}}
    result = compare_reports(
        make_report(base_folds, rolling_validation=base_rv),
        make_report(cand_folds, rolling_validation=cand_rv),
        tier=70,
    )
    b = result["metrics"]["B"]
    assert b["baseline"]["brier"] == 0.25
    assert b["candidate"]["brier"] == 0.20
    assert b["baseline"]["brier_source"] == "rolling_validation_brier"
    assert b["baseline"]["brier_denominator"] == 21
    assert b["candidate"]["brier_denominator"] == 21
    assert b["delta"]["brier"] == pytest.approx(-0.05)
    assert result["metrics"]["S"]["delta"]["brier"] == pytest.approx(0.0)

    extra_cand = [dict(fold) for fold in cand_folds] + [make_fold(9, FOLD_C)]
    extra = compare_reports(
        make_report(base_folds, rolling_validation=base_rv),
        make_report(extra_cand, rolling_validation=cand_rv),
        tier=70,
    )
    assert extra["metrics"]["B"]["baseline"]["brier"] == 0.25
    assert extra["metrics"]["B"]["candidate"]["brier"] is None
    assert extra["metrics"]["B"]["delta"]["brier"] is None
    assert "brier_unavailable:B" in extra["limitations"]


def test_compare_reports_no_common_folds_lists_both_sides_without_delta():
    baseline = make_report([make_fold(0, FOLD_A, b=side_stats(5, 10, avg_return=0.01))])
    candidate = make_report([make_fold(0, FOLD_C, b=side_stats(7, 10, avg_return=0.02))])
    result = compare_reports(baseline, candidate, tier=70)
    assert result["comparable"] is False
    assert result["reason"] == "no_common_validation_folds"
    assert result["metrics"]["B"]["baseline"]["sample_count"] == 10
    assert result["metrics"]["B"]["baseline"]["hits"] == 5
    assert result["metrics"]["B"]["candidate"]["sample_count"] == 10
    assert result["metrics"]["B"]["candidate"]["hits"] == 7
    assert result["metrics"]["B"]["delta"] is None
    assert result["coverage"]["common_date_folds"] == 0
    assert result["degraded"] is None
    assert result["folds"] == []


def test_compare_reports_flags_metadata_mismatches_and_rejects_invalid_tier():
    report = make_report([make_fold(0, FOLD_A)])
    mutations = [
        ("symbol", "ETH", "symbol_mismatch"),
        ("snapshot_id", "snap_002", "snapshot_id_mismatch"),
        ("rules_version", "rules-v2", "rules_version_mismatch"),
        ("label_version", WAVE_LABEL, "label_version_mismatch"),
        ("acceptance_mode", "wave", "acceptance_mode_mismatch"),
        ("tier", 60, "tier_mismatch"),
    ]
    for key, value, code in mutations:
        candidate = make_report([make_fold(0, FOLD_A)])
        candidate[key] = value
        result = compare_reports(report, candidate, tier=70)
        assert result["comparable"] is False, key
        assert code in result["reason"], key
        assert result["reason_codes"] == [code], key
        assert result["metrics"]["B"] == {"baseline": None, "candidate": None, "delta": None}
        assert result["metrics"]["S"] == {"baseline": None, "candidate": None, "delta": None}
        assert result["folds"] == []
        assert result["degraded"] is None

    missing = make_report([make_fold(0, FOLD_A)])
    missing.pop("rules_version")
    result = compare_reports(report, missing, tier=70)
    assert result["comparable"] is False
    assert result["reason"] == "missing_rules_version"

    both_60 = compare_reports(
        make_report([make_fold(0, FOLD_A)], tier=60),
        make_report([make_fold(0, FOLD_A)], tier=60),
        tier=70,
    )
    assert both_60["comparable"] is False
    assert both_60["reason"] == "tier_mismatch"

    with pytest.raises(ValueError):
        compare_reports(report, report, tier=71)
    with pytest.raises(ValueError):
        compare_reports(report, report, tier=True)
    with pytest.raises(TypeError):
        compare_reports([], report, tier=70)


def test_compare_reports_handles_partial_overlap_and_duplicate_intervals_honestly():
    base_folds = [
        make_fold(0, FOLD_A, b=side_stats(5, 10, avg_return=0.01)),
        make_fold(
            1,
            ("2024-05-01T00:00:00+00:00", "2024-08-01T00:00:00+00:00"),
            b=side_stats(9, 10, avg_return=0.05),
        ),
    ]
    cand_folds = [
        make_fold(0, FOLD_A, b=side_stats(6, 10, avg_return=0.012)),
        make_fold(
            1,
            ("2024-06-01T00:00:00+00:00", "2024-09-01T00:00:00+00:00"),
            b=side_stats(9, 10, avg_return=0.05),
        ),
    ]
    result = compare_reports(make_report(base_folds), make_report(cand_folds), tier=70)
    assert result["comparable"] is True
    assert result["metrics"]["B"]["baseline"]["sample_count"] == 10
    assert result["metrics"]["B"]["baseline"]["hits"] == 5
    assert result["metrics"]["B"]["candidate"]["sample_count"] == 10
    assert result["metrics"]["B"]["candidate"]["hits"] == 6
    assert len(result["coverage"]["partial_overlaps"]) == 1
    assert result["coverage"]["partial_overlaps"][0]["baseline_fold_index"] == 1
    assert result["coverage"]["partial_overlaps"][0]["candidate_fold_index"] == 1
    assert len(result["coverage"]["unmatched_baseline_folds"]) == 1
    assert len(result["coverage"]["unmatched_candidate_folds"]) == 1
    assert "partial_overlap_folds_not_aggregated_without_raw_alert_data" in result["limitations"]

    dup_base = [
        make_fold(0, FOLD_A, b=side_stats(5, 10, avg_return=0.01)),
        make_fold(1, FOLD_A, b=side_stats(7, 10, avg_return=0.02)),
        make_fold(2, FOLD_B, b=side_stats(5, 10, avg_return=0.01)),
    ]
    dup_cand = [
        make_fold(0, FOLD_A, b=side_stats(6, 10, avg_return=0.012)),
        make_fold(1, FOLD_B, b=side_stats(4, 10, avg_return=0.008)),
    ]
    dup_result = compare_reports(make_report(dup_base), make_report(dup_cand), tier=70)
    assert dup_result["comparable"] is True
    assert dup_result["coverage"]["common_date_folds"] == 1
    assert len(dup_result["coverage"]["duplicate_baseline_intervals"]) == 1
    assert len(dup_result["coverage"]["duplicate_baseline_intervals"][0]) == 2
    assert dup_result["metrics"]["B"]["baseline"]["sample_count"] == 10
    assert dup_result["metrics"]["B"]["candidate"]["sample_count"] == 10
    assert "duplicate_fold_intervals_excluded_as_ambiguous" in dup_result["limitations"]


def test_config_changes_flattens_and_handles_add_remove_and_report_inputs():
    baseline = {
        "strategy": "Baseline",
        "xgb": {"B": {"max_depth": 4}, "S": {"max_depth": 4}},
        "windows": ["1y", "2y"],
        "search": {"seed": 42, "strategy_trials": 4},
    }
    candidate = {
        "strategy": "Baseline",
        "xgb": {"B": {"max_depth": 3}, "S": {"max_depth": 4.0}},
        "windows": ["1y", "2y", "full"],
        "search": {"seed": 42},
    }
    expected = [
        {"field": "search.strategy_trials", "before": 4, "after": None},
        {"field": "windows", "before": ["1y", "2y"], "after": ["1y", "2y", "full"]},
        {"field": "xgb.B.max_depth", "before": 4, "after": 3},
    ]
    assert config_changes(baseline, candidate) == expected
    assert config_changes({"config": baseline}, {"config": candidate}) == expected
    assert config_changes({}, {}) == []
    assert config_changes({"a": {"b": {}}}, {"a": {"b": {}}}) == []
    assert config_changes({"a": {"b": {}}}, {"a": {}}) == [
        {"field": "a", "before": None, "after": {}},
        {"field": "a.b", "before": {}, "after": None},
    ]


def test_compare_reports_changes_are_whitelisted_and_do_not_leak_paths():
    base_config = default_config()
    base_config["xgb"]["S"]["max_depth"] = 5
    base_config["log_path"] = "/home/agent/a.log"
    cand_config = default_config(max_depth_b=3)
    cand_config["log_path"] = "/home/agent/b.log"
    baseline = make_report([make_fold(0, FOLD_A)], config=base_config)
    candidate = make_report([make_fold(0, FOLD_A)], config=cand_config)
    result = compare_reports(baseline, candidate, tier=70)
    assert result["comparable"] is True
    assert result["changes"] == [
        {"field": "xgb.B.max_depth", "before": 4, "after": 3},
        {"field": "xgb.S.max_depth", "before": 5, "after": 4},
    ]
    assert "/home" not in json.dumps(result, ensure_ascii=False)


def test_project_report_redacts_feature_lists_and_keeps_optional_research_fields():
    config = {
        "schema_version": 1,
        "strategy": "Baseline",
        "features": {
            "czsc": False,
            "include": ["%ma_ratio"],
            "exclude": ["/home/agent/group.json", "momentum"],
            "groups": ["/home/agent/group.json", "momentum"],
        },
        "windows": ["1y"],
        "xgb": {"B": {"max_depth": 4}},
        "strategy_params": {"ma_period": 144},
        "params": {"ma_period": 144},
        "resources": {"threads": 1, "max_runtime_seconds": 100, "max_disk_bytes": 1000000},
    }
    fold = make_fold(0, FOLD_A)
    fold["sides"]["B"]["metrics"]["70"]["brier"] = 0.2
    fold["sides"]["B"]["metrics"]["70"]["brier_samples"] = 14
    fold["sides"]["B"]["metrics"]["70"]["dedup_alerts"] = 5
    report = make_report(
        [fold],
        tier="70",
        rolling_validation={
            "total_folds": 1,
            "metrics": rolling_metrics(5, 10, 4, 10),
            "window_comparison": {
                "1y": {"status": "eligible", "eligible_folds": 1},
                "/home/agent/secret": {"status": "eligible"},
            },
        },
        selection={"chosen_features": ["/tmp/secret.txt", "ret_1"], "chosen_use_czsc": True},
    )
    out = project_report(report, config)
    assert out["tier"] == 70
    assert out["config"]["features"] == {
        "czsc": False,
        "include": ["%ma_ratio"],
        "exclude": ["<path>", "momentum"],
        "groups": ["<path>", "momentum"],
    }
    assert out["config"]["strategy_params"] == {"ma_period": 144}
    assert out["config"]["resources"] == {
        "threads": 1,
        "max_runtime_seconds": 100,
        "max_disk_bytes": 1000000,
    }
    assert out["selection"]["chosen_features"] == ["<path>", "ret_1"]
    assert list(out["rolling_validation"]["window_comparison"]) == ["1y"]
    metric = out["folds"][0]["sides"]["B"]["metrics"]["70"]
    assert metric["brier"] == 0.2
    assert metric["brier_samples"] == 14
    assert metric["dedup_alerts"] == 5
    assert "/home" not in json.dumps(out)


def test_compare_reports_accepts_string_report_tier_and_integer_metric_keys():
    base = make_report([make_fold(0, FOLD_A, b=side_stats(5, 10, avg_return=0.01))])
    cand = make_report([make_fold(0, FOLD_A, b=side_stats(6, 10, avg_return=0.011))])
    base["tier"] = "70"
    for fold in cand["folds"]:
        fold["sides"]["B"]["metrics"] = {int(k): v for k, v in fold["sides"]["B"]["metrics"].items()}
    result = compare_reports(base, cand, tier=70)
    assert result["comparable"] is True
    assert result["metrics"]["B"]["baseline"]["hits"] == 5
    assert result["metrics"]["B"]["candidate"]["hits"] == 6
    assert result["metrics"]["B"]["delta"]["rate"] == pytest.approx(0.1)


def test_project_report_keeps_resolved_selection_and_czsc_summary_fields():
    config = {
        "schema_version": 1,
        "strategy": "Baseline",
        "features": {"czsc": True, "include": ["%ma"], "exclude": []},
        "windows": ["1y"],
        "strategy_params": {"ma_period": 144},
        "xgb": {"B": {"max_depth": 4, "learning_rate": {"min": 0.03, "max": 0.15, "step": None, "log": True}}},
        "search": {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}, "seed": 42},
        "resources": {"threads": 1, "max_runtime_seconds": 100, "max_disk_bytes": 1000000},
    }
    selection = {
        "chosen_use_czsc": True,
        "chosen_window": {"B": "1y", "S": "1y"},
        "best_params": {"ma_period": 144},
        "xgb_params": {"B": {"max_depth": 4}, "S": {"max_depth": 3}},
        "features": {"czsc": True, "include": ["%ma"], "exclude": ["/tmp/secret_feature"]},
        "feature_columns": ["%ma", "/home/agent/secret.feather"],
        "search": {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}, "seed": 42},
        "frozen": False,
        "rolling_metrics": rolling_metrics(5, 10, 4, 10),
        "seed": 42,
        "optuna_trials_requested": 0,
        "optuna_trials_completed": 0,
        "optuna_best_value": None,
    }
    rolling = {
        "total_folds": 1,
        "metrics": rolling_metrics(5, 10, 4, 10),
        "czsc_comparison": {
            "on": {
                "status": "evaluated",
                "use_czsc": True,
                "folds_evaluated": 1,
                "metrics": rolling_metrics(5, 10, 4, 10),
                "candidates": {"B": 10, "S": 8},
                "alerts_70": {"B": 5, "S": 4},
                "alerts_target": {"tier": 70, "B": 5, "S": 4},
                "calibration_brier": {"B": 0.2, "S": 0.3},
                "feature_count": 3,
                "hidden": "/tmp/x",
            }
        },
    }
    report = make_report([make_fold(0, FOLD_A)], config=config, selection=selection, rolling_validation=rolling)
    report["data_range"] = {
        "research_start": "2021-01-01T00:00:00+00:00",
        "research_end": "2024-12-31T00:00:00+00:00",
        "research_bars": 1000,
        "purge_hours": 24,
        "sealed_start": "2025-01-01T00:00:00+00:00",
        "sealed_bars": 35000,
    }
    out = project_report(report, config)
    assert out["config"]["features"] == {"czsc": True, "include": ["%ma"], "exclude": []}
    assert out["config"]["strategy_params"] == {"ma_period": 144}
    assert out["config"]["xgb"]["B"]["learning_rate"] == {"min": 0.03, "max": 0.15, "log": True}
    sel = out["selection"]
    assert sel["features"] == {"czsc": True, "include": ["%ma"], "exclude": ["<path>"]}
    assert sel["feature_columns"] == ["%ma", "<path>"]
    assert sel["search"]["xgb_trials"] == {"B": 0, "S": 0}
    assert sel["frozen"] is False
    assert sel["rolling_metrics"]["B"]["70"]["hits"] == 5
    on = out["rolling_validation"]["czsc_comparison"]["on"]
    assert on["candidates"] == {"B": 10, "S": 8}
    assert on["alerts_70"] == {"B": 5, "S": 4}
    assert on["alerts_target"] == {"tier": 70, "B": 5, "S": 4}
    assert on["calibration_brier"] == {"B": 0.2, "S": 0.3}
    assert on["feature_count"] == 3
    assert "hidden" not in on
    assert out["research_range"] == {
        "start": "2021-01-01T00:00:00+00:00",
        "end": "2024-12-31T00:00:00+00:00",
        "bars": 1000,
        "purge_hours": 24,
    }
    assert "sealed" not in json.dumps(out)
