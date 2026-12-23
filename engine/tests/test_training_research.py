"""Research/frozen training split and experiment configuration contract tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import btc_select.ml.training as training_mod
from btc_select.ml.experiment_config import (
    capabilities,
    resolve_config,
    validate_resources,
)
from btc_select.ml.training import DEFAULT_XGB_PARAMS, predict, train
from btc_select.ml.validation import split_research_and_sealed
from test_training import _install_fast_mock_strategy, _make_structured_ohlcv


def test_experiment_config_resolution_inheritance_and_validation():
    default = resolve_config({})
    assert default["schema_version"] == 1
    assert default["strategy"] == "Baseline"
    assert default["features"] == {"czsc": "auto", "include": None, "exclude": []}
    assert default["windows"] == ["1y", "2y", "3y", "full"]
    assert set(default["xgb"]["B"]) == set(DEFAULT_XGB_PARAMS)
    assert default["search"] == {
        "strategy_trials": 0,
        "xgb_trials": {"B": 0, "S": 0},
        "seed": 42,
    }
    assert default["resources"]["threads"] == 1
    # Canonical output is accepted back unchanged.
    assert resolve_config(default) == default

    raw = {
        "schema_version": 1,
        "features": {"czsc": False, "include": ["%rsi_15m"]},
        "windows": ["full", "1y"],
        "strategy_params": {"ema_fast": 12, "ema_slow": {"min": 32, "max": 64, "step": 8}},
        "xgb": {
            "B": {"max_depth": 2, "learning_rate": {"min": 0.04, "max": 0.08, "log": False}},
            "S": {"max_depth": 4},
        },
        "search": {"strategy_trials": 4, "xgb_trials": {"B": 3, "S": 2}, "seed": 7},
        "resources": {"threads": 2, "max_runtime_seconds": 900},
    }
    resolved = resolve_config(raw)
    assert resolved["windows"] == ["1y", "full"]
    assert resolved["features"]["include"] == ["%rsi_15m"]
    assert resolved["strategy_params"]["ema_fast"] == 12
    assert resolved["strategy_params"]["ema_slow"] == {"min": 32, "max": 64, "step": 8}
    assert resolved["xgb"]["B"]["max_depth"] == 2
    assert resolved["xgb"]["B"]["learning_rate"] == {
        "min": 0.04,
        "max": 0.08,
        "step": None,
        "log": False,
    }
    assert resolved["xgb"]["S"]["max_depth"] == 4
    assert resolved["search"]["seed"] == 7
    assert resolved["resources"]["threads"] == 2
    assert resolved["resources"]["max_runtime_seconds"] == 900
    assert resolve_config(resolved) == resolved

    # Omitted fields inherit the baseline; explicit fields override.
    variant = resolve_config(
        {
            "xgb": {"B": {"max_depth": {"min": 2, "max": 4, "step": 1}}},
            "search": {"xgb_trials": {"B": 5}},
            "resources": {"threads": 1},
        },
        baseline=resolved,
    )
    assert variant["features"] == resolved["features"]
    assert variant["windows"] == resolved["windows"]
    assert variant["strategy_params"] == resolved["strategy_params"]
    assert variant["xgb"]["B"]["max_depth"] == {"min": 2, "max": 4, "step": 1}
    assert variant["xgb"]["B"]["learning_rate"] == resolved["xgb"]["B"]["learning_rate"]
    assert variant["xgb"]["S"] == resolved["xgb"]["S"]
    assert variant["search"]["strategy_trials"] == 4
    assert variant["search"]["xgb_trials"] == {"B": 5, "S": 2}
    assert variant["resources"]["threads"] == 1
    assert variant["resources"]["max_runtime_seconds"] == 900

    assert validate_resources({"resources": {"threads": 3, "max_runtime_seconds": 60}}) == {
        "threads": 3,
        "max_runtime_seconds": 60,
        "max_disk_bytes": resolve_config({})["resources"]["max_disk_bytes"],
    }
    assert validate_resources({"threads": 1, "max_runtime_seconds": 5})["threads"] == 1

    caps = capabilities()
    assert caps["schema_version"] == 1
    assert set(caps["xgb"]["params"]) == set(DEFAULT_XGB_PARAMS)
    assert set(caps["windows"]["allowed"]) == {"1y", "2y", "3y", "full"}
    assert "Baseline" in caps["strategies"]
    assert caps["features"]["czsc"]["values"] == ["auto", True, False]
    assert caps["search"]["strategy_trials"]["default"] == 0
    json.dumps(caps, allow_nan=False)


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown_field": 1},
        {"schema_version": 2},
        {"schema_version": True},
        {"features": {"czsc": "yes"}},
        {"features": {"include": []}},
        {"features": {"include": ["%label_B"]}},
        {"features": {"include": ["not_prefixed"]}},
        {"features": {"include": ["%rsi_15m"], "exclude": ["%rsi_15m"]}},
        {"windows": []},
        {"windows": ["1y", "1y"]},
        {"windows": ["4y"]},
        {"strategy_params": {"ema_fast": 999}},
        {"strategy_params": {"ema_fast": {"min": 12, "max": 8}}},
        {"strategy_params": {"ema_fast": {"min": 1, "max": 8}}},
        {"strategy_params": {"ema_fast": True}},
        {"strategy_params": {"unknown_param": 1}},
        {"xgb": {"B": {"max_depth": 0}}},
        {"xgb": {"B": {"max_depth": 4.5}}},
        {"xgb": {"B": {"subsample": 1.5}}},
        {"xgb": {"B": {"n_estimators": {"min": 100, "max": 50}}}},
        {"xgb": {"B": {"learning_rate": {"min": 0, "max": 1}}}},
        {"xgb": {"B": {"max_depth": {"min": 2, "max": 4, "log": True}}}},
        {"xgb": {"B": {"max_depth": None}}},
        {"xgb": {"X": {"max_depth": 2}}},
        {"xgb": {"B": {"unknown_xgb": 1}}},
        {"search": {"strategy_trials": -1}},
        {"search": {"xgb_trials": {"B": -1}}},
        {"search": {"seed": -1}},
        {"search": {"seed": True}},
        {"resources": {"threads": 0}},
        {"resources": {"max_runtime_seconds": -5}},
        {"resources": {"unknown": 1}},
        {"resources": {"threads": 1.5}},
    ],
)
def test_experiment_config_rejects_invalid_inputs(raw):
    with pytest.raises(ValueError):
        resolve_config(raw)


def _research_setup(monkeypatch, days=920):
    _install_fast_mock_strategy(monkeypatch, sparse_s=False, czsc_helps=True)
    frame = _make_structured_ohlcv(days=days)
    split = split_research_and_sealed(frame)
    return frame, split


def test_research_only_never_touches_sealed_or_manifest(tmp_path: Path, monkeypatch):
    frame, split = _research_setup(monkeypatch)
    research = split["research"].reset_index(drop=True)
    boundary = split["sealed_start"]

    def _must_not_run(*args, **kwargs):
        raise AssertionError("research_only must not run final fit, sealed evaluation or splitting")

    monkeypatch.setattr(training_mod, "_fit_final_models", _must_not_run)
    monkeypatch.setattr(training_mod, "_evaluate_sealed_holdout", _must_not_run)
    monkeypatch.setattr(training_mod, "split_research_and_sealed", _must_not_run)

    def _before_sealed_must_not_run(*args, **kwargs):
        raise AssertionError("research_only must not call before_sealed")

    events: list[tuple[float, str]] = []
    out_dir = tmp_path / "research"
    report = train(
        research,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: events.append((p, m)),
        research_only=True,
        research_boundary=boundary,
        before_sealed=_before_sealed_must_not_run,
    )
    json.dumps(report, allow_nan=False)
    assert events[-1][0] == 1.0
    assert [p for p, _ in events] == sorted(p for p, _ in events)
    assert not (out_dir / "manifest.json").exists()
    assert not (out_dir / training_mod.CHECKPOINT_FILENAME).exists()
    assert "metrics" not in report
    assert report["mode"] == "research"
    assert report["research_only"] is True
    assert report["sealed_test"]["status"] == "not_evaluated"
    assert report["sealed_test"]["metrics"] is None
    assert pd.Timestamp(report["data_range"]["research_end"]) == research["date"].iloc[-1]
    assert report["data_range"]["sealed_bars"] == 0
    selection = report["selection"]
    for key in (
        "chosen_window",
        "chosen_use_czsc",
        "best_params",
        "xgb_params",
        "features",
        "feature_columns",
        "rolling_metrics",
    ):
        assert key in selection
    assert "B" in selection["rolling_metrics"] and "S" in selection["rolling_metrics"]
    assert selection["feature_columns"]
    assert report["rolling_validation"]["metrics"]
    assert report["folds"]
    assert report["rolling_validation"]["window_comparison"]["1y"]["status"] == "evaluated"
    assert report["rolling_validation"]["czsc_comparison"]["on"]["status"] == "evaluated"


def test_frozen_full_frame_skips_all_search_and_matches_prediction(tmp_path: Path, monkeypatch):
    frame, split = _research_setup(monkeypatch)
    research = split["research"].reset_index(drop=True)
    boundary = split["sealed_start"]

    research_dir = tmp_path / "research"
    research_report = train(
        research,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=research_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: None,
        research_only=True,
        research_boundary=boundary,
    )
    selection = research_report["selection"]

    def _must_not_run(*args, **kwargs):
        raise AssertionError("frozen selection must skip search/window/CZSC/XGB comparisons")

    monkeypatch.setattr(training_mod, "_run_optuna_strategy_search", _must_not_run)
    monkeypatch.setattr(training_mod, "_compare_windows", _must_not_run)
    monkeypatch.setattr(training_mod, "_compare_czsc", _must_not_run)
    monkeypatch.setattr(training_mod, "_refine_xgb_per_side", _must_not_run)

    out_dir = tmp_path / "frozen_full"
    report = train(
        frame,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: None,
        frozen_selection=selection,
    )
    json.dumps(report, allow_nan=False)
    assert (out_dir / "manifest.json").is_file()
    assert report["mode"] == "frozen"
    assert report["frozen"] is True
    assert report["selection"]["frozen"] is True
    assert report["sealed_test"]["status"] == "evaluated"
    assert report["selection"]["chosen_window"] == selection["chosen_window"]
    assert report["selection"]["chosen_use_czsc"] == selection["chosen_use_czsc"]
    assert report["selection"]["best_params"] == selection["best_params"]
    assert report["feature_columns"] == selection["feature_columns"]
    assert report["rolling_validation"]["window_comparison"]["1y"]["status"] == "skipped"
    assert report["rolling_validation"]["czsc_comparison"]["on"]["status"] == "skipped"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["frozen"] is True
    assert manifest["config"]["search"] == research_report["config"]["search"]
    assert manifest["feature_columns"] == selection["feature_columns"]
    assert manifest["features"]["columns"] == selection["feature_columns"]
    assert manifest["features"]["czsc"] == selection["chosen_use_czsc"]
    assert manifest["sides"]["B"]["features"] == selection["feature_columns"]

    scored = predict(frame.tail(1500).reset_index(drop=True), "BTC/USDT:USDT", "Baseline", out_dir)
    assert scored.loc[scored["enter_long"].eq(1), "prob_B"].between(0.0, 1.0).all()
    assert scored.loc[scored["enter_short"].eq(1), "prob_S"].between(0.0, 1.0).all()


def test_frozen_deferred_before_sealed_receives_models_and_matches_full(tmp_path: Path, monkeypatch):
    frame, split = _research_setup(monkeypatch)
    research = split["research"].reset_index(drop=True)
    boundary = split["sealed_start"]

    research_report = train(
        research,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=tmp_path / "research",
        trials=1,
        threads=1,
        progress=lambda p, m: None,
        research_only=True,
        research_boundary=boundary,
    )
    selection = research_report["selection"]

    out_dir = tmp_path / "deferred"
    calls = {"count": 0}

    def before_sealed():
        calls["count"] += 1
        # Final calibrated models are already on disk before sealed data is returned.
        assert (out_dir / "side_B" / "inference.json").is_file()
        assert (out_dir / "side_S" / "inference.json").is_file()
        assert not (out_dir / "manifest.json").exists()
        return frame

    report = train(
        research,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: None,
        frozen_selection=selection,
        research_boundary=boundary,
        before_sealed=before_sealed,
    )
    assert calls["count"] == 1
    assert report["frozen"] is True
    assert report["sealed_test"]["status"] == "evaluated"
    assert report["data_range"]["total_bars"] == len(frame)
    assert report["data_range"]["sealed_bars"] == len(split["sealed"])
    assert pd.Timestamp(report["data_range"]["end"]) == frame["date"].iloc[-1]
    assert (out_dir / "manifest.json").is_file()

    full_dir = tmp_path / "full_frozen"
    full_report = train(
        frame,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=full_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: None,
        frozen_selection=selection,
    )
    assert report["metrics"] == full_report["metrics"]
    assert report["data_range"] == full_report["data_range"]
    assert report["selection"] == full_report["selection"]

    deferred_scored = predict(frame.tail(1200).reset_index(drop=True), "BTC/USDT:USDT", "Baseline", out_dir)
    full_scored = predict(frame.tail(1200).reset_index(drop=True), "BTC/USDT:USDT", "Baseline", full_dir)
    assert deferred_scored["prob_B"].fillna(-1).equals(full_scored["prob_B"].fillna(-1))
    assert deferred_scored["prob_S"].fillna(-1).equals(full_scored["prob_S"].fillna(-1))


def test_config_features_windows_and_fixed_params_take_effect(tmp_path: Path, monkeypatch):
    frame, _ = _research_setup(monkeypatch)
    real_analyze = training_mod.analyze
    analyze_calls: list[tuple[bool, dict | None, list[str]]] = []

    def tracking_analyze(frame_arg, symbol_arg, strategy_arg, *, use_czsc=True, params=None):
        out = real_analyze(
            frame_arg, symbol_arg, strategy_arg, use_czsc=use_czsc, params=params
        )
        analyze_calls.append(
            (
                bool(use_czsc),
                dict(params) if isinstance(params, dict) else None,
                [c for c in out.columns if isinstance(c, str) and c.startswith("%")],
            )
        )
        return out

    monkeypatch.setattr(training_mod, "analyze", tracking_analyze)
    raw_config = {
        "schema_version": 1,
        "strategy": "Baseline",
        "features": {
            "czsc": True,
            "include": ["%body_norm", "%vol_ratio"],
            "exclude": [],
        },
        "windows": ["1y"],
        "strategy_params": {"vol_gate": 150, "body_scale": 2},
        "search": {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}, "seed": 11},
        "resources": {"threads": 1, "max_runtime_seconds": 60},
    }
    out_dir = tmp_path / "configured"
    report = train(
        frame,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: None,
        config=raw_config,
    )
    json.dumps(report, allow_nan=False)
    expected_features = ["%body_norm", "%vol_ratio"]
    assert set(report["rolling_validation"]["window_comparison"]) == {"1y"}
    assert report["selection"]["chosen_window"] == {"B": "1y", "S": "1y"}
    assert report["selection"]["feature_columns"] == expected_features
    assert report["selection"]["features"]["czsc"] is True
    assert report["selection"]["features"]["include"] == expected_features
    assert report["sides"]["B"]["features"] == expected_features
    assert report["selection"]["best_params"] == {"body_scale": 2, "vol_gate": 150}
    assert report["selection"]["seed"] == 11
    assert analyze_calls
    assert all(use_czsc is True for use_czsc, _, _ in analyze_calls)
    assert all(
        params is not None
        and params.get("vol_gate") == 150
        and params.get("body_scale") == 2
        for _, params, _ in analyze_calls
        if params is not None
    )
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["features"]["include"] == expected_features
    assert manifest["features"]["czsc"] is True
    assert manifest["features"]["columns"] == expected_features
    assert manifest["feature_columns"] == expected_features
    inference = json.loads(
        (out_dir / "side_B" / "inference.json").read_text(encoding="utf-8")
    )
    assert inference["feature_cols"] == expected_features


def test_fixed_xgb_values_survive_refinement_and_budget_is_exact(tmp_path: Path, monkeypatch):
    frame, _ = _research_setup(monkeypatch)
    real_evaluate = training_mod._evaluate_rolling_side_on_folds
    seen_xgb: dict[str, list[dict]] = {"B": [], "S": []}

    def tracking_evaluate(analyzed_research, folds, **kwargs):
        side = kwargs.get("side")
        if side in seen_xgb:
            seen_xgb[side].append(dict(kwargs["xgb_params"]))
        return real_evaluate(analyzed_research, folds, **kwargs)

    monkeypatch.setattr(training_mod, "_evaluate_rolling_side_on_folds", tracking_evaluate)
    raw_config = {
        "schema_version": 1,
        "strategy": "Baseline",
        "features": {"czsc": True},
        "windows": ["1y"],
        "strategy_params": {"vol_gate": 150, "body_scale": 2},
        "xgb": {
            "B": {"max_depth": 2, "learning_rate": {"min": 0.04, "max": 0.08}},
            "S": {"max_depth": 3},
        },
        "search": {
            "strategy_trials": 0,
            "xgb_trials": {"B": 2, "S": 0},
            "seed": 5,
        },
        "resources": {"threads": 1, "max_runtime_seconds": 60},
    }
    out_dir = tmp_path / "xgb_fixed"
    report = train(
        frame,
        symbol="BTC/USDT:USDT",
        strategy="Baseline",
        output=out_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: None,
        config=raw_config,
    )
    assert report["selection"]["xgb_params"]["B"]["max_depth"] == 2
    assert 0.04 <= report["selection"]["xgb_params"]["B"]["learning_rate"] <= 0.08
    assert report["selection"]["xgb_params"]["S"]["max_depth"] == 3
    assert seen_xgb["B"] and all(params["max_depth"] == 2 for params in seen_xgb["B"])
    assert seen_xgb["S"] and all(params["max_depth"] == 3 for params in seen_xgb["S"])
    assert report["selection"]["seed"] == 5
    assert training_mod._build_xgb_training_params(
        1, DEFAULT_XGB_PARAMS, seed=5
    )["random_state"] == 5

    import optuna

    storage = training_mod._open_optuna_storage(out_dir)
    try:
        study = optuna.load_study(study_name="xgb_refine_B", storage=storage)
        complete = [
            t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
        ]
        assert len(complete) == 2
    finally:
        training_mod._dispose_optuna_storage(storage)


def test_research_report_selection_is_stable_and_has_joint_acceptance_data(tmp_path: Path, monkeypatch):
    frame, split = _research_setup(monkeypatch)
    research = split["research"].reset_index(drop=True)
    boundary = split["sealed_start"]
    reports = []
    for idx in range(2):
        reports.append(
            train(
                research,
                symbol="BTC/USDT:USDT",
                strategy="Baseline",
                output=tmp_path / f"research_{idx}",
                trials=1,
                threads=1,
                progress=lambda p, m: None,
                research_only=True,
                research_boundary=boundary,
            )
        )
    assert reports[0]["selection"] == reports[1]["selection"]
    assert reports[0]["rolling_validation"]["metrics"] == reports[1]["rolling_validation"]["metrics"]
    assert reports[0]["folds"] == reports[1]["folds"]
    for side in ("B", "S"):
        for tier in ("50", "60", "70"):
            assert tier in reports[0]["selection"]["rolling_metrics"][side]


def test_research_resuming_failed_trial_respects_total_attempts(tmp_path, monkeypatch):
    import optuna
    _, split = _research_setup(monkeypatch)
    output = tmp_path / "budget"
    output.mkdir()
    storage = training_mod._open_optuna_storage(output)
    try:
        study = optuna.create_study(study_name="strategy_search", storage=storage, direction="maximize")
        study.ask()
    finally:
        training_mod._dispose_optuna_storage(storage)
    report = train(
        split["research"], "BTC", "Baseline", output, 0, 1, lambda *_: None,
        config={"windows": ["full"], "features": {"czsc": False},
                "search": {"strategy_trials": 1}},
        research_only=True, research_boundary=split["sealed_start"],
    )
    from btc_select.research.jobs import trial_count
    assert trial_count(output) == 1
    assert report["selection"]["optuna_trials_completed"] == 0
    assert report["selection"]["chosen_window"] == {"B": "full", "S": "full"}
