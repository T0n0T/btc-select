"""Tests for parameterized label/exit configs, feature whitelist/auto-ablation, Optuna early-stop, and IPC."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pandas as pd
import pytest

from btc_select.app import Desktop
from btc_select.ml.experiment_config import (
    WAVE_DEFAULT_XGB_PARAMS,
    WAVE_XGB_SEARCH_RANGES,
    capabilities,
    resolve_config,
)
from btc_select.ml.portable_model import PortableClassifier
from btc_select.runtime.replay import close_times, replay
from btc_select.ml.signals import (
    LABEL_VERSION,
    TIERS,
    WAVE_LABEL_VERSION,
    metric,
    normalize_label_config,
    resolve_label_spec,
    with_labels,
)
from btc_select.runtime.store import Store
from btc_select.strategies.loader import strategy_meta
from btc_select.ml.training import build_desktop_training_config, predict, train
from test_training import _install_fast_mock_strategy, _make_structured_ohlcv


def test_label_config_normalization_and_canonical_versions():
    std = resolve_label_spec(LABEL_VERSION)
    assert std["label_version"] == LABEL_VERSION
    assert std["purge_hours"] == 24
    assert std["fee"] == pytest.approx(0.001)

    wave = resolve_label_spec(WAVE_LABEL_VERSION)
    assert wave["label_version"] == WAVE_LABEL_VERSION
    assert wave["purge_hours"] == 72
    assert wave["tp_atr"] == 2.5
    assert wave["sl_atr"] == 2.0

    custom = resolve_label_spec(
        LABEL_VERSION,
        {
            "kind": "atr_barrier",
            "tp_atr": 3.0,
            "sl_atr": 1.5,
            "horizon_hours": 96,
            "fee_bps": 10.0,
            "slippage_bps": 2.0,
        },
    )
    assert custom["acceptance_mode"] == "wave"
    assert custom["horizon_bars"] == 384
    assert custom["purge_hours"] == 96
    assert custom["fee"] == pytest.approx(0.0014)
    assert custom["label_version"] == "atr-tp30-sl15-96h-c14bps-v1"
    assert custom["label_config"] == {
        "kind": "atr_barrier",
        "tp_atr": 3.0,
        "sl_atr": 1.5,
        "horizon_hours": 96,
        "fee_bps": 10.0,
        "slippage_bps": 2.0,
    }

    with pytest.raises(ValueError):
        normalize_label_config({"kind": "six_4h", "tp_atr": 2.0})
    with pytest.raises(ValueError):
        normalize_label_config({"kind": "atr_barrier", "tp_atr": 0.1})
    with pytest.raises(ValueError):
        normalize_label_config({"kind": "atr_barrier", "horizon_hours": 500})
    with pytest.raises(ValueError):
        normalize_label_config({"kind": "atr_barrier", "unknown": 1})


def test_custom_atr_barrier_label_and_replay_settlement(tmp_path, monkeypatch):
    bars = 120
    dates = pd.date_range("2026-01-01", periods=bars, freq="15min", tz="UTC")
    df = pd.DataFrame(
        {
            "date": dates,
            "open": 100.0,
            "high": 100.2,
            "low": 99.8,
            "close": 100.0,
            "volume": 10.0,
            "atr_4h": 1.0,
            "enter_long": 0,
            "enter_short": 0,
        }
    )
    df.loc[0, "enter_long"] = 1
    # Bar 2 hits +3.0 ATR TP (price 103.0), while 2.5 ATR would also hit; bar 1 stays flat.
    df.loc[2, "high"] = 103.1
    df.loc[2, "close"] = 102.8

    custom_cfg = {
        "kind": "atr_barrier",
        "tp_atr": 3.0,
        "sl_atr": 1.5,
        "horizon_hours": 12,
        "fee_bps": 10.0,
        "slippage_bps": 5.0,
    }
    labeled = with_labels(df, label_config=custom_cfg)
    assert labeled.loc[0, "label_B"] == 1.0
    # Gross = +3.0% - (10 + 2*5) bps = +2.8%
    assert labeled.loc[0, "ret_B"] == pytest.approx(0.03 - 0.002)

    # Intrabar tie: if both TP and SL are touched in the same 15m bar, SL wins conservatively.
    df_tie = df.copy()
    df_tie.loc[2, "low"] = 98.4
    labeled_tie = with_labels(df_tie, label_config=custom_cfg)
    assert labeled_tie.loc[0, "label_B"] == 0.0
    assert labeled_tie.loc[0, "ret_B"] == pytest.approx(-0.015 - 0.002)

    # Replay settles pending alerts using the model report's persisted custom label_config.
    store = Store(tmp_path)
    ts = close_times(df).tolist()
    spec = resolve_label_spec(LABEL_VERSION, custom_cfg)
    report_payload = {
        "label_version": spec["label_version"],
        "label_config": custom_cfg,
        "acceptance_mode": "wave",
        "metrics": {
            side: {str(t): metric(21 if side == "B" else 0, 30, t) for t in TIERS}
            for side in ("B", "S")
        },
    }
    store.add_model("BTC", "Baseline", "v-custom", ts[0] - 1, report_payload)
    store.activate("BTC", "v-custom", ts[0] - 1)

    def mock_predict(frame, symbol, strategy, path):
        out = frame.assign(
            trend="down",
            enter_long=0,
            enter_short=0,
            prob_B=np.nan,
            prob_S=np.nan,
            atr_4h=1.0,
        )
        out.loc[0, "enter_long"] = 1
        out.loc[0, "prob_B"] = 0.90
        return out

    monkeypatch.setattr("btc_select.ml.training.predict", mock_predict)
    raw_df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    res1 = replay(
        raw_df,
        "BTC",
        tmp_path,
        store.timeline("BTC"),
        store.thresholds(),
        store.cursor("BTC"),
        store.pending("BTC"),
        ts[5],
        True,
    )
    store.commit_bars("BTC", *res1)
    assert len(store.pending("BTC")) == 1

    # After horizon_hours=12 (48 bars), replay must settle the custom ATR barrier signal as hit.
    res2 = replay(
        raw_df,
        "BTC",
        tmp_path,
        store.timeline("BTC"),
        store.thresholds(),
        store.cursor("BTC"),
        store.pending("BTC"),
        ts[60],
        True,
    )
    store.commit_bars("BTC", *res2)
    assert len(store.pending("BTC")) == 0
    assert store.signal_page()["items"][0]["result"] == "hit"
    store.db.close()


def test_experiment_config_ablation_and_label_inheritance():
    base = resolve_config({})
    assert base["features"] == {"czsc": "auto", "include": None, "exclude": []}
    assert "label" not in base

    with_opts = resolve_config(
        {
            "label": {
                "kind": "atr_barrier",
                "tp_atr": 3.0,
                "sl_atr": 1.5,
                "horizon_hours": 48,
                "fee_bps": 10.0,
                "slippage_bps": 2.0,
            },
            "features": {"czsc": "auto", "ablation": "auto"},
        }
    )
    assert with_opts["features"]["ablation"] == "auto"
    assert with_opts["label"]["tp_atr"] == 3.0
    assert with_opts["xgb"]["B"] == WAVE_DEFAULT_XGB_PARAMS
    assert resolve_config(with_opts) == with_opts

    # Turning ablation off overrides inherited auto ablation cleanly.
    off_variant = resolve_config({"features": {"ablation": "off"}}, baseline=with_opts)
    assert "ablation" not in off_variant["features"]
    assert off_variant["label"] == with_opts["label"]

    # Desktop helper builds wave-regularized search ranges when ATR barrier is selected.
    desktop_cfg = build_desktop_training_config(
        "Baseline",
        trials=10,
        threads=2,
        history_days=1095,
        options={
            "label": {"kind": "atr_barrier", "tp_atr": 2.5, "sl_atr": 1.5, "horizon_hours": 72},
            "features": {"czsc": "auto", "ablation": "auto"},
        },
    )
    assert desktop_cfg["xgb"]["B"] == WAVE_XGB_SEARCH_RANGES
    assert desktop_cfg["features"]["ablation"] == "auto"
    assert desktop_cfg["label"]["sl_atr"] == 1.5

    exact_cfg = build_desktop_training_config(
        "Macd4hDeepReversal",
        trials=1,
        threads=4,
        history_days="full",
        options={
            "features": {"czsc": False},
            "windows": ["2y"],
            "search": {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}, "seed": 42},
            "strategy_params": {"dea_rank_max_pct": 25},
        },
    )
    assert exact_cfg["windows"] == ["2y"]
    assert exact_cfg["search"] == {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}, "seed": 42}
    assert exact_cfg["strategy_params"]["dea_rank_max_pct"] == 25

    caps = capabilities()
    assert caps["features"]["ablation"]["values"] == ["off", "auto"]
    assert "atr_barrier" in caps["label"]["kinds"]


def test_feature_whitelist_and_auto_ablation_end_to_end(tmp_path, monkeypatch):
    frame = _make_structured_ohlcv(days=920)
    _install_fast_mock_strategy(monkeypatch, sparse_s=False, czsc_helps=False)

    # 1. Explicit non-CZSC whitelist infers use_czsc=False and skips CZSC comparison.
    wl_dir = tmp_path / "whitelist_run"
    wl_cfg = {
        "schema_version": 1,
        "strategy": "Baseline",
        "history_days": "full",
        "label": {
            "kind": "atr_barrier",
            "tp_atr": 2.5,
            "sl_atr": 1.5,
            "horizon_hours": 48,
            "fee_bps": 10.0,
            "slippage_bps": 2.0,
        },
        "features": {
            "czsc": "auto",
            "include": ["%vol_ratio", "%body_norm", "%phase_cos"],
        },
        "windows": ["1y"],
        "strategy_params": {"vol_gate": 200, "body_scale": 2},
        "search": {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}, "seed": 42},
        "resources": {"threads": 1},
    }
    wl_report = train(
        frame,
        "BTC",
        "Baseline",
        wl_dir,
        trials=0,
        threads=1,
        progress=lambda *a: None,
        config=wl_cfg,
    )
    assert wl_report["use_czsc"] is False
    assert wl_report["feature_columns"] == ["%vol_ratio", "%body_norm", "%phase_cos"]
    assert wl_report["label_config"]["horizon_hours"] == 48
    assert wl_report["label_config"]["slippage_bps"] == 2.0
    assert wl_report["acceptance_mode"] == "wave"
    assert wl_report["data_range"]["purge_hours"] == 48
    assert PortableClassifier(wl_dir / "side_B").feature_cols == [
        "%vol_ratio",
        "%body_norm",
        "%phase_cos",
    ]
    scored = predict(frame.tail(400).reset_index(drop=True), "BTC", "Baseline", wl_dir)
    assert "prob_B" in scored.columns

    # 2. Auto feature ablation evaluates multiple subsets and selects one deterministically.
    abl_dir = tmp_path / "ablation_run"
    abl_cfg = {
        "schema_version": 1,
        "strategy": "Baseline",
        "history_days": "full",
        "features": {"czsc": "auto", "ablation": "auto"},
        "windows": ["1y"],
        "strategy_params": {"vol_gate": 200, "body_scale": 2},
        "search": {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}, "seed": 42},
        "resources": {"threads": 1},
    }
    abl_report = train(
        frame,
        "BTC",
        "Baseline",
        abl_dir,
        trials=0,
        threads=1,
        progress=lambda *a: None,
        config=abl_cfg,
        research_only=True,
    )
    ablation = abl_report["rolling_validation"].get("feature_ablation")
    assert isinstance(ablation, dict) and len(ablation) >= 2
    selected_entries = [item for item in ablation.values() if item.get("selected")]
    assert len(selected_entries) == 1
    assert abl_report["feature_columns"] == selected_entries[0]["features"]
    assert abl_report["selection"]["feature_columns"] == selected_entries[0]["features"]

    # Frozen fit honors ablated feature_columns without re-running ablation.
    frozen_dir = tmp_path / "ablation_frozen"
    frozen_report = train(
        frame,
        "BTC",
        "Baseline",
        frozen_dir,
        trials=0,
        threads=1,
        progress=lambda *a: None,
        config=abl_cfg,
        frozen_selection=abl_report["selection"],
    )
    assert frozen_report["feature_columns"] == abl_report["feature_columns"]
    assert PortableClassifier(frozen_dir / "side_B").feature_cols == abl_report["feature_columns"]


def test_optuna_automated_early_stop_on_space_exhaustion(tmp_path, monkeypatch):
    frame = _make_structured_ohlcv(days=920)
    _install_fast_mock_strategy(monkeypatch, sparse_s=False, czsc_helps=False)

    # Space has only 2 discrete combos (body_scale in {1, 2}), while budget requests 15 trials.
    cfg = {
        "schema_version": 1,
        "strategy": "Baseline",
        "history_days": "full",
        "features": {"czsc": False},
        "windows": ["1y"],
        "strategy_params": {"vol_gate": 200, "body_scale": {"min": 1, "max": 2, "step": 1}},
        "search": {"strategy_trials": 15, "xgb_trials": {"B": 0, "S": 0}, "seed": 42},
        "resources": {"threads": 1},
    }
    report = train(
        frame,
        "BTC",
        "Baseline",
        tmp_path / "early_stop",
        trials=15,
        threads=1,
        progress=lambda *a: None,
        config=cfg,
        research_only=True,
    )
    assert report["selection"]["optuna_trials_requested"] == 15
    assert report["selection"]["optuna_trials_completed"] <= 2


@pytest.mark.asyncio
async def test_desktop_strategy_meta_and_train_with_options(tmp_path):
    meta = strategy_meta("Macd4hDeepReversal")
    assert meta["strategy"] == "Macd4hDeepReversal"
    assert meta["acceptance_mode"] == "wave"
    assert meta["label_config"]["kind"] == "atr_barrier"
    assert any(item["is_czsc"] for item in meta["features"])
    assert any(not item["is_czsc"] for item in meta["features"])

    app = Desktop(tmp_path)
    try:
        ipc_meta = await app.handle("strategy_meta", {"strategy": "Macd4hDeepReversal"})
        assert ipc_meta["label_version"] == WAVE_LABEL_VERSION
        assert len(ipc_meta["features"]) == len(meta["features"])

        df = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=120, tz="UTC", freq="15min"),
                "open": 100.0,
                "close": 100.0,
                "high": 105.0,
                "low": 99.0,
                "volume": 1.0,
            }
        )
        path = app.history._feather_path("BTC")
        path.parent.mkdir(parents=True)
        df.to_feather(path)
        app.data["BTC"] = {"count": 120, "status": "synced", "progress": 100, "gaps": 0}

        await app.handle(
            "train",
            {
                "symbol": "BTC",
                "strategy": "Baseline",
                "trials": 1,
                "threads": 1,
                "history_days": "full",
                "options": {
                    "label": {
                        "kind": "atr_barrier",
                        "tp_atr": 3.0,
                        "sl_atr": 1.5,
                        "horizon_hours": 48,
                        "fee_bps": 10.0,
                        "slippage_bps": 2.0,
                    },
                    "features": {"czsc": "auto", "ablation": "auto"},
                },
            },
        )
        async with asyncio.timeout(20):
            while app.jobs.state.get("train:BTC", {}).get("status") not in ("done", "error"):
                await asyncio.sleep(0.05)
        job = app.jobs.state["train:BTC"]
        assert job["status"] == "done"
        report = json.loads((tmp_path / "models" / job["version"] / "report.json").read_text())
        assert report["label_config"]["tp_atr"] == 3.0
        assert report["label_config"]["slippage_bps"] == 2.0
        assert report["config"]["features"]["ablation"] == "auto"
    finally:
        await app.close()
