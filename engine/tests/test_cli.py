"""End-to-end tests for the offline btc_select.cli (btc-select-ctl model ...)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from btc_select.cli import run_cli
from btc_select.runtime.candles import STEP
from test_training import _install_fast_mock_strategy, _make_structured_ohlcv


LEAKY_STRATEGY = '''
from freqtrade.strategy import IStrategy
import pandas as pd

class LeakyStrategy(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "15m"
    minimal_roi = {"0": 0.1}
    stoploss = -0.1

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["%-future_leak"] = dataframe["close"].shift(-4).fillna(dataframe["close"])
        dataframe["trend"] = "up"
        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["enter_long"] = (dataframe["%-future_leak"] > dataframe["close"]).astype(int)
        dataframe["enter_short"] = 0
        return dataframe
'''


def test_cli_strategies_and_validate(tmp_path):
    code, payload = run_cli(["strategies", "--json"])
    assert code == 0 and payload["ok"] is True
    assert "Macd4hDeepReversal" in payload["result"]["builtin_strategies"]

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "strategy": "Macd4hDeepReversal",
                "features": {"czsc": False},
                "windows": ["full"],
                "search": {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}, "seed": 42},
            }
        ),
        encoding="utf-8",
    )
    code, payload = run_cli(["validate", "--config", str(cfg_path), "--json"])
    assert code == 0 and payload["ok"] is True
    assert payload["result"]["strategy"] == "Macd4hDeepReversal"
    assert payload["result"]["resolved_config"]["windows"] == ["full"]


def test_cli_snapshot_isolates_sealed_holdout(tmp_path):
    source_dir = tmp_path / "desktop_data"
    futures_dir = source_dir / "data" / "futures"
    futures_dir.mkdir(parents=True)
    frame = _make_structured_ohlcv(days=500, start="2023-01-01")
    source_file = futures_dir / "BTC_USDT_USDT-15m-futures.feather"
    frame.to_feather(source_file)
    orig_bytes = source_file.read_bytes()

    snap_dir = tmp_path / "snap"
    code, payload = run_cli(
        [
            "snapshot",
            "--symbol",
            "BTC-USDT-SWAP",
            "--data-dir",
            str(source_dir),
            "--out",
            str(snap_dir),
            "--sealed-days",
            "365",
            "--json",
        ]
    )
    assert code == 0 and payload["ok"] is True
    res = payload["result"]
    assert res["symbol"] == "BTC"
    assert res["research_only"] is True
    assert res["rows"] == 135 * 96
    assert source_file.read_bytes() == orig_bytes
    sliced = pd.read_feather(Path(res["feather"]))
    assert (sliced["date"].iloc[-1] + STEP) <= pd.Timestamp(res["sealed_start_utc"])

    # Refuses overwrite without --force.
    code, err = run_cli(
        [
            "snapshot",
            "--symbol",
            "BTC",
            "--data-dir",
            str(source_dir),
            "--out",
            str(snap_dir),
            "--json",
        ]
    )
    assert code != 0 and err["ok"] is False and err["error"]["code"] == "conflict"


def test_cli_check_causality_passes_builtin_and_catches_lookahead(tmp_path):
    code, payload = run_cli(["check-causality", "--strategy", "Baseline", "--checks", "2", "--json"])
    assert code == 0 and payload["ok"] is True
    assert payload["result"]["passed"] is True
    assert payload["result"]["feature_count"] > 0

    leaky = tmp_path / "LeakyStrategy.py"
    leaky.write_text(LEAKY_STRATEGY, encoding="utf-8")
    code, payload = run_cli(
        ["check-causality", "--strategy", str(leaky), "--checks", "1", "--json"]
    )
    assert code != 0 and payload["ok"] is False
    assert payload["error"]["code"] == "causality_failed"
    assert any(m["column"] == "%-future_leak" for m in payload["error"]["details"]["mismatches"])


def test_cli_two_stage_train_export_and_verify(tmp_path, monkeypatch):
    _install_fast_mock_strategy(monkeypatch, sparse_s=False, czsc_helps=False)
    frame = _make_structured_ohlcv(days=1120, start="2022-01-01")
    full_feather = tmp_path / "BTC_USDT_USDT-15m-futures.feather"
    frame.to_feather(full_feather)

    snap_dir = tmp_path / "snap"
    code, snap_res = run_cli(
        [
            "snapshot",
            "--symbol",
            "BTC",
            "--data-dir",
            str(full_feather),
            "--out",
            str(snap_dir),
            "--sealed-days",
            "365",
            "--json",
        ]
    )
    assert code == 0 and snap_res["ok"] is True

    cfg_path = tmp_path / "train_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "strategy": "Baseline",
                "features": {"czsc": False},
                "windows": ["1y"],
                "history_days": 900,
                "search": {"strategy_trials": 0, "xgb_trials": {"B": 0, "S": 0}, "seed": 42},
            }
        ),
        encoding="utf-8",
    )

    stage1_dir = tmp_path / "stage1_out"
    code, s1 = run_cli(
        [
            "train",
            "--symbol",
            "BTC",
            "--input",
            str(snap_dir),
            "--output",
            str(stage1_dir),
            "--config",
            str(cfg_path),
            "--research-only",
            "--threads",
            "1",
            "--json",
        ]
    )
    assert code == 0 and s1["ok"] is True, s1
    assert s1["result"]["research_only"] is True
    assert Path(s1["result"]["report_path"]).is_file()

    stage2_dir = tmp_path / "stage2_out"
    pkg_path = tmp_path / "btc-baseline-v1.btcmodel.zip"
    code, s2 = run_cli(
        [
            "train",
            "--symbol",
            "BTC",
            "--input",
            str(full_feather),
            "--output",
            str(stage2_dir),
            "--config",
            str(cfg_path),
            "--version",
            "btc-baseline-v1",
            "--frozen-from",
            s1["result"]["report_path"],
            "--package",
            str(pkg_path),
            "--threads",
            "1",
            "--json",
        ]
    )
    assert code == 0 and s2["ok"] is True, s2
    assert s2["result"]["frozen_mode"] is True
    assert pkg_path.is_file()

    # Standalone export from trained dir also works cleanly.
    pkg2_path = tmp_path / "btc-baseline-v2.btcmodel.zip"
    code, exp = run_cli(
        [
            "export",
            "--model-dir",
            str(stage2_dir),
            "--out",
            str(pkg2_path),
            "--version",
            "btc-baseline-v2",
            "--json",
        ]
    )
    assert code == 0 and exp["ok"] is True, exp
    assert exp["result"]["version"] == "btc-baseline-v2"

    # Verify package integrity + replay CSV.
    replay_csv = tmp_path / "replay.csv"
    code, ver = run_cli(
        [
            "verify",
            "--package",
            str(pkg_path),
            "--input",
            str(snap_dir),
            "--tier",
            "55",
            "--replay-out",
            str(replay_csv),
            "--json",
        ]
    )
    assert code == 0 and ver["ok"] is True, ver
    assert ver["result"]["verified"] is True
    assert ver["result"]["version"] == "btc-baseline-v1"
    assert replay_csv.is_file()
    assert ver["result"]["replay"]["bars"] > 0
