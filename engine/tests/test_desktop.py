"""The UI, worker, SQLite timeline and replay share these contracts."""

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from btc_select.app import Desktop
from btc_select.replay import close_times, replay
from btc_select.signals import TIERS, metric
from btc_select.store import Store


def history(bars=120):
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=bars, tz="UTC", freq="15min"),
            "open": 100.0,
            "close": 100.0,
            "high": 105.0,
            "low": 99.0,
            "volume": 1.0,
        }
    )


def report():
    return {
        "metrics": {
            side: {str(t): metric(21 if side == "B" else 0, 30, t) for t in TIERS} for side in ["B", "S"]
        }
    }


def test_replay_activation_thresholds_and_frozen_outcomes(tmp_path, monkeypatch):
    store = Store(tmp_path)
    df = history()
    ts = close_times(df).tolist()
    for i in range(16, 97, 16):
        df.loc[i + 1, "close"] = 103.0
    models = ["v1", "v2"]
    for version in models:
        store.add_model("BTC", "Baseline", version, ts[0] - 1, report())
    store.activate("BTC", "v1", ts[0] - 1)
    assert next(m for m in store.models(ts[0] - 1) if m["version"] == "v1")["pending"]
    assert next(m for m in store.models(ts[0]) if m["version"] == "v1")["active"]
    store.activate("BTC", "v2", ts[1])
    store.schedule_threshold(ts[4], 80)
    with pytest.raises(ValueError):
        store.activate("BTC", "v1", ts[5])
    store.schedule_threshold(ts[6], 70)
    calls = []

    def score(frame, symbol, strategy, path):
        calls.append((path.name, len(frame)))
        result = frame.assign(
            trend="down",
            enter_long=1,
            enter_short=1,
            prob_B=0.99,
            prob_S=0.98,
            atr_4h=4.0 if path.name == "v1" else 10.0,
        )
        result.loc[0, "prob_B"] = 0.65
        result.loc[result.index.isin([4, 9]), "trend"] = "up"
        result.loc[result.index >= 10, "trend"] = "flat"
        return result

    monkeypatch.setattr("btc_select.training.predict", score)

    def advance(index):
        result = replay(
            df,
            "BTC",
            tmp_path,
            store.timeline("BTC"),
            store.thresholds(),
            store.cursor("BTC"),
            store.pending("BTC"),
            ts[index],
            True,
        )
        store.commit_bars("BTC", *result)

    advance(8)
    assert calls == [("v1", 2), ("v2", 9)]
    assert [r["time"] for r in store.signal_page()["items"]] == [ts[7], ts[1]]
    assert all(s["offline"] for s in store.signal_page()["items"])
    assert store.cursor("BTC")["sent"]
    advance(8)
    assert len(calls) == 2
    store.db.close()
    store = Store(tmp_path)
    advance(96)
    assert len(store.pending("BTC")) == 2
    advance(97)
    assert store.signal_page()["items"][1]["result"] == "hit"
    advance(119)
    assert store.signal_page()["items"][0]["result"] == "miss"
    assert len(store.signal_page()["items"]) == 2
    store.db.close()


@pytest.mark.asyncio
async def test_watchlist_retains_cache_and_offline_quote(tmp_path):
    app = Desktop(tmp_path)
    app.set_markets(["BTC", "ETH", "SOL"])
    with pytest.raises(ValueError):
        await app.handle("add", dict(symbol="SOL", capacity=2))
    await app.handle("add", dict(symbol="SOL", capacity=3))
    assert not app.data and not app.downloads
    app.set_quote("BTC", dict(price=100.0, change=1.0, at=1, online=True))
    path = app.history._feather_path("SOL")
    path.parent.mkdir(parents=True)
    history().to_feather(path)
    app.data["SOL"] = {"count": 120, "status": "paused", "progress": 20, "gaps": 0}
    await app.handle("remove", dict(symbol="SOL"))
    await app.close()
    other = Desktop(tmp_path)
    snap = other.changes(initial=True)
    assert snap["quotes"]["BTC"]["online"] is False
    assert snap["watchlist"] == ["BTC", "ETH"]
    assert len(await other.handle("candles", dict(symbol="SOL", period="4h"))) == 7
    await other.handle("delete_data", dict(symbol="SOL"))
    assert not path.exists()
    with pytest.raises(ValueError):
        await other.handle("import_strategy", dict(filename="../x.py", source=""))
    await other.close()


@pytest.mark.asyncio
async def test_cli_training_job_pauses_then_generates_blocked_report(tmp_path):
    app = Desktop(tmp_path)
    path = app.history._feather_path("BTC")
    path.parent.mkdir(parents=True)
    history().to_feather(path)
    app.data["BTC"] = {"count": 120, "status": "synced", "progress": 100, "gaps": 0}
    example = Path(__file__).resolve().parents[2] / "examples/ExampleStrategy.py"
    name = await app.handle("import_strategy", dict(filename=example.name, source=example.read_text()))
    await app.handle("train", dict(symbol="BTC", strategy=name, trials=1, threads=1))
    try:
        async with asyncio.timeout(10):
            while "BTC" not in app.jobs.processes:
                await asyncio.sleep(0.01)
        await app.handle("pause_train", {"symbol": "BTC"})
        # Repeated suspension on Windows would require an extra resume.
        await app.handle("pause_train", {"symbol": "BTC"})
        assert app.changes(initial=True)["jobs"]["train:BTC"]["status"] == "paused"
        assert not app.store.models(0)
        await app.handle("resume_train", {"symbol": "BTC"})
        await asyncio.wait_for(app.jobs.tasks["BTC"], timeout=45)
        snapshot = app.changes(initial=True)
        assert snapshot["jobs"]["train:BTC"]["status"] == "done", snapshot["jobs"]
        model = snapshot["models"][0]
        json.dumps(snapshot, allow_nan=False)
        assert not model["active"]
        assert (tmp_path / "models" / model["version"] / "strategy.py").read_text() == example.read_text()
        with pytest.raises(ValueError):
            await app.handle("activate", {"symbol": "BTC", "version": model["version"]})
    finally:
        await app.close()
