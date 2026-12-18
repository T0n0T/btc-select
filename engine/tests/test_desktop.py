"""The UI, worker, SQLite timeline and replay share these contracts."""

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from btc_select.app import Desktop
from btc_select.candles import STEP_MS, to_chart
from btc_select.history import fetch_chart_preview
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


@pytest.mark.asyncio
async def test_candles_online_preview_without_local_data_leaves_feather_untouched(tmp_path):
    class FakeMarket:
        def __init__(self):
            self.calls = []
            self.now = 1_767_225_600_000 + 3 * 14_400_000 + 60_000

        def now_ms(self):
            return self.now

        async def ensure_markets(self):
            return ["BTC", "DOGE"]

        async def fetch_ohlcv(self, symbol, timeframe="15m", *, since=None, limit=None, params=None):
            self.calls.append((symbol, timeframe, limit, dict(params or {})))
            base = 1_767_225_600_000
            step = 14_400_000
            return [
                [base + i * step, 0.1 + i * 0.01, 0.12 + i * 0.01, 0.09 + i * 0.01, 0.11 + i * 0.01, 100.0 + i]
                for i in range(4)
            ]

        async def run(self, symbols, on_markets, on_quote, on_error):
            on_markets(["BTC", "DOGE"])
            await asyncio.Future()

        async def close(self):
            pass

    market = FakeMarket()
    app = Desktop(tmp_path, market=market)
    try:
        app.set_markets(["BTC", "DOGE"])
        # Before start / offline: returns empty list without hitting remote API
        assert await app.handle("candles", dict(symbol="DOGE", period="4h")) == []
        assert market.calls == []

        await app.start()
        # Still offline (no online quote yet): does not hit remote API
        assert await app.handle("candles", dict(symbol="DOGE", period="4h")) == []
        assert market.calls == []

        # Online feed via watched symbol: un-watched, un-synced DOGE returns preview bars
        app.set_quote("BTC", dict(price=90000.0, change=1.5, at=market.now, online=True))
        bars = await app.handle("candles", dict(symbol="DOGE", period="4h"))
        assert len(bars) == 4
        assert bars[-1]["close"] == pytest.approx(0.14)
        assert len(market.calls) == 1
        assert "DOGE" not in app.data
        assert not app.history._feather_path("DOGE").exists()

        # Subsequent call within TTL hits in-memory preview cache
        cached = await app.handle("candles", dict(symbol="DOGE", period="4h"))
        assert cached == bars
        assert len(market.calls) == 1

        # Explicit refresh bypasses cache
        await app.handle("candles", dict(symbol="DOGE", period="4h", refresh=True))
        assert len(market.calls) == 2

        with pytest.raises(ValueError):
            await app.handle("candles", dict(symbol="UNKNOWN", period="4h"))
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_candles_local_feather_backward_pagination_across_periods(tmp_path):
    # 960 x 15m bars = 10 days = 60 x 4h bars = 10 x 1d bars
    total_15m = 960
    df = history(bars=total_15m)
    first_ms = int(df["date"].iloc[0].timestamp() * 1000)
    last_ms = int(df["date"].iloc[-1].timestamp() * 1000)

    class OfflineMarket:
        def now_ms(self):
            return last_ms + STEP_MS

        async def close(self):
            pass

    app = Desktop(tmp_path, market=OfflineMarket())
    try:
        path = app.history._feather_path("BTC")
        path.parent.mkdir(parents=True)
        df.to_feather(path)
        app.data["BTC"] = {"count": total_15m, "status": "synced", "progress": 100, "gaps": 0, "initialized": True}

        # Direct to_chart backward compatibility & before/limit slicing
        assert len(to_chart(df, "15m")) == total_15m
        assert len(to_chart(df, "15m", limit=100)) == 100

        # 15m pagination via Desktop IPC
        page1 = await app.handle("candles", dict(symbol="BTC", period="15m", limit=400))
        assert len(page1) == 400
        assert page1[-1]["time"] == last_ms // 1000

        page2 = await app.handle("candles", dict(symbol="BTC", period="15m", before=page1[0]["time"], limit=400))
        assert len(page2) == 400
        assert page2[-1]["time"] == page1[0]["time"] - 900

        page3 = await app.handle("candles", dict(symbol="BTC", period="15m", before=page2[0]["time"], limit=400))
        assert len(page3) == 160
        assert page3[0]["time"] == first_ms // 1000
        assert page3[-1]["time"] == page2[0]["time"] - 900

        page4 = await app.handle("candles", dict(symbol="BTC", period="15m", before=page3[0]["time"], limit=400))
        assert page4 == []

        # 4h pagination
        h4_p1 = await app.handle("candles", dict(symbol="BTC", period="4h", limit=25))
        h4_p2 = await app.handle("candles", dict(symbol="BTC", period="4h", before=h4_p1[0]["time"], limit=25))
        h4_p3 = await app.handle("candles", dict(symbol="BTC", period="4h", before=h4_p2[0]["time"], limit=25))
        h4_p4 = await app.handle("candles", dict(symbol="BTC", period="4h", before=h4_p3[0]["time"], limit=25))
        assert [len(h4_p1), len(h4_p2), len(h4_p3), len(h4_p4)] == [25, 25, 10, 0]
        all_h4 = h4_p3 + h4_p2 + h4_p1
        assert [b["time"] for b in all_h4] == sorted(b["time"] for b in all_h4)
        assert len({b["time"] for b in all_h4}) == 60

        # 1d pagination
        d1_p1 = await app.handle("candles", dict(symbol="BTC", period="1d", limit=4))
        d1_p2 = await app.handle("candles", dict(symbol="BTC", period="1d", before=d1_p1[0]["time"], limit=4))
        d1_p3 = await app.handle("candles", dict(symbol="BTC", period="1d", before=d1_p2[0]["time"], limit=4))
        d1_p4 = await app.handle("candles", dict(symbol="BTC", period="1d", before=d1_p3[0]["time"], limit=4))
        assert [len(d1_p1), len(d1_p2), len(d1_p3), len(d1_p4)] == [4, 4, 2, 0]
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_watched_symbol_seamless_local_to_okx_history_pagination_without_schedule(tmp_path):
    # Total exchange history: 450 x 15m bars (indices 0..449).
    # Local Feather only has the newest 100 bars (indices 350..449).
    # Candles endpoint only keeps indices 320..449 (partial 30 bars earlier than local[0]).
    # HistoryCandles endpoint holds indices 0..449, capped at 100 bars per response even when limit=300.
    total_bars = 450
    base_ms = 1_767_225_600_000
    all_rows = [
        [
            base_ms + i * STEP_MS,
            100.0 + i,
            102.0 + i,
            99.0 + i,
            101.0 + i,
            10.0 + i,
        ]
        for i in range(total_bars)
    ]
    local_df = pd.DataFrame(
        {
            "date": pd.to_datetime([r[0] for r in all_rows[350:]], unit="ms", utc=True),
            "open": [r[1] for r in all_rows[350:]],
            "high": [r[2] for r in all_rows[350:]],
            "low": [r[3] for r in all_rows[350:]],
            "close": [r[4] for r in all_rows[350:]],
            "volume": [r[5] for r in all_rows[350:]],
        }
    )

    class BoundaryMarket:
        def __init__(self):
            self.calls = []
            self.now = base_ms + total_bars * STEP_MS + 60_000

        def now_ms(self):
            return self.now

        async def ensure_markets(self):
            return ["BTC"]

        async def fetch_ohlcv(self, symbol, timeframe="15m", *, since=None, limit=None, params=None):
            p = dict(params or {})
            self.calls.append((symbol, timeframe, limit, p))
            ohlcv_type = p.get("type", "Candles")
            until = p.get("until")
            pool = all_rows[320:] if ohlcv_type == "Candles" else all_rows
            filtered = [r for r in pool if until is None or r[0] < int(until)]
            cap = 100 if ohlcv_type == "HistoryCandles" else min(int(limit or 300), 300)
            take = min(int(limit or cap), cap)
            return filtered[-take:] if take > 0 else []

        async def run(self, symbols, on_markets, on_quote, on_error):
            on_markets(["BTC"])
            await asyncio.Future()

        async def close(self):
            pass

    market = BoundaryMarket()
    app = Desktop(tmp_path, market=market)
    schedule_calls = []
    orig_schedule = app.schedule

    def spy_schedule(symbol, incremental=False):
        schedule_calls.append((symbol, incremental))
        return orig_schedule(symbol, incremental=incremental)

    app.schedule = spy_schedule
    try:
        app.set_markets(["BTC"])
        path = app.history._feather_path("BTC")
        path.parent.mkdir(parents=True)
        local_df.to_feather(path)
        app.data["BTC"] = {"count": 100, "status": "paused", "progress": 25, "gaps": 0, "initialized": False}
        await app.start()
        app.set_quote("BTC", dict(price=500.0, change=1.0, at=market.now, online=True))

        # Local backward pagination from newest bar (449) -> crosses local[0] (350) into Candles (320..349)
        # -> Candles partial (<300) switches to HistoryCandles (capped 100/page) to fill 220..319 and 150..219!
        p1 = await app.handle("candles", dict(symbol="BTC", period="15m", before=all_rows[449][0] // 1000, limit=300))
        assert len(p1) == 300
        assert p1[0]["time"] == all_rows[149][0] // 1000
        assert p1[-1]["time"] == all_rows[448][0] // 1000
        assert [b["time"] for b in p1] == [all_rows[i][0] // 1000 for i in range(149, 449)]

        # Next backward page from p1[0]: Candles is empty (<320), immediately falls back to HistoryCandles
        # and returns remaining 149 bars (0..148) across two 100-bar HistoryCandles pages.
        p2 = await app.handle("candles", dict(symbol="BTC", period="15m", before=p1[0]["time"], limit=300))
        assert len(p2) == 149
        assert [b["time"] for b in p2] == [all_rows[i][0] // 1000 for i in range(0, 149)]

        # Earliest boundary reached: returns []
        p3 = await app.handle("candles", dict(symbol="BTC", period="15m", before=p2[0]["time"], limit=300))
        assert p3 == []

        # Never triggered schedule() or modified local Feather
        assert schedule_calls == []
        assert not app.downloads
        assert len(pd.read_feather(path)) == 100
        assert any(call[3].get("type") == "HistoryCandles" for call in market.calls)
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_unwatched_symbol_multipage_preview_pagination_leaves_feather_and_data_untouched(tmp_path):
    # 350 x 15m bars: Candles only holds newest 120 bars (230..349); HistoryCandles holds all 0..349 capped at 100/page.
    total_bars = 350
    base_ms = 1_767_225_600_000
    all_rows = [
        [
            base_ms + i * STEP_MS,
            1.0 + i * 0.01,
            1.2 + i * 0.01,
            0.9 + i * 0.01,
            1.1 + i * 0.01,
            50.0 + i,
        ]
        for i in range(total_bars)
    ]

    class PreviewMarket:
        def __init__(self):
            self.calls = []
            self.now = base_ms + total_bars * STEP_MS + 30_000

        def now_ms(self):
            return self.now

        async def ensure_markets(self):
            return ["BTC", "SOL"]

        async def fetch_ohlcv(self, symbol, timeframe="15m", *, since=None, limit=None, params=None):
            p = dict(params or {})
            self.calls.append((symbol, timeframe, limit, p))
            ohlcv_type = p.get("type", "Candles")
            until = p.get("until")
            pool = all_rows[230:] if ohlcv_type == "Candles" else all_rows
            filtered = [r for r in pool if until is None or r[0] < int(until)]
            cap = 100 if ohlcv_type == "HistoryCandles" else min(int(limit or 300), 300)
            take = min(int(limit or cap), cap)
            return filtered[-take:] if take > 0 else []

        async def run(self, symbols, on_markets, on_quote, on_error):
            on_markets(["BTC", "SOL"])
            await asyncio.Future()

        async def close(self):
            pass

    market = PreviewMarket()
    app = Desktop(tmp_path, market=market)
    try:
        app.set_markets(["BTC", "SOL"])
        await app.start()
        app.set_quote("BTC", dict(price=90000.0, change=0.5, at=market.now, online=True))

        # Direct fetch_chart_preview test across Candles->HistoryCandles boundary with slice [-target_count:]
        direct = await fetch_chart_preview(
            market,
            "SOL",
            "15m",
            now_ms=market.now,
            before_ms=all_rows[280][0],
            limit=120,
            max_pages=3,
        )
        assert len(direct) == 120
        assert [b["time"] for b in direct] == [all_rows[i][0] // 1000 for i in range(160, 280)]

        market.calls.clear()

        # Initial load of unwatched SOL
        init_bars = await app.handle("candles", dict(symbol="SOL", period="15m"))
        assert len(init_bars) == 120
        assert [b["time"] for b in init_bars] == [all_rows[i][0] // 1000 for i in range(230, 350)]

        # Backward page crosses Candles empty -> HistoryCandles (2 pages of 100) -> 200 bars (30..229)
        older_1 = await app.handle("candles", dict(symbol="SOL", period="15m", before=init_bars[0]["time"], limit=200))
        assert len(older_1) == 200
        assert [b["time"] for b in older_1] == [all_rows[i][0] // 1000 for i in range(30, 230)]

        calls_after_first_back = len(market.calls)
        # Cached hit on repeat backward request
        older_1_cached = await app.handle(
            "candles", dict(symbol="SOL", period="15m", before=init_bars[0]["time"], limit=200)
        )
        assert older_1_cached == older_1
        assert len(market.calls) == calls_after_first_back

        # Refresh bypasses backward cache
        await app.handle(
            "candles", dict(symbol="SOL", period="15m", before=init_bars[0]["time"], limit=200, refresh=True)
        )
        assert len(market.calls) > calls_after_first_back

        # Remaining 30 bars (0..29) then []
        older_2 = await app.handle("candles", dict(symbol="SOL", period="15m", before=older_1[0]["time"], limit=200))
        assert [b["time"] for b in older_2] == [all_rows[i][0] // 1000 for i in range(0, 30)]

        older_3 = await app.handle("candles", dict(symbol="SOL", period="15m", before=older_2[0]["time"], limit=200))
        assert older_3 == []

        assert "SOL" not in app.data
        assert not app.history._feather_path("SOL").exists()
        assert not app.downloads
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_fetch_chart_preview_before_ms_exact_and_between_bars(tmp_path):
    base_ms = 1_767_225_600_000
    all_rows = [
        [
            base_ms + i * STEP_MS,
            100.0 + i,
            102.0 + i,
            99.0 + i,
            101.0 + i,
            10.0 + i,
        ]
        for i in range(10)
    ]

    class ExactBoundaryMarket:
        def __init__(self):
            self.now = base_ms + 10 * STEP_MS + 60_000

        def now_ms(self):
            return self.now

        async def ensure_markets(self):
            return ["BTC"]

        async def fetch_ohlcv(self, symbol, timeframe="15m", *, since=None, limit=None, params=None):
            until = (params or {}).get("until")
            filtered = [r for r in all_rows if until is None or r[0] < int(until)]
            take = int(limit or len(filtered))
            return filtered[-take:] if take > 0 else []

    market = ExactBoundaryMarket()

    # Exact bar open: bar[5] must be excluded, newest returned bar is bar[4]
    exact = await fetch_chart_preview(
        market,
        "BTC",
        "15m",
        now_ms=market.now,
        before_ms=all_rows[5][0],
        limit=10,
        max_pages=1,
    )
    assert [b["time"] for b in exact] == [all_rows[i][0] // 1000 for i in range(5)]

    # Between two bars (bar[5].open + 60_000ms): bar[5] IS strictly < before_ms and must be included
    between = await fetch_chart_preview(
        market,
        "BTC",
        "15m",
        now_ms=market.now,
        before_ms=all_rows[5][0] + 60_000,
        limit=10,
        max_pages=1,
    )
    assert [b["time"] for b in between] == [all_rows[i][0] // 1000 for i in range(6)]

    # Non-positive before_ms returns []
    assert (
        await fetch_chart_preview(
            market,
            "BTC",
            "15m",
            now_ms=market.now,
            before_ms=0,
            limit=10,
            max_pages=1,
        )
        == []
    )
