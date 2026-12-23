"""Protocol and state contracts. Never contact a market or use a real user directory."""

import asyncio
import json
import queue
import threading

import pytest

from btc_select import BUILTIN_STRATEGIES
from btc_select.app import Desktop
from btc_select.runtime.candles import STEP_MS
from btc_select.runtime.ipc import encode, serve_commands
from btc_select.ml.signals import TIERS, metric


class Pipes:
    def __init__(self):
        self.commands = queue.Queue()
        self.lines = asyncio.Queue()
        self.loop = asyncio.get_running_loop()

    def readline(self):
        return self.commands.get(timeout=10)

    def write(self, line):
        self.loop.call_soon_threadsafe(self.lines.put_nowait, json.loads(line))

    def send(self, key, method, **params):
        self.commands.put(encode(dict(id=key, method=method, params=params)))

    async def receive(self):
        return await asyncio.wait_for(self.lines.get(), 2)


@pytest.mark.asyncio
async def test_blocked_chart_allows_quotes_controls_and_errors(tmp_path, monkeypatch):
    app = Desktop(tmp_path)
    pipes = Pipes()
    entered, release = threading.Event(), threading.Event()
    read = app.history.read

    def blocked(symbol):
        entered.set()
        assert release.wait(8)
        return read(symbol)

    monkeypatch.setattr(app.history, "read", blocked)
    app.jobs.tasks["BTC"] = asyncio.create_task(asyncio.sleep(10))
    app.jobs.state["train:BTC"] = dict(status="running", progress=0)
    server = asyncio.create_task(serve_commands(app, pipes, pipes))
    try:
        assert (await pipes.receive())["event"] == "initial"
        pipes.send(1, "candles", symbol="BTC", period="4h")
        assert await asyncio.to_thread(entered.wait, 2)
        for i in range(100):
            app.set_quote("BTC", dict(price=100 + i, change=0, at=i, online=True))
        event = await pipes.receive()
        assert event["event"] == "patch"
        assert list(event["data"]) == ["quotes"]
        assert event["data"]["quotes"]["BTC"]["price"] == 199
        pipes.send(2, "pause_train", symbol="BTC")
        assert (await pipes.receive())["data"]["jobs"]["train:BTC"]["status"] == "paused"
        assert await pipes.receive() == {"id": 2, "result": None}
        pipes.send(3, "pause_train", symbol="ETH")
        error = await pipes.receive()
        assert error["id"] == 3 and error["error"]
        release.set()
        assert await pipes.receive() == {"id": 1, "result": []}
        assert not app.changed.is_set()
    finally:
        release.set()
        pipes.commands.put("")
        await asyncio.wait_for(server, 3)
        await app.close()


def make_report():
    return {
        "details": "details" * 4000,
        "metrics": {
            side: {str(t): metric(21 if side == "B" else 0, 30, t) for t in TIERS} for side in ("B", "S")
        },
    }


@pytest.mark.asyncio
async def test_lightweight_push_no_quote_sql_and_gated_live_signal(tmp_path, monkeypatch):
    bar = 2000 * STEP_MS
    monkeypatch.setattr("btc_select.app.now_ms", lambda: bar)
    app = Desktop(tmp_path)
    try:
        report = make_report()
        for symbol in ("BTC", "ETH"):
            app.store.add_model(symbol, "Baseline", symbol, bar - 1, report)
            app.store.activate(symbol, symbol, bar - 1)
            side = "B" if symbol == "BTC" else "S"
            alerts = [(symbol, bar - i * STEP_MS, side, 0.9, 1, 123, symbol, 10) for i in range(400)]
            app.store.commit_bars(symbol, dict(time=bar, trend="down", sent=True), alerts, [])
        initial = app.changes(initial=True)
        assert len(initial["models"]) == 2
        assert all("report" not in m for m in initial["models"])
        assert initial["builtinStrategies"] == list(BUILTIN_STRATEGIES)
        assert [s["symbol"] for s in initial["signals"]] == ["BTC"]
        assert initial["signals"][0]["offline"]
        assert len(encode(initial)) < 1500
        assert await app.handle("model_report", dict(version="BTC")) == report
        assert await app.handle("model_metrics", dict(symbol="BTC")) == {"BTC": report["metrics"]}
        queries = []
        app.store.db.set_trace_callback(queries.append)
        for i in range(100):
            app.set_quote("ETH", dict(price=1200, change=0, at=i, online=True))
            patch = app.changes()
            assert list(patch) == ["quotes"] and list(patch["quotes"]) == ["ETH"]
            assert len(encode(patch)) < 150
        assert not queries
        assert app.changes() == {}
        await app.handle("threshold", {"value": 75})
        assert app.changes() == {"threshold": 75, "signals": []}
        await app.handle("threshold", {"value": 70})
        assert len(app.changes()["signals"]) == 1
        from test_desktop import _build_model_package
        from btc_select.ml.model_packages import prepare_model_package_import
        import shutil

        package = _build_model_package(tmp_path / "fixture.zip", version="BTC", symbol="BTC")
        staged = tmp_path / "staged"
        prepare_model_package_import(package, staged)
        (tmp_path / "models").mkdir(exist_ok=True)
        shutil.move(str(staged / "model"), str(tmp_path / "models" / "BTC"))
        await app.handle("activate", dict(symbol="BTC", version="BTC"))
        assert any(m["pending"] for m in app.changes()["models"])
        monkeypatch.setattr("btc_select.app.now_ms", lambda: bar + STEP_MS)
        updated = app.changes()
        assert updated["signals"] == []
        assert not any(m["pending"] for m in updated["models"])
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_history_paged_filters_counts_and_ties(tmp_path):
    app = Desktop(tmp_path)
    try:
        with app.store.db:
            app.store.db.executemany(
                "INSERT INTO signals VALUES(?,?,?,?,?,?,?,?,?)",
                [
                    (symbol, i * STEP_MS, "B", 0.8, 0, 100, "v", 2, ("hit", "pending", "miss")[i % 3])
                    for symbol in ("BTC", "ETH", "SOL")
                    for i in range(40)
                ],
            )
        first = await app.handle("signal_page", {})
        second = await app.handle("signal_page", {"page": 2})
        assert first["total"] == 120 and len(first["items"]) == 50
        assert first["counts"] == {"hit": 42, "miss": 39, "pending": 39}
        assert first["symbols"] == ["BTC", "ETH", "SOL"]
        assert first["items"][-1]["symbol"] == "ETH" and second["items"][0]["symbol"] == "SOL"
        filtered = await app.handle("signal_page", dict(symbol="SOL", result="hit", page=3, limit=6))
        assert filtered["total"] == 14 and len(filtered["items"]) == 2
        assert filtered["counts"] == {"hit": 14}
        assert filtered["items"][-1]["time"] == 0
        with pytest.raises(ValueError):
            await app.handle("signal_page", dict(limit=1000))
        with pytest.raises(ValueError):
            await app.handle("model_report", dict(version="missing"))
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_invalid_import_never_becomes_available(tmp_path, monkeypatch):
    app = Desktop(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def validate(path):
        entered.set()
        assert release.wait(8)
        raise ValueError("invalid")

    monkeypatch.setattr("btc_select.strategies.loader.validate_strategy", validate)
    task = asyncio.create_task(app.handle("import_strategy", dict(source="", filename="Demo.py")))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert app.strategies() == list(BUILTIN_STRATEGIES)
        await asyncio.wait_for(app.handle("threshold", dict(value=60)), 2)
        assert app.changes()["threshold"] == 60
        release.set()
        with pytest.raises(ValueError, match="invalid"):
            await task
        assert app.strategies() == list(BUILTIN_STRATEGIES)
    finally:
        release.set()
        await app.close()


@pytest.mark.asyncio
async def test_model_and_strategy_control_errors_use_ipc_envelopes(tmp_path):
    app = Desktop(tmp_path)
    pipes = Pipes()
    server = asyncio.create_task(serve_commands(app, pipes, pipes))
    try:
        initial = await pipes.receive()
        assert initial["event"] == "initial"
        assert initial["data"]["builtinStrategies"] == list(BUILTIN_STRATEGIES)
        for key, method, params in (
            (1, "delete_strategy", dict(name="Baseline")),
            (2, "delete_strategy", dict(name="Missing")),
            (3, "delete_model", dict(symbol="BTC", version="missing")),
            (4, "deactivate", dict(symbol="BTC")),
            (5, "cancel_train", dict(symbol="BTC")),
            (6, "export_model", dict(symbol="BTC", version="missing")),
            (7, "import_model", dict(path=str(tmp_path / "missing.btcmodel.zip"))),
        ):
            pipes.send(key, method, **params)
            response = await pipes.receive()
            assert response["id"] == key and response["error"]
    finally:
        pipes.commands.put("")
        await asyncio.wait_for(server, 3)
        await app.close()


@pytest.mark.asyncio
async def test_slow_startup_file_does_not_block_other_symbols(tmp_path, monkeypatch):
    app = Desktop(tmp_path)
    entered, release = threading.Event(), threading.Event()
    read = app.history.read

    def blocked(symbol):
        assert symbol == "BTC"
        entered.set()
        assert release.wait(8)
        return read(symbol)

    async def no_network(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(app.market, "run", no_network)
    monkeypatch.setattr(app.history, "symbols", lambda: ["BTC", "ETH"])
    monkeypatch.setattr(app.history, "read", blocked)
    app.data = {s: dict(status="synced", count=42) for s in ("BTC", "ETH")}
    try:
        await asyncio.wait_for(app.start(), 2)
        assert app.changes(initial=True)["data"]["BTC"]["count"] == 42
        assert await asyncio.to_thread(entered.wait, 2)
        await asyncio.wait_for(app.handle("delete_data", dict(symbol="ETH")), 2)
        assert app.changes()["data"] == {"ETH": None}
        app.set_quote("BTC", dict(price=10, change=0, at=5, online=True))
        assert list(app.changes()) == ["quotes"]
        release.set()
        await asyncio.wait_for(app.background[0], 2)
        assert list(app.changes()["data"]) == ["BTC"]
        assert "ETH" not in app.data and not app.restoring
        app.mark("data")
        assert not app.changes()
    finally:
        release.set()
        await app.close()


@pytest.mark.asyncio
async def test_saturated_read_slots_reserve_control_capacity(tmp_path, monkeypatch):
    app = Desktop(tmp_path)
    pipes = Pipes()
    release = asyncio.Event()
    original = app.handle

    async def hold(method, params):
        if method == "candles":
            await release.wait()
            return []
        return await original(method, params)

    monkeypatch.setattr(app, "handle", hold)
    server = asyncio.create_task(serve_commands(app, pipes, pipes))
    try:
        assert (await pipes.receive())["event"] == "initial"
        for key in range(29):
            pipes.send(key, "candles", symbol="BTC", period="4h")
        refused = await pipes.receive()
        assert refused["id"] == 28 and "请求过多" in refused["error"]
        pipes.send(29, "threshold", value=65)
        assert (await pipes.receive())["data"]["threshold"] == 65
        assert await pipes.receive() == {"id": 29, "result": None}
        release.set()
        assert {(await pipes.receive())["id"] for _ in range(28)} == set(range(28))
    finally:
        release.set()
        pipes.commands.put("")
        await asyncio.wait_for(server, 3)
        await app.close()


@pytest.mark.asyncio
async def test_heartbeats_continue_during_rapid_controls(tmp_path, monkeypatch):
    app = Desktop(tmp_path)
    pipes = Pipes()
    monkeypatch.setattr("btc_select.runtime.ipc.HEARTBEAT_SECONDS", 0.05)
    server = asyncio.create_task(serve_commands(app, pipes, pipes))

    async def frequent_controls():
        for key in range(30):
            pipes.send(key, "threshold", value=65)
            await asyncio.sleep(0.012)

    async def collect():
        acknowledgements, heartbeats = set(), 0
        while len(acknowledgements) < 30 or heartbeats < 2:
            frame = await pipes.receive()
            if frame.get("event") == "heartbeat":
                heartbeats += 1
            if "id" in frame:
                acknowledgements.add(frame["id"])
        return acknowledgements

    try:
        assert (await pipes.receive())["event"] == "initial"
        _, received = await asyncio.wait_for(asyncio.gather(frequent_controls(), collect()), 3)
        assert received == set(range(30))
    finally:
        pipes.commands.put("")
        await asyncio.wait_for(server, 3)
        await app.close()


@pytest.mark.asyncio
async def test_pipe_remains_responsive_when_shared_executor_is_busy(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    app = Desktop(tmp_path)
    pipes = Pipes()
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(pool)
    entered, release = threading.Event(), threading.Event()

    def occupy():
        entered.set()
        assert release.wait(8)

    blocker = loop.run_in_executor(None, occupy)
    server = asyncio.create_task(serve_commands(app, pipes, pipes))
    try:
        assert entered.wait(1)
        assert (await pipes.receive())["event"] == "initial"
        pipes.send(1, "threshold", value=65)
        assert (await pipes.receive())["data"]["threshold"] == 65
        assert await pipes.receive() == {"id": 1, "result": None}
    finally:
        release.set()
        await blocker
        pipes.commands.put("")
        await asyncio.wait_for(server, 3)
        await app.close()


@pytest.mark.asyncio
async def test_delete_during_restore_does_not_recreate_metadata(tmp_path, monkeypatch):
    app = Desktop(tmp_path)
    entered, release = threading.Event(), threading.Event()
    read = app.history.read

    def blocked(symbol):
        entered.set()
        assert release.wait(8)
        return read(symbol)

    async def no_network(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(app.market, "run", no_network)
    monkeypatch.setattr(app.history, "symbols", lambda: ["BTC"])
    monkeypatch.setattr(app.history, "read", blocked)
    app.data["BTC"] = dict(status="synced", count=40)
    try:
        await app.start()
        assert app.changes(initial=True)["data"]["BTC"]["count"] == 40
        assert await asyncio.to_thread(entered.wait, 2)
        await asyncio.wait_for(app.handle("delete_data", {"symbol": "BTC"}), 2)
        assert app.changes()["data"] == {"BTC": None}
        release.set()
        await asyncio.wait_for(app.background[0], 2)
        assert "BTC" not in app.data
        assert app.changes() == {}
    finally:
        release.set()
        await app.close()
