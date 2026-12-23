"""The UI, worker, SQLite timeline and replay share these contracts."""

import asyncio
import hashlib
import json
import platform
import stat
import threading
import zipfile
from pathlib import Path

import pandas as pd
import psutil
import pytest

from btc_select import BUILTIN_STRATEGIES
from btc_select.app import Desktop
from btc_select.runtime.candles import PERIOD_MS, STEP_MS, aggregate, to_chart
from btc_select.runtime.history import fetch_chart_preview
from btc_select.runtime.jobs import now_ms
from btc_select.runtime.replay import close_times, replay
from btc_select.ml.signals import LABEL_VERSION, TIERS, metric
from btc_select.runtime.store import Store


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

    monkeypatch.setattr("btc_select.ml.training.predict", score)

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


def _portable_test_files():
    from test_portable_model import portable_test_files
    return portable_test_files()


def _metadata_with_note(note):
    metadata = json.loads(_portable_test_files()["model/side_B/inference.json"])
    metadata["note"] = note
    return json.dumps(metadata, ensure_ascii=False).encode("utf-8")


def _build_model_package(
    destination: Path,
    *,
    version: str = "v-package",
    symbol: str = "BTC",
    strategy: str = "Baseline",
    builtin: bool | None = None,
    created: int = 1_700_000_000_000,
    manifest_patch: dict | None = None,
    report_patch: dict | None = None,
    package_patch: dict | None = None,
    omit: tuple[str, ...] = (),
    file_overrides: dict[str, bytes] | None = None,
    tamper: dict[str, bytes] | None = None,
    extra_entries: list[tuple] | None = None,
    strategy_source: bytes | None = None,
) -> Path:
    from btc_select.ml.training import MODEL_ENGINE_VERSION, _runtime_versions

    destination.parent.mkdir(parents=True, exist_ok=True)
    runtime_versions = _runtime_versions()
    if builtin is None:
        builtin = strategy in BUILTIN_STRATEGIES
    manifest = {
        "schema_version": 1,
        "model_version": version,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": LABEL_VERSION,
        "acceptance_mode": "standard",
        "symbol": symbol,
        "strategy": strategy,
        "use_czsc": False,
        "params": {},
        "sides": {
            "B": {
                "status": "trained",
                "model_file": "side_B/inference.json",
            },
            "S": {"status": "insufficient", "model_file": None},
        },
    }
    if manifest_patch:
        manifest.update(manifest_patch)
    report = {
        "schema_version": 1,
        "model_version": version,
        "engine_version": MODEL_ENGINE_VERSION,
        "label_version": LABEL_VERSION,
        "acceptance_mode": "standard",
        "versions": runtime_versions,
        "symbol": symbol,
        "strategy": strategy,
        "use_czsc": False,
        "params": {},
        "metrics": {
            side: {str(tier): metric(21 if side == "B" else 0, 30, tier) for tier in TIERS}
            for side in ("B", "S")
        },
        "details": f"details {version}",
    }
    if report_patch:
        report.update(report_patch)
    files: dict[str, bytes] = {
        "model/manifest.json": json.dumps(manifest, ensure_ascii=False).encode("utf-8"),
        "model/report.json": json.dumps(report, ensure_ascii=False).encode("utf-8"),
        **_portable_test_files(),
    }
    if not builtin:
        files["model/strategy.py"] = (
            strategy_source
            if strategy_source is not None
            else f"# custom strategy {strategy}\n".encode("utf-8")
        )
    if file_overrides:
        files.update(file_overrides)
    for path in omit:
        files.pop(path, None)
    package_files = [
        {
            "path": name,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        for name, data in sorted(files.items())
    ]
    package = {
        "format": "btc-select-model-package",
        "format_version": 2,
        "inference_format": "btc-select-xgboost-cpu",
        "inference_version": 1,
        "exported_at": "2026-01-01T00:00:00Z",
        "version": version,
        "symbol": symbol,
        "strategy": strategy,
        "created": created,
        "engine_version": manifest.get("engine_version"),
        "label_version": manifest.get("label_version"),
        "acceptance_mode": manifest.get("acceptance_mode"),
        "use_czsc": manifest.get("use_czsc"),
        "params": manifest.get("params"),
        "dependency_versions": runtime_versions,
        "versions": runtime_versions,
        "python_version": platform.python_version(),
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
        "builtin_strategy": builtin,
        "files": package_files,
    }
    if package_patch:
        package.update(package_patch)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "package.json",
            json.dumps(package, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        )
        for name in sorted(files):
            data = (tamper or {}).get(name, files[name])
            zf.writestr(name, data)
        for entry in extra_entries or []:
            if len(entry) == 3:
                name, data, external_attr = entry
                info = zipfile.ZipInfo(name)
                info.external_attr = external_attr
                zf.writestr(info, data)
            else:
                name, data = entry
                zf.writestr(name, data)
    return destination


@pytest.mark.asyncio
async def test_model_package_export_import_roundtrip_preserves_predictions(
    tmp_path,
    monkeypatch,
):
    import numpy as np

    from test_training import _install_fast_mock_strategy, _make_structured_ohlcv
    from btc_select.ml.training import predict, train

    _install_fast_mock_strategy(monkeypatch)
    frame = _make_structured_ohlcv(days=920)
    version = "BTC-export-v1"
    source_root = tmp_path / "source"
    source_root.mkdir()
    model_dir = source_root / "models" / version
    report_data = train(
        frame,
        symbol="BTC",
        strategy="Baseline",
        output=model_dir,
        trials=1,
        threads=1,
        progress=lambda p, m: None,
    )
    (model_dir / "checkpoint.json").write_text("{}", encoding="utf-8")
    (model_dir / "optuna.sqlite3").write_bytes(b"optuna")
    (model_dir / "train.log").write_text("log", encoding="utf-8")
    (model_dir / "side_B" / "scratch.tmp").write_text("tmp", encoding="utf-8")
    (model_dir / "side_B" / "__pycache__").mkdir()
    (model_dir / "side_B" / "__pycache__" / "junk.pyc").write_bytes(b"pyc")
    (model_dir / "side_B" / "unknown.bin").write_bytes(b"unknown")

    source = Desktop(source_root)
    target = Desktop(tmp_path / "target")
    try:
        source.store.add_model("BTC", "Baseline", version, 1_700_000_123_456, report_data)
        input_frame = frame.tail(600).reset_index(drop=True)
        before = predict(input_frame, "BTC", "Baseline", model_dir)
        exported = await source.handle(
            "export_model",
            dict(symbol="BTC", version=version),
        )
        package_path = Path(exported["path"])
        assert package_path.is_file()
        assert package_path.parent == source_root / "exports"
        assert exported["filename"].endswith(".btcmodel.zip")
        assert exported["size"] == package_path.stat().st_size
        with zipfile.ZipFile(package_path, "r") as zf:
            names = set(zf.namelist())
            assert "package.json" in names
            assert "model/manifest.json" in names
            assert "model/report.json" in names
            assert "model/side_B/inference.json" in names
            assert "model/side_B/model.json" in names
            assert not any(name.endswith((".pkl", ".joblib")) for name in names)
            assert not any(
                name.endswith(
                    ("checkpoint.json", "optuna.sqlite3", "train.log", ".tmp", "unknown.bin")
                )
                or "__pycache__" in name
                for name in names
            )
            package = json.loads(zf.read("package.json"))
            assert package["format"] == "btc-select-model-package"
            assert package["format_version"] == 2
            assert package["version"] == version
            assert package["symbol"] == "BTC"
            assert package["strategy"] == "Baseline"
            assert package["builtin_strategy"] is True
            assert package["dependency_versions"] == package["versions"]
            assert {"python_version", "platform_system", "platform_machine"} <= set(package)
            assert names == {"package.json", *[item["path"] for item in package["files"]]}
            for item in package["files"]:
                data = zf.read(item["path"])
                assert len(data) == item["size"]
                assert hashlib.sha256(data).hexdigest() == item["sha256"]
                assert "\\" not in item["path"] and ".." not in item["path"].split("/")
        assert model_dir.is_dir() and (model_dir / "report.json").is_file()

        imported = await target.handle("import_model", dict(path=str(package_path)))
        assert imported == {
            "version": version,
            "symbol": "BTC",
            "strategy": "Baseline",
            "warnings": [],
        }
        record = target.store.get_model("BTC", version)
        assert record is not None
        assert record["created"] == 1_700_000_123_456
        assert record["report"] == report_data
        imported_dir = target.root / "models" / version
        assert imported_dir.is_dir()
        assert not (imported_dir / "checkpoint.json").exists()
        assert not (imported_dir / "optuna.sqlite3").exists()
        changes = target.changes()
        assert "models" in changes
        listed = next(m for m in changes["models"] if m["version"] == version)
        assert listed["active"] is False and listed["pending"] is False
        after = predict(input_frame, "BTC", "Baseline", imported_dir)
        for side in ("B", "S"):
            assert np.allclose(
                before["prob_" + side].to_numpy(),
                after["prob_" + side].to_numpy(),
                equal_nan=True,
            )
    finally:
        await target.close()
        await source.close()


@pytest.mark.asyncio
async def test_model_package_security_validation_and_no_strategy_execution(tmp_path):
    target = Desktop(tmp_path / "target")
    packages = tmp_path / "packages"
    packages.mkdir()
    try:
        for index, entry in enumerate(
            (
                "../escape.txt",
                "/btc_select_zip_escape.txt",
                "C:/btc_select_zip_escape.txt",
                "model\\..\\escape.txt",
            )
        ):
            package = _build_model_package(
                packages / f"traversal-{index}.zip",
                version=f"v-trav-{index}",
                extra_entries=[(entry, b"bad")],
            )
            with pytest.raises(ValueError, match="路径|绝对|盘符|不安全"):
                await target.handle("import_model", dict(path=str(package)))
        symlink_package = _build_model_package(
            packages / "symlink.zip",
            version="v-symlink",
            extra_entries=[("model/link", b"target", (stat.S_IFLNK | 0o777) << 16)],
        )
        with pytest.raises(ValueError, match="符号链接"):
            await target.handle("import_model", dict(path=str(symlink_package)))

        tampered = _build_model_package(
            packages / "tampered.zip",
            version="v-tampered",
            tamper={"model/side_B/inference.json": b"fake-cal-X"},
        )
        with pytest.raises(ValueError, match="校验|sha256"):
            await target.handle("import_model", dict(path=str(tampered)))

        missing_cases = (
            "model/manifest.json",
            "model/report.json",
            "model/side_B/inference.json",
            "model/side_B/model.json",
        )
        for index, missing in enumerate(missing_cases):
            package = _build_model_package(
                packages / f"missing-{index}.zip",
                version=f"v-missing-{index}",
                omit=(missing,),
            )
            with pytest.raises(ValueError, match="缺少|必要"):
                await target.handle("import_model", dict(path=str(package)))
        missing_strategy = _build_model_package(
            packages / "missing-strategy.zip",
            version="v-missing-strategy",
            strategy="CustomMissingStrategy",
            builtin=False,
            omit=("model/strategy.py",),
        )
        with pytest.raises(ValueError, match="strategy.py|必要|自定义策略"):
            await target.handle("import_model", dict(path=str(missing_strategy)))

        future_format = _build_model_package(
            packages / "future-format.zip",
            version="v-future-format",
            package_patch={"format_version": 99},
        )
        with pytest.raises(ValueError, match="格式版本"):
            await target.handle("import_model", dict(path=str(future_format)))
        future_engine = _build_model_package(
            packages / "future-engine.zip",
            version="v-future-engine",
            manifest_patch={"engine_version": "future-engine-v999"},
        )
        with pytest.raises(ValueError, match="engine_version|不兼容"):
            await target.handle("import_model", dict(path=str(future_engine)))

        marker = tmp_path / "strategy_executed.txt"
        custom_source = (
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).write_text('executed')\n"
        ).encode("utf-8")
        custom_package = _build_model_package(
            packages / "custom-warning.zip",
            version="v-custom",
            strategy="CustomPackage",
            builtin=False,
            strategy_source=custom_source,
            package_patch={
                "dependency_versions": {"freqtrade": "0.0.0"},
                "versions": {"freqtrade": "0.0.0"},
                "python_version": "0.0.0",
                "platform_system": "Plan9",
                "platform_machine": "test-arch",
            },
        )
        result = await target.handle("import_model", dict(path=str(custom_package)))
        assert result["version"] == "v-custom"
        assert result["warnings"]
        joined = "；".join(result["warnings"])
        assert "freqtrade" in joined and "Python" in joined and "操作系统" in joined
        assert not marker.exists()
        assert (target.root / "models" / "v-custom" / "strategy.py").is_file()
        leftovers = [
            path
            for path in (target.root / "models").iterdir()
            if path.name.startswith(".btcmodel-")
        ]
        assert leftovers == []
    finally:
        await target.close()


@pytest.mark.asyncio
async def test_model_package_import_conflict_overwrite_and_rollback(tmp_path, monkeypatch):
    target = Desktop(tmp_path / "target")
    packages = tmp_path / "packages"
    packages.mkdir()
    try:
        base = _build_model_package(packages / "base.zip", version="v-base")
        result = await target.handle("import_model", dict(path=str(base)))
        assert result["version"] == "v-base"
        changes = target.changes()
        assert "models" in changes
        assert next(m for m in changes["models"] if m["version"] == "v-base")["active"] is False
        with pytest.raises(ValueError, match="模型版本已存在"):
            await target.handle("import_model", dict(path=str(base)))

        target.store.activate("BTC", "v-base", now_ms())
        with pytest.raises(ValueError, match="待接管"):
            await target.handle(
                "import_model",
                dict(path=str(base), overwrite=True),
            )
        with target.store.db:
            target.store.db.execute(
                "UPDATE activations SET time=? WHERE symbol=? AND version=?",
                (now_ms() - STEP_MS, "BTC", "v-base"),
            )
        with pytest.raises(ValueError, match="盯盘"):
            await target.handle(
                "import_model",
                dict(path=str(base), overwrite=True),
            )

        signal_pkg = _build_model_package(packages / "signal.zip", version="v-signal")
        await target.handle("import_model", dict(path=str(signal_pkg)))
        with target.store.db:
            target.store.db.execute(
                """INSERT INTO signals
                (symbol,time,side,probability,offline,price,version,atr)
                VALUES (?,?,?,?,?,?,?,?)""",
                ("BTC", now_ms(), "B", 0.8, 0, 100.0, "v-signal", 4.0),
            )
        with pytest.raises(ValueError, match="历史"):
            await target.handle(
                "import_model",
                dict(path=str(signal_pkg), overwrite=True),
            )

        history_pkg = _build_model_package(
            packages / "activation-history.zip",
            version="v-eth-history",
            symbol="ETH",
        )
        await target.handle("import_model", dict(path=str(history_pkg)))
        with target.store.db:
            target.store.db.execute(
                "INSERT INTO activations VALUES (?,?,?)",
                ("ETH", 1, "v-eth-history"),
            )
            target.store.db.execute(
                "INSERT INTO activations VALUES (?,?,?)",
                ("ETH", 2, ""),
            )
        with pytest.raises(ValueError, match="历史"):
            await target.handle(
                "import_model",
                dict(path=str(history_pkg), overwrite=True),
            )

        old_free = _build_model_package(
            packages / "free-old.zip",
            version="v-free",
            file_overrides={"model/side_B/inference.json": _metadata_with_note("free-old")},
        )
        await target.handle("import_model", dict(path=str(old_free)))
        free_dir = target.root / "models" / "v-free"
        assert (free_dir / "side_B" / "inference.json").read_bytes() == _metadata_with_note("free-old")
        new_free = _build_model_package(
            packages / "free-new.zip",
            version="v-free",
            report_patch={"details": "replaced details"},
            file_overrides={"model/side_B/inference.json": _metadata_with_note("free-new")},
        )
        await target.handle(
            "import_model",
            dict(path=str(new_free), overwrite=True),
        )
        assert (free_dir / "side_B" / "inference.json").read_bytes() == _metadata_with_note("free-new")
        assert target.store.get_model("BTC", "v-free")["report"]["details"] == "replaced details"

        rollback_old = _build_model_package(
            packages / "rollback-old.zip",
            version="v-rollback",
            file_overrides={"model/side_B/inference.json": _metadata_with_note("rollback-old")},
        )
        await target.handle("import_model", dict(path=str(rollback_old)))
        rollback_new = _build_model_package(
            packages / "rollback-new.zip",
            version="v-rollback",
            report_patch={"details": "new rollback details"},
            file_overrides={"model/side_B/inference.json": _metadata_with_note("rollback-new")},
        )

        def fail_save(*args, **kwargs):
            raise RuntimeError("模拟数据库失败")

        monkeypatch.setattr(target.store, "save_imported_model", fail_save)
        with pytest.raises(RuntimeError, match="模拟数据库失败"):
            await target.handle(
                "import_model",
                dict(path=str(rollback_new), overwrite=True),
            )
        rollback_dir = target.root / "models" / "v-rollback"
        assert (rollback_dir / "side_B" / "inference.json").read_bytes() == _metadata_with_note("rollback-old")
        assert (
            target.store.get_model("BTC", "v-rollback")["report"]["details"]
            == "details v-rollback"
        )
        assert not list((target.root / "models").glob(".btcmodel-*"))
    finally:
        await target.close()


@pytest.mark.asyncio
async def test_model_export_and_delete_are_serialized(tmp_path, monkeypatch):
    app = Desktop(tmp_path)
    release = threading.Event()
    try:
        version = "v-lock"
        model_dir = app.root / "models" / version
        model_dir.mkdir(parents=True)
        app.store.add_model("BTC", "Baseline", version, now_ms(), report())
        entered = threading.Event()

        def slow_export(**kwargs):
            entered.set()
            assert release.wait(5)
            return {"path": str(tmp_path / "x.zip"), "filename": "x.zip", "size": 1}

        monkeypatch.setattr("btc_select.app.export_model_package", slow_export)
        export_task = asyncio.create_task(
            app.handle("export_model", dict(symbol="BTC", version=version))
        )
        assert await asyncio.to_thread(entered.wait, 2)
        delete_task = asyncio.create_task(
            app.handle("delete_model", dict(symbol="BTC", version=version))
        )
        await asyncio.sleep(0.05)
        assert not delete_task.done()
        release.set()
        await asyncio.wait_for(export_task, 2)
        await asyncio.wait_for(delete_task, 2)
        assert not model_dir.exists()
    finally:
        release.set()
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


def test_1h_aggregation_uses_complete_utc_hour_windows():
    assert PERIOD_MS["1h"] == 3_600_000
    dates = pd.date_range("2026-01-01 00:00", periods=9, freq="15min", tz="UTC")
    frame = pd.DataFrame(
        {
            "date": dates,
            "open": [10.0 + i for i in range(9)],
            "high": [20.0 + i for i in range(9)],
            "low": [1.0 + i for i in range(9)],
            "close": [15.0 + i for i in range(9)],
            "volume": [1.0] * 9,
        }
    )
    result = aggregate(frame, "1h")
    # 8 complete 15m bars form two UTC hours; the trailing partial hour is excluded.
    assert len(result) == 2
    assert result["date"].tolist() == [
        pd.Timestamp("2026-01-01 00:00", tz="UTC"),
        pd.Timestamp("2026-01-01 01:00", tz="UTC"),
    ]
    assert result["open"].tolist() == [10.0, 14.0]
    assert result["high"].tolist() == [23.0, 27.0]
    assert result["low"].tolist() == [1.0, 5.0]
    assert result["close"].tolist() == [18.0, 22.0]
    assert result["volume"].tolist() == [4.0, 4.0]

    bars = to_chart(frame, "1h")
    assert [bar["time"] for bar in bars] == [1_767_225_600, 1_767_229_200]


@pytest.mark.asyncio
async def test_candles_online_preview_supports_1h_cache_and_pagination(tmp_path):
    base_ms = 1_767_225_600_000
    hour_ms = 3_600_000
    rows = [
        [
            base_ms + i * hour_ms,
            100.0 + i,
            102.0 + i,
            99.0 + i,
            101.0 + i,
            10.0 + i,
        ]
        for i in range(12)
    ]

    class HourPreviewMarket:
        def __init__(self):
            self.calls = []
            self.now = base_ms + 10 * hour_ms + 30 * 60_000

        def now_ms(self):
            return self.now

        async def ensure_markets(self):
            return ["BTC", "DOGE"]

        async def fetch_ohlcv(self, symbol, timeframe="15m", *, since=None, limit=None, params=None):
            self.calls.append((symbol, timeframe, limit, dict(params or {})))
            assert timeframe == "1h"
            p = dict(params or {})
            until = p.get("until")
            pool = [row for row in rows if until is None or row[0] < int(until)]
            cap = 100 if p.get("type") == "HistoryCandles" else min(int(limit or 300), 300)
            take = min(int(limit or cap), cap)
            return pool[-take:] if take > 0 else []

        async def run(self, symbols, on_markets, on_quote, on_error):
            on_markets(["BTC", "DOGE"])
            await asyncio.Future()

        async def close(self):
            pass

    market = HourPreviewMarket()
    app = Desktop(tmp_path, market=market)
    try:
        app.set_markets(["BTC", "DOGE"])
        await app.start()
        app.set_quote("BTC", dict(price=90000.0, change=1.0, at=market.now, online=True))
        bars = await app.handle("candles", dict(symbol="DOGE", period="1h"))
        assert [bar["time"] for bar in bars] == [
            (base_ms + i * hour_ms) // 1000 for i in range(11)
        ]
        assert market.calls and market.calls[-1][1] == "1h"
        assert "DOGE" not in app.data
        assert not app.history._feather_path("DOGE").exists()

        call_count = len(market.calls)
        cached = await app.handle("candles", dict(symbol="DOGE", period="1h"))
        assert cached == bars
        assert len(market.calls) == call_count

        older = await app.handle(
            "candles",
            dict(
                symbol="DOGE",
                period="1h",
                before=(base_ms + 6 * hour_ms) // 1000,
                limit=4,
            ),
        )
        assert [bar["time"] for bar in older] == [
            (base_ms + i * hour_ms) // 1000 for i in range(2, 6)
        ]
        assert market.calls[-1][1] == "1h"
        call_count = len(market.calls)
        older_cached = await app.handle(
            "candles",
            dict(
                symbol="DOGE",
                period="1h",
                before=(base_ms + 6 * hour_ms) // 1000,
                limit=4,
            ),
        )
        assert older_cached == older
        assert len(market.calls) == call_count
        await app.handle(
            "candles",
            dict(
                symbol="DOGE",
                period="1h",
                before=(base_ms + 6 * hour_ms) // 1000,
                limit=4,
                refresh=True,
            ),
        )
        assert len(market.calls) > call_count
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_candles_local_feather_backward_pagination_across_periods(tmp_path):
    # 960 x 15m bars = 10 days = 240 x 1h bars = 60 x 4h bars = 10 x 1d bars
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

        # 1h pagination: local complete-hour aggregation, before and limit queries
        h1_p1 = await app.handle("candles", dict(symbol="BTC", period="1h", limit=100))
        h1_p2 = await app.handle(
            "candles",
            dict(symbol="BTC", period="1h", before=h1_p1[0]["time"], limit=100),
        )
        h1_p3 = await app.handle(
            "candles",
            dict(symbol="BTC", period="1h", before=h1_p2[0]["time"], limit=100),
        )
        h1_p4 = await app.handle(
            "candles",
            dict(symbol="BTC", period="1h", before=h1_p3[0]["time"], limit=100),
        )
        assert [len(h1_p1), len(h1_p2), len(h1_p3), len(h1_p4)] == [100, 100, 40, 0]
        first_sec = first_ms // 1000
        assert h1_p1[-1]["time"] == first_sec + 239 * 3600
        assert h1_p2[-1]["time"] == first_sec + 139 * 3600
        assert h1_p3[0]["time"] == first_sec
        all_h1 = h1_p3 + h1_p2 + h1_p1
        assert [bar["time"] for bar in all_h1] == [
            first_sec + i * 3600 for i in range(240)
        ]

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


@pytest.mark.asyncio
async def test_interrupted_training_checkpoint_discovers_resumes_and_discards(tmp_path):
    """Restarting Desktop exposes interrupted checkpoints, resumes them, or discards them."""
    btc_ver = "BTC-1700000000000-aa11bb"
    eth_ver = "ETH-1700000000001-cc22dd"
    btc_dir = tmp_path / "models" / btc_ver
    eth_dir = tmp_path / "models" / eth_ver
    btc_dir.mkdir(parents=True)
    eth_dir.mkdir(parents=True)

    (btc_dir / "checkpoint.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "version": btc_ver,
                "symbol": "BTC",
                "strategy": "Baseline",
                "trials": 1,
                "threads": 1,
                "created": 1700000000000,
                "updated": 1700000005000,
                "stage": "optuna_strategy",
                "progress": 25.0,
                "message": "Optuna trial 1/4",
            }
        ),
        encoding="utf-8",
    )
    (eth_dir / "checkpoint.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "version": eth_ver,
                "symbol": "ETH",
                "strategy": "Baseline",
                "trials": 2,
                "threads": 1,
                "created": 1700000000001,
                "updated": 1700000006000,
                "stage": "compare_windows",
                "progress": 50.0,
                "message": "Comparing windows",
            }
        ),
        encoding="utf-8",
    )

    app = Desktop(tmp_path)
    try:
        path = app.history._feather_path("BTC")
        path.parent.mkdir(parents=True)
        history().to_feather(path)
        app.data["BTC"] = {"count": 120, "status": "synced", "progress": 100, "gaps": 0}
        app.data["ETH"] = {"count": 120, "status": "synced", "progress": 100, "gaps": 0}

        snap = app.changes(initial=True)
        assert snap["strategies"] == list(BUILTIN_STRATEGIES)
        with pytest.raises(ValueError):
            await app.handle("import_strategy", dict(filename="Ma144MacdReversal.py", source=""))
        assert snap["jobs"]["train:BTC"]["status"] == "interrupted"
        assert snap["jobs"]["train:BTC"]["resumable"] is True
        assert snap["jobs"]["train:BTC"]["progress"] == 25.0
        assert snap["jobs"]["train:ETH"]["status"] == "interrupted"

        # Discard ETH interrupted checkpoint -> directory deleted and job cleared via delta None.
        await app.handle("discard_train", {"symbol": "ETH"})
        assert not eth_dir.exists()
        delta = app.changes(initial=False)
        assert delta["jobs"]["train:ETH"] is None

        # Resume BTC interrupted checkpoint -> reuses existing btc_ver directory and completes.
        await app.handle("resume_train", {"symbol": "BTC", "threads": 1})
        await asyncio.wait_for(app.jobs.tasks["BTC"], timeout=45)
        final_snap = app.changes(initial=True)
        assert final_snap["jobs"]["train:BTC"]["status"] == "done"
        assert final_snap["jobs"]["train:BTC"]["resumable"] is False
        assert final_snap["models"][0]["version"] == btc_ver
        assert not (btc_dir / "checkpoint.json").exists()
        assert (btc_dir / "report.json").is_file()
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_delete_model_guards_references_and_cleans_safe_directory(tmp_path, monkeypatch):
    base = 100 * STEP_MS
    clock = {"now": base - 10}
    monkeypatch.setattr("btc_select.app.now_ms", lambda: clock["now"])
    app = Desktop(tmp_path)
    try:
        store = app.store
        sample = report()
        for version in ("v-free", "v-active", "v-history", "v-signal", "v-running"):
            store.add_model("BTC", "Baseline", version, base - 20, sample)

        free_dir = tmp_path / "models" / "v-free"
        free_dir.mkdir(parents=True)
        (free_dir / "payload.bin").write_bytes(b"free")
        with store.db:
            store.db.execute(
                """INSERT INTO signals
                (symbol,time,side,probability,offline,price,version,atr)
                VALUES (?,?,?,?,?,?,?,?)""",
                ("BTC", base, "B", 0.8, 0, 100.0, "v-signal", 4.0),
            )

        # A historical activation keeps a deactivated version non-deletable.
        store.activate("BTC", "v-history", base - 10)  # effective at `base`
        store.deactivate("BTC", base)  # sentinel at base + STEP_MS
        clock["now"] = base + STEP_MS

        # A pending version is protected until its activation time arrives.
        store.activate("BTC", "v-active", clock["now"])
        rows = {m["version"]: m for m in store.models(clock["now"])}
        assert rows["v-free"]["deletable"] is True
        assert rows["v-signal"]["deletable"] is False
        assert rows["v-history"]["deletable"] is False
        assert rows["v-active"]["pending"] is True
        assert rows["v-active"]["deletable"] is False

        with pytest.raises(ValueError, match="待接管"):
            await app.handle("delete_model", dict(symbol="BTC", version="v-active"))
        clock["now"] += STEP_MS
        rows = {m["version"]: m for m in store.models(clock["now"])}
        assert rows["v-active"]["active"] is True
        with pytest.raises(ValueError, match="盯盘"):
            await app.handle("delete_model", dict(symbol="BTC", version="v-active"))
        with pytest.raises(ValueError, match="历史"):
            await app.handle("delete_model", dict(symbol="BTC", version="v-history"))
        with pytest.raises(ValueError, match="历史"):
            await app.handle("delete_model", dict(symbol="BTC", version="v-signal"))

        # A running job using the version also blocks deletion and directory cleanup.
        app.jobs.tasks["ETH"] = asyncio.create_task(asyncio.sleep(60))
        app.jobs.state["train:ETH"] = dict(status="running", version="v-running", strategy="Baseline")
        try:
            with pytest.raises(ValueError, match="训练中"):
                await app.handle("delete_model", dict(symbol="BTC", version="v-running"))
            assert (tmp_path / "models" / "v-free").is_dir()
        finally:
            task = app.jobs.tasks.pop("ETH")
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            app.jobs.state.pop("train:ETH", None)

        app.changes(initial=True)
        await app.handle("delete_model", dict(symbol="BTC", version="v-free"))
        assert "v-free" not in [m["version"] for m in store.models(clock["now"])]
        assert not free_dir.exists()
        patch = app.changes()
        assert "models" in patch
        assert "v-free" not in [m["version"] for m in patch["models"]]

        # Unsafe or missing version paths must never touch anything outside models/.
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep", encoding="utf-8")
        store.add_model("BTC", "Baseline", "../outside", clock["now"], sample)
        with pytest.raises(ValueError, match="目录"):
            await app.handle("delete_model", dict(symbol="BTC", version="../outside"))
        assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"
        with pytest.raises(ValueError, match="找不到"):
            await app.handle("delete_model", dict(symbol="BTC", version="missing"))
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_deactivate_cancels_pending_or_schedules_sentinel_end_to_end(tmp_path, monkeypatch):
    base = 100 * STEP_MS
    clock = {"now": base - 10}
    monkeypatch.setattr("btc_select.app.now_ms", lambda: clock["now"])
    app = Desktop(tmp_path)
    try:
        store = app.store
        sample = report()
        store.add_model("BTC", "Baseline", "v1", base - 20, sample)
        store.add_model("BTC", "Baseline", "v2", base - 20, sample)

        # A future pending activation is revoked without creating a tombstone.
        store.activate("BTC", "v1", clock["now"])
        assert store.models(clock["now"])[0]["pending"] is True
        app.changes(initial=True)
        await app.handle("deactivate", dict(symbol="BTC"))
        assert not [row for row in store.timeline("BTC") if row["version"]]
        patch = app.changes()
        assert all(not model["pending"] for model in patch["models"])

        # Activating and deactivating the current model schedules an empty-version tombstone.
        store.activate("BTC", "v1", clock["now"])
        clock["now"] = base
        models = {m["version"]: m for m in store.models(clock["now"])}
        assert models["v1"]["active"] is True
        with store.db:
            store.db.execute(
                """INSERT INTO signals
                (symbol,time,side,probability,offline,price,version,atr)
                VALUES (?,?,?,?,?,?,?,?)""",
                ("BTC", base, "B", 0.95, 0, 100.0, "v1", 4.0),
            )
        assert [s["version"] for s in store.live_signals(base, 70, {"BTC"})] == ["v1"]

        app.changes(initial=True)
        await app.handle("deactivate", dict(symbol="BTC"))
        timeline = store.timeline("BTC")
        assert [row["version"] for row in timeline] == ["v1", ""]
        assert timeline[-1]["time"] == base + STEP_MS
        assert timeline[-1]["strategy"] is None and timeline[-1]["report"] is None
        # The sentinel takes effect only at the next 15-minute close.
        assert {m["version"]: m for m in store.models(base)}["v1"]["active"] is True
        assert {m["version"]: m for m in store.models(base)}["v1"]["deletable"] is False

        clock["now"] = base + STEP_MS
        app.check_boundary(clock["now"])
        patch = app.changes()
        assert "models" in patch
        assert all(not model["active"] for model in patch["models"])
        after = {m["version"]: m for m in store.models(clock["now"])}
        assert after["v1"]["active"] is False and after["v1"]["pending"] is False
        with store.db:
            store.db.execute(
                """INSERT INTO signals
                (symbol,time,side,probability,offline,price,version,atr)
                VALUES (?,?,?,?,?,?,?,?)""",
                ("BTC", base + STEP_MS, "B", 0.95, 0, 100.0, "v1", 4.0),
            )
        assert store.live_signals(clock["now"], 70, {"BTC"}) == []
        with pytest.raises(ValueError, match="没有"):
            await app.handle("deactivate", dict(symbol="BTC"))
    finally:
        await app.close()


def test_replay_deactivated_interval_uses_baseline_preview_without_alerts(tmp_path, monkeypatch):
    store = Store(tmp_path)
    df = history(bars=40)
    ts = close_times(df).tolist()
    store.add_model("BTC", "Baseline", "v1", ts[0] - 1, report())
    store.activate("BTC", "v1", ts[0] - 1)  # active at ts[0]
    store.deactivate("BTC", ts[3] - 1)  # tombstone at ts[3]
    assert [row["version"] for row in store.timeline("BTC")] == ["v1", ""]
    predict_calls = []
    analyze_calls = []

    def fake_predict(frame, symbol, strategy, output):
        predict_calls.append((strategy, len(frame)))
        return frame.assign(
            trend="down",
            prob_B=0.95,
            prob_S=0.95,
            atr_4h=4.0,
        )

    def fake_analyze(frame, symbol, strategy, *, use_czsc=True, params=None):
        analyze_calls.append((strategy, use_czsc, len(frame)))
        return frame.assign(trend="up")

    monkeypatch.setattr("btc_select.ml.training.predict", fake_predict)
    monkeypatch.setattr("btc_select.strategies.loader.analyze", fake_analyze)
    cursor, alerts, _ = replay(
        df,
        "BTC",
        tmp_path,
        store.timeline("BTC"),
        store.thresholds(),
        dict(time=0, trend="flat", sent=False),
        [],
        ts[5],
        True,
    )
    assert predict_calls and predict_calls[0][0] == store.timeline("BTC")[0]["strategy"]
    assert alerts and all(alert[1] < ts[3] for alert in alerts)
    assert analyze_calls == [("Baseline", False, 6)]
    assert cursor == dict(time=ts[5], trend="up", sent=False)
    store.db.close()


@pytest.mark.asyncio
async def test_strategy_overwrite_validation_delete_and_builtin_protection(tmp_path):
    app = Desktop(tmp_path)
    try:
        example = Path(__file__).resolve().parents[2] / "examples/ExampleStrategy.py"
        source = example.read_text(encoding="utf-8")
        name = await app.handle(
            "import_strategy",
            dict(filename="CustomPlugin.py", source=source),
        )
        assert name == "CustomPlugin"
        path = tmp_path / "strategies" / "CustomPlugin.py"
        assert path.read_text(encoding="utf-8") == source
        with pytest.raises(ValueError, match="同名"):
            await app.handle(
                "import_strategy",
                dict(filename="CustomPlugin.py", source=source),
            )
        with pytest.raises(ValueError, match="Python 策略"):
            await app.handle(
                "import_strategy",
                dict(filename="Baseline.py", source=source, overwrite=True),
            )
        # Validation failure during overwrite must leave the existing plugin intact.
        with pytest.raises(ValueError):
            await app.handle(
                "import_strategy",
                dict(filename="CustomPlugin.py", source="def broken(:\n", overwrite=True),
            )
        assert path.read_text(encoding="utf-8") == source

        updated = source + "\n# overwritten safely\n"
        await app.handle(
            "import_strategy",
            dict(filename="CustomPlugin.py", source=updated, overwrite=True),
        )
        assert path.read_text(encoding="utf-8") == updated
        assert sorted(p.name for p in (tmp_path / "strategies").iterdir()) == ["CustomPlugin.py"]

        with pytest.raises(ValueError, match="内置"):
            await app.handle("delete_strategy", dict(name="Baseline"))
        with pytest.raises(ValueError, match="名称"):
            await app.handle("delete_strategy", dict(name="../CustomPlugin"))

        app.jobs.tasks["BTC"] = asyncio.create_task(asyncio.sleep(60))
        app.jobs.state["train:BTC"] = dict(status="paused", strategy="CustomPlugin")
        try:
            with pytest.raises(ValueError, match="训练"):
                await app.handle("delete_strategy", dict(name="CustomPlugin"))
            assert path.is_file()
        finally:
            task = app.jobs.tasks.pop("BTC")
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            app.jobs.state.pop("train:BTC", None)

        app.changes(initial=True)
        await app.handle("delete_strategy", dict(name="CustomPlugin"))
        assert not path.exists()
        assert app.strategies() == list(BUILTIN_STRATEGIES)
        patch = app.changes()
        assert patch["strategies"] == list(BUILTIN_STRATEGIES)
        assert patch["builtinStrategies"] == list(BUILTIN_STRATEGIES)
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_cancel_train_kills_suspended_worker_and_handles_checkpoint(tmp_path):
    app = Desktop(tmp_path)
    path = app.history._feather_path("BTC")
    path.parent.mkdir(parents=True)
    history().to_feather(path)
    app.data["BTC"] = {"count": 120, "status": "synced", "progress": 100, "gaps": 0}
    try:
        await app.handle(
            "train",
            dict(symbol="BTC", strategy="Baseline", trials=100, threads=1),
        )
        async with asyncio.timeout(15):
            while "BTC" not in app.jobs.processes:
                await asyncio.sleep(0.01)
        proc = app.jobs.processes["BTC"]
        await app.handle("pause_train", dict(symbol="BTC"))
        assert "BTC" in app.jobs.suspended
        await app.handle("cancel_train", dict(symbol="BTC"))
        assert "BTC" not in app.jobs.tasks
        assert "BTC" not in app.jobs.processes
        assert "BTC" not in app.jobs.manual
        assert "BTC" not in app.jobs.suspended
        assert proc.returncode is not None
        with pytest.raises(psutil.NoSuchProcess):
            psutil.Process(proc.pid).status()
        job = app.changes(initial=True)["jobs"]["train:BTC"]
        assert job["status"] == "interrupted" and job["resumable"] is True
        version = job["version"]
        version_dir = tmp_path / "models" / version
        assert (version_dir / "checkpoint.json").is_file()

        await app.handle("resume_train", dict(symbol="BTC", threads=1))
        async with asyncio.timeout(15):
            while "BTC" not in app.jobs.processes:
                await asyncio.sleep(0.01)
        proc2 = app.jobs.processes["BTC"]
        await app.handle("cancel_train", dict(symbol="BTC", discard=True))
        assert "BTC" not in app.jobs.tasks
        assert "BTC" not in app.jobs.processes
        assert proc2.returncode is not None
        assert not version_dir.exists()
        assert "train:BTC" not in app.changes(initial=True)["jobs"]
    finally:
        await app.close()
