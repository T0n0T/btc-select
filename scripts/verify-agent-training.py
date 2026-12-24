"""Run a real isolated installed-app model lifecycle using a supplied OHLCV copy.

Run with the package's Python. The output directory must be new. Existing
application data is never opened: the supplied history is copied into an
isolated desktop data directory, the offline model CLI trains and packages a
model without touching any real user directory, and Desktop import/activation
is exercised only against that isolated data directory.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

FEATHER_NAME = "BTC_USDT_USDT-15m-futures.feather"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=900)
    return parser.parse_args()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


async def verify(args):
    engine = args.engine.resolve()
    sys.path.insert(0, str(engine))
    from btc_select.app import Desktop
    from btc_select.runtime.jobs import now_ms

    root = args.output.resolve()
    if root.exists():
        raise ValueError("Output must be a new directory, to preserve existing data")
    root.mkdir(parents=True)
    started = time.monotonic()
    timeline = []

    def record(event, **data):
        timeline.append(
            {"event": event, "seconds": round(time.monotonic() - started, 3), **data}
        )
        print(event, json.dumps(data, ensure_ascii=False), flush=True)
        write_json(root / "verification-timeline.json", timeline)

    if not args.history.is_file():
        raise FileNotFoundError(f"History fixture not found: {args.history}")
    example = engine.parent / "examples" / "agent-experiment.json"
    if not example.is_file():
        raise FileNotFoundError(f"Packaged example config not found: {example}")

    app_root = root / "app"
    futures = app_root / "data" / "futures"
    futures.mkdir(parents=True)
    shutil.copyfile(args.history, futures / FEATHER_NAME)

    environment = {
        **os.environ,
        "BTC_SELECT_DATA": str(app_root),
        "BTC_SELECT_ENGINE": str(engine),
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
    }
    environment.pop("BTC_SELECT_GRANT", None)
    timeout = max(60, int(args.timeout))

    def cli(*commands, expected=0):
        response = subprocess.run(
            [str(args.cli), *commands, "--json"],
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        try:
            payload = json.loads(response.stdout)
        except json.JSONDecodeError as error:
            raise AssertionError(
                (commands, response.returncode, response.stdout[:500], response.stderr[:500])
            ) from error
        assert response.returncode == expected, (commands, response.returncode, payload)
        assert payload.get("ok") is (expected == 0), (commands, payload)
        return payload.get("result") if expected == 0 else payload.get("error")

    strategies = cli("model", "strategies")
    builtin = strategies.get("builtin_strategies") or []
    assert "Baseline" in builtin, builtin
    record("strategies_listed", count=len(builtin))

    snapshot_dir = root / "snapshot"
    snapshot = cli(
        "model",
        "snapshot",
        "--symbol",
        "BTC",
        "--out",
        str(snapshot_dir),
        "--data-dir",
        str(app_root),
        "--sealed-days",
        "365",
    )
    assert Path(snapshot["feather"]).is_file(), snapshot
    assert snapshot["research_only"] is True, snapshot
    assert snapshot["rows"] > 0 and snapshot["source_rows"] > snapshot["rows"], snapshot
    snapshot_manifest = json.loads(
        (snapshot_dir / "snapshot.json").read_text(encoding="utf-8")
    )
    assert snapshot_manifest["sha256"] == snapshot["sha256"], snapshot_manifest
    record(
        "snapshot_created",
        rows=snapshot["rows"],
        source_rows=snapshot["source_rows"],
        sealed_start_utc=snapshot["sealed_start_utc"],
        sha256=snapshot["sha256"],
    )

    causality = cli(
        "model",
        "check-causality",
        "--strategy",
        "Baseline",
        "--input",
        str(snapshot_dir),
        "--symbol",
        "BTC",
        "--no-czsc",
        "--checks",
        "2",
    )
    assert causality["passed"] is True, causality
    record(
        "causality_checked",
        feature_count=causality["feature_count"],
        checked_bars=len(causality["checked_bars"]),
    )

    validated = cli("model", "validate", "--config", str(example))
    assert validated["valid"] is True, validated
    record("config_validated", strategy=validated["strategy"])

    stage1_dir = root / "stage1"
    stage1 = cli(
        "model",
        "train",
        "--symbol",
        "BTC",
        "--input",
        str(snapshot_dir),
        "--output",
        str(stage1_dir),
        "--config",
        str(example),
        "--version",
        "installed-research",
        "--research-only",
        "--threads",
        "1",
    )
    assert stage1["research_only"] is True and stage1["frozen_mode"] is False, stage1
    stage1_report_path = Path(stage1["report_path"])
    stage1_report = json.loads(stage1_report_path.read_text(encoding="utf-8"))
    assert stage1_report["mode"] == "research", stage1_report.get("mode")
    assert stage1_report["research_only"] is True, stage1_report.get("research_only")
    assert stage1_report["sealed_test"]["status"] == "not_evaluated", stage1_report["sealed_test"]
    selection = stage1_report.get("selection")
    assert isinstance(selection, dict) and selection.get("chosen_window"), selection
    assert stage1_report.get("feature_columns"), stage1_report.get("feature_columns")
    assert not (stage1_dir / "manifest.json").exists(), "research-only must not export a model"
    record(
        "stage1_research_completed",
        report=str(stage1_report_path),
        feature_count=len(stage1_report["feature_columns"]),
        chosen_window=selection["chosen_window"],
        common_folds=stage1_report["rolling_validation"]["common_fold_indices"],
    )

    stage2_dir = root / "stage2"
    package = root / "installed-model.btcmodel.zip"
    stage2 = cli(
        "model",
        "train",
        "--symbol",
        "BTC",
        "--input",
        str(app_root),
        "--output",
        str(stage2_dir),
        "--config",
        str(example),
        "--version",
        "installed-frozen",
        "--frozen-from",
        str(stage1_report_path),
        "--package",
        str(package),
        "--threads",
        "1",
    )
    assert stage2["frozen_mode"] is True and stage2["research_only"] is False, stage2
    stage2_report = json.loads(Path(stage2["report_path"]).read_text(encoding="utf-8"))
    assert stage2_report["mode"] == "frozen", stage2_report.get("mode")
    assert stage2_report["frozen"] is True, stage2_report.get("frozen")
    assert stage2_report["sealed_test"]["status"] == "evaluated", stage2_report["sealed_test"]
    frozen_selection = stage2_report["selection"]
    assert frozen_selection["frozen"] is True, frozen_selection
    assert frozen_selection["chosen_window"] == selection["chosen_window"], frozen_selection
    assert frozen_selection["chosen_use_czsc"] == selection["chosen_use_czsc"], frozen_selection
    assert stage2_report["feature_columns"] == stage1_report["feature_columns"]
    assert stage2_report["label_version"] == stage1_report["label_version"]
    package_info = stage2["package"]
    assert isinstance(package_info, dict) and package.is_file(), package_info
    record(
        "stage2_frozen_packaged",
        report=str(stage2["report_path"]),
        version=stage2["version"],
        package=str(package),
        size=package_info["size"],
        sha256=package_info["sha256"],
    )

    replay_csv = root / "replay.csv"
    verified = cli(
        "model",
        "verify",
        "--package",
        str(package),
        "--input",
        str(app_root),
        "--replay-out",
        str(replay_csv),
        "--tier",
        "55",
    )
    assert verified["verified"] is True, verified
    assert verified["symbol"] == "BTC", verified
    assert verified["version"] == "installed-frozen", verified
    assert verified["trained_sides"], verified
    assert replay_csv.is_file(), replay_csv
    record(
        "package_verified",
        version=verified["version"],
        strategy=verified["strategy"],
        trained_sides=verified["trained_sides"],
        feature_count=verified["feature_count"],
        sha256=verified["sha256"],
    )

    app = Desktop(app_root)
    try:
        imported = await app.import_model(package)
        assert imported["symbol"] == "BTC", imported
        assert imported["version"] == "installed-frozen", imported
        assert imported["strategy"] == "Baseline", imported
        models = app.store.models(now_ms())
        imported_model = next(
            model for model in models if model["version"] == imported["version"]
        )
        assert not imported_model["active"] and not imported_model["pending"], imported_model
        assert not app.store.db.execute("SELECT * FROM activations").fetchall()
        await app.handle("activate", {"symbol": "BTC", "version": imported["version"]})
        activated = next(
            model
            for model in app.store.models(now_ms())
            if model["version"] == imported["version"]
        )
        assert activated["pending"] or activated["active"], activated
        record(
            "desktop_import_manual_activation",
            version=imported["version"],
            strategy=imported["strategy"],
            warnings=list(imported.get("warnings") or []),
            pending=activated["pending"],
            active=activated["active"],
        )
    finally:
        await app.close()

    write_json(
        root / "verification-result.json",
        {
            "status": "passed",
            "snapshot_sha256": snapshot["sha256"],
            "research_report": str(stage1_report_path),
            "package": str(package),
            "package_sha256": verified["sha256"],
            "version": imported["version"],
            "strategy": imported["strategy"],
            "trained_sides": verified["trained_sides"],
        },
    )


if __name__ == "__main__":
    asyncio.run(verify(parse_args()))
