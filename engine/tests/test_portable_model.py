"""Native CPU model portability, preprocessing parity and package verification."""

import hashlib
import json
import zipfile
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from xgboost import Booster, DMatrix, train

from btc_select.ml.portable_model import (
    ENSEMBLE_INFERENCE_VERSION, SIDE_FILES, PortableClassifier, save_portable_side,
)
from btc_select.ml.training import DEFAULT_XGB_PARAMS, _MonotonicPlattCalibrator, _train_freqai_xgb


def make_side(directory: Path, work: Path):
    x = np.arange(96, dtype=np.float64)
    frame = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=len(x), freq="15min", tz="UTC"),
        "%-a": np.sin(x / 5), "%-constant": 4.0, "%-b": x,
        "target": (x % 7 < 3).astype(float),
    })
    cols = ["%-a", "%-constant", "%-b"]
    model, dk, adapter, _ = _train_freqai_xgb(
        frame, pair="BTC/USDT", label_col="target", feature_cols=cols,
        xgb_params={**DEFAULT_XGB_PARAMS, "n_estimators": 8, "max_depth": 2}, threads=1,
        user_data_dir=work, identifier="portable-test",
    )
    calibrator = _MonotonicPlattCalibrator(adapter, slope=1.3, intercept=-0.2)
    save_portable_side(
        directory, model=model.model, pipeline=dk.feature_pipeline,
        calibrator=calibrator, feature_cols=cols, samples=frame,
    )
    return frame[cols], calibrator, model, dk


@lru_cache(maxsize=1)
def portable_test_files():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        side = root / "side"
        make_side(side, root / "work")
        return {f"model/side_B/{name}": (side / name).read_bytes() for name in SIDE_FILES}


def test_native_json_preserves_freqai_probabilities_and_scaling(tmp_path):
    side = tmp_path / "side"
    frame, reference, _, dk = make_side(side, tmp_path / "work")
    actual = PortableClassifier(side)
    assert actual.indices == [0, 2]  # Constant feature filtering must survive serialization.
    assert {p.name for p in side.iterdir()} == set(SIDE_FILES)
    np.testing.assert_allclose(actual.predict_proba(frame), reference.predict_proba(frame), atol=1e-6)
    cases = frame.iloc[[0, 1, 95]].copy()
    cases.iloc[0, 0] = np.nan
    cases.iloc[1, 2] = np.inf
    cases.iloc[2, 2] = -1000.0
    np.testing.assert_allclose(actual.predict_proba(cases), reference.predict_proba(cases), atol=1e-6)
    cleaned = cases.replace([np.inf, -np.inf], np.nan).fillna(0)
    transformed, _, _ = dk.feature_pipeline.transform(cleaned, outlier_check=True)
    np.testing.assert_allclose(actual.transform(cases), transformed, atol=1e-12)
    assert actual.predict_proba(frame.iloc[:0]).shape == (0, 2)
    # DataFrame column order may differ, the saved training order remains authoritative.
    np.testing.assert_allclose(actual.predict_proba(frame[frame.columns[::-1]]), actual.predict_proba(frame))


@pytest.mark.parametrize("change", ["probability", "scaler", "classes", "format", "indices", "nonfinite"])
def test_invalid_or_inconsistent_numeric_state_is_rejected(tmp_path, change):
    side = tmp_path / "side"
    make_side(side, tmp_path / "work")
    path = side / "inference.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    if change == "probability":
        meta["verification"]["probability"][0] += 0.1
    elif change == "scaler":
        meta["preprocessing"]["scale"][0] *= 2
    elif change == "classes":
        meta["classes"] = ["1", "0"]
    elif change == "format":
        meta["format_version"] = 999
    elif change == "indices":
        meta["preprocessing"]["selected_indices"] = [0, 99999]
    else:
        meta["preprocessing"]["offset"][0] = float("nan")
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="格式|一致性|类别|索引|JSON"):
        PortableClassifier(side)


def test_pickle_payload_is_never_deserialized(tmp_path):
    import pickle

    marker = tmp_path / "executed.txt"

    class Payload:
        def __reduce__(self):
            return eval, (f"__import__('pathlib').Path({str(marker)!r}).write_text('bad')",)

    side = tmp_path / "side"
    make_side(side, tmp_path / "work")
    (side / "model.json").write_bytes(pickle.dumps(Payload()))
    with pytest.raises(ValueError, match="JSON"):
        PortableClassifier(side)
    assert not marker.exists()


@pytest.fixture
def ensemble_files(tmp_path):
    rng = np.random.default_rng(2026)
    X = rng.normal(size=(80, 3))
    lo, hi = np.array([-0.3, -0.5]), np.array([1.1, 2.2])
    transformed = 2.0 * (X[:, [0, 2]] - lo) / (hi - lo) - 1
    probes = transformed[:8]
    matrix = DMatrix(probes, nthread=1)
    checksums = []
    predictions = []
    prefix = "model/side_B/"
    files = {}
    for i in (1, 2):
        full = DMatrix(transformed, label=(transformed[:, i - 1] > 0).astype(int), nthread=1)
        bst: Booster = train({"objective": "binary:logistic", "nthread": 1, "max_depth": 2}, full, 5)
        path = tmp_path / f"model_{i}.json"
        bst.save_model(path)
        contents = path.read_bytes()
        files[prefix + path.name] = contents
        checksums.append(hashlib.sha256(contents).hexdigest())
        predictions.append(bst.predict(matrix).astype(np.float64))
    raw = np.mean(predictions, axis=0)
    assert np.any(predictions[0] != predictions[1])
    phat = expit(1.3 * logit(np.clip(raw, 1e-5, 1 - 1e-5)) - 0.2)
    metadata = {
        "format": "btc-select-xgboost-cpu",
        "format_version": ENSEMBLE_INFERENCE_VERSION,
        "feature_cols": ["%-a", "%-unused", "%-b"],
        "classes": ["0", "1"],
        "iteration_range": [0, 0],
        "mean_probability_boosters": checksums,
        "preprocessing": {
            "type": "minmax-bounds-v1", "selected_indices": [0, 2],
            "lo": lo.tolist(), "hi": hi.tolist(), "nonfinite": "skip",
        },
        "calibration": {
            "type": "monotonic-platt-v1", "slope": 1.3, "intercept": -0.2, "clip": [1e-5, 1 - 1e-5],
        },
        "verification": {
            "inputs": X[:8].tolist(), "transformed": probes.tolist(),
            "raw_probability": raw.tolist(), "probability": phat.tolist(),
        },
    }
    files[prefix + "inference.json"] = json.dumps(metadata).encode("utf-8")
    return files, X[:8], phat


@pytest.mark.asyncio
async def test_portable_ensemble_import_export_and_missing_input_policy(tmp_path, ensemble_files):
    from test_desktop import _build_model_package

    from btc_select.app import Desktop

    files, X, expected = ensemble_files
    original = _build_model_package(
        tmp_path / "ensemble.zip",
        omit=("model/side_B/model.json",),
        file_overrides=files,
        package_patch={"inference_version": ENSEMBLE_INFERENCE_VERSION},
        report_patch={"metrics": {"B": {}, "S": {}}, "sealed_test": {"status": "skipped"}},
    )
    app = Desktop(tmp_path / "app")
    try:
        imported = await app.handle("import_model", {"path": str(original)})
        version = imported["version"]
        assert not imported["warnings"]
        await app.handle("activate", {"symbol": "BTC", "version": version})
        pending = next(m for m in app.store.models(0) if m["version"] == version)
        assert pending["pending"] and not pending["active"]
        effective = app.store.db.execute(
            "SELECT time FROM activations WHERE symbol='BTC' AND version=?", (version,)
        ).fetchone()[0]
        active = next(m for m in app.store.models(effective) if m["version"] == version)
        assert active["active"] and not active["pending"]
        app.store.commit_bars(
            "BTC",
            {"time": effective, "trend": "down", "sent": True},
            [("BTC", effective, "B", 0.61, 0, 85000.0, version, 1200.0)],
            [],
        )
        assert [s["version"] for s in app.store.live_signals(effective, 55, {"BTC"})] == [version]
        assert app.store.live_signals(effective, 65, {"BTC"}) == []
        app.store.deactivate("BTC", effective)
        deact_time = effective + 900_000
        assert app.store.live_signals(deact_time, 55, {"BTC"}) == []
        directory = app.root / "models" / version
        classifier = PortableClassifier(directory / "side_B")
        np.testing.assert_array_equal(classifier.predict_proba(X)[:, 1], expected)
        invalid = X.copy()
        invalid[0, 1], invalid[1, 0], invalid[2, 2] = np.nan, np.inf, -np.inf
        p = classifier.predict_proba(invalid)
        assert np.isnan(p[:3]).all()
        np.testing.assert_array_equal(p[3:, 1], expected[3:])
        assert classifier.predict_proba(X[:0]).shape == (0, 2)

        exported = await app.handle("export_model", {"symbol": "BTC", "version": version})
        with zipfile.ZipFile(exported["path"]) as zip_:
            assert json.loads(zip_.read("package.json"))["inference_version"] == ENSEMBLE_INFERENCE_VERSION
            manifest_files = {"package.json", "model/manifest.json", "model/report.json"}
            assert set(zip_.namelist()) == set(files) | manifest_files
            assert all(zip_.read(name) == buf for name, buf in files.items())
    finally:
        await app.close()


@pytest.mark.parametrize("case", ["missing", "tampered", "extra", "legacy_header", "dimensions", "objective"])
def test_ensemble_rejects_inconsistent_members_or_header(tmp_path, ensemble_files, case):
    from test_desktop import _build_model_package

    from btc_select.ml.model_packages import prepare_model_package_import

    files, X, _ = ensemble_files
    member = "model/side_B/model_2.json"
    omit = ("model/side_B/model.json",)
    inference_version = ENSEMBLE_INFERENCE_VERSION
    if case == "missing":
        omit += (member,)
    elif case == "tampered":
        # The outer ZIP lists the modified hash. The side still contains the original hash.
        files[member] += b" "
    elif case == "extra":
        files["model/side_B/model_3.json"] = files[member]
    elif case == "legacy_header":
        inference_version = 1
    elif case in {"dimensions", "objective"}:
        features = X if case == "dimensions" else X[:, :2]
        matrix = DMatrix(features, label=np.arange(len(X)) % 2, nthread=1)
        obj = "binary:logistic" if case == "dimensions" else "reg:squarederror"
        bst = train({"objective": obj, "nthread": 1}, matrix, 2)
        path = tmp_path / "replacement.json"
        bst.save_model(path)
        files[member] = path.read_bytes()
        meta_path = "model/side_B/inference.json"
        metadata = json.loads(files[meta_path])
        metadata["mean_probability_boosters"][1] = hashlib.sha256(files[member]).hexdigest()
        files[meta_path] = json.dumps(metadata).encode()

    source = _build_model_package(
        tmp_path / "invalid.zip",
        omit=omit,
        file_overrides=files,
        package_patch={"inference_version": inference_version},
    )
    with pytest.raises(ValueError, match="缺少必要文件|SHA-256|多余文件|推理版本|特征数量|二分类"):
        prepare_model_package_import(source, tmp_path / "staged")


def test_cross_platform_package_exchange(tmp_path):
    """CI exchanges actual packages between Windows and Linux in both directions."""
    import os

    from test_desktop import _build_model_package
    from btc_select.ml.model_packages import prepare_model_package_import

    source = _build_model_package(tmp_path / "native.btcmodel.zip", version="portable-exchange")
    prepared = prepare_model_package_import(source, tmp_path / "local-import")
    assert prepared["version"] == "portable-exchange"
    destination = os.environ.get("BTC_SELECT_PORTABILITY_EXPORT")
    if destination:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source.read_bytes())
    incoming = os.environ.get("BTC_SELECT_PORTABILITY_INPUT")
    if incoming:
        packages = sorted(Path(incoming).glob("*.btcmodel.zip"))
        assert len(packages) >= 2, "Expected packages generated on both Windows and Linux"
        for index, package in enumerate(packages):
            result = prepare_model_package_import(package, tmp_path / f"foreign-import-{index}")
            assert result["version"] == "portable-exchange"


@pytest.mark.asyncio
async def test_import_and_activation_reject_prediction_drift_and_old_packages(tmp_path):
    from test_desktop import _build_model_package, _portable_test_files
    from btc_select.app import Desktop

    app = Desktop(tmp_path / "app")
    try:
        old = _build_model_package(tmp_path / "old.zip", package_patch={"format_version": 1})
        with pytest.raises(ValueError, match="格式版本"):
            await app.handle("import_model", {"path": str(old)})
        meta = json.loads(_portable_test_files()["model/side_B/inference.json"])
        meta["verification"]["probability"][0] += 0.1
        drifting = _build_model_package(
            tmp_path / "drifting.zip",
            file_overrides={"model/side_B/inference.json": json.dumps(meta).encode("utf-8")},
        )
        with pytest.raises(ValueError, match="预测一致性"):
            await app.handle("import_model", {"path": str(drifting)})
        assert app.store.models(0) == []
        assert not list((app.root / "models").glob(".btcmodel-*"))
        good = _build_model_package(tmp_path / "good.zip")
        await app.handle("import_model", {"path": str(good)})
        await app.handle("activate", {"symbol": "BTC", "version": "v-package"})
        with app.store.db:
            app.store.db.execute("DELETE FROM activations")
        path = app.root / "models" / "v-package" / "side_B" / "inference.json"
        path.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="预测一致性"):
            await app.handle("activate", {"symbol": "BTC", "version": "v-package"})
        assert app.store.db.execute("SELECT count(*) FROM activations").fetchone()[0] == 0
    finally:
        await app.close()
