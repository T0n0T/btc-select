"""Native CPU model portability, preprocessing parity and package verification."""

from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

from btc_select.ml.portable_model import PortableClassifier, SIDE_FILES, save_portable_side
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
