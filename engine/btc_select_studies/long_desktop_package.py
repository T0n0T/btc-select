"""Package the existing frozen BTC long model and reproduce its pre-seal B55 signals."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from btc_select.ml.model_packages import export_model_package, prepare_model_package_import
from btc_select.ml.portable_model import (
    ENSEMBLE_INFERENCE_VERSION,
    INFERENCE_FILE,
    INFERENCE_FORMAT,
    PROBABILITY_ATOL,
    PortableClassifier,
)
from btc_select.ml.signals import first_alerts
from btc_select.ml.training import predict
from btc_select.ml.training_reports import MODEL_ENGINE_VERSION, SCHEMA_VERSION, _runtime_versions
from btc_select.runtime.candles import STEP

from . import long_freeze as freeze
from .trend_state import data

SOURCE_SHA256 = "80e9e2c12e3073685b870ceddad164b81ac3da6b7264db69c218c816a03f95d5"
PRE_SEALED_SHA256 = "e0d9927565697743fe6a11e945d3856895435a9b8a8ec8d3c18aac53179c2c72"
SYMBOL = "BTC"
LABEL_VERSION = "macd-next-open-atr-72h-v1"


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _read_archive(source: Path, reference: Path) -> tuple[dict, dict]:
    """Read data only from the exact supplied archive and check its declared model digests."""
    if source.stat().st_size > 1024 * 1024:
        raise ValueError("Unexpected frozen Long archive size")
    contents = source.read_bytes()
    if hashlib.sha256(contents).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the original macd4h-deep-core12-72hfit-168hnotp-v1 research ZIP")
    root = freeze.FROZEN_LONG_ID
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        spec = json.loads(archive.read(f"{root}/freeze.json"))
        reference.mkdir()

        def model_bytes(name: str) -> bytes:
            member = f"frozen_model/{name}"
            buf = archive.read(f"{root}/{member}")
            if hashlib.sha256(buf).hexdigest() != spec["frozen_model_sha256"][member]:
                raise ValueError(f"Frozen archive SHA-256 mismatch for {member}")
            (reference / name).write_bytes(buf)
            return buf

        original = json.loads(model_bytes(INFERENCE_FILE))
        if (
            original["freeze_id"] != root
            or original["strategy"] != freeze.FROZEN_STRATEGY
            or original["strategy_params"] != freeze.FROZEN_STRATEGY_PARAMS
            or original["feature_columns"] != list(freeze.FROZEN_FEATURES)
            or original["alert_rule"]["prob_threshold"] != freeze.FROZEN_PROB_THRESHOLD
            or tuple(b["seed"] for b in original["boosters"]) != freeze.FROZEN_SEEDS
        ):
            raise ValueError("Frozen archive does not match the fixed strategy, features and B55 rule")
        for seed, member in zip(freeze.FROZEN_SEEDS, original["boosters"], strict=True):
            name = f"model_seed_{seed}.json"
            if name != member["file"] or hashlib.sha256(model_bytes(name)).hexdigest() != member["sha256"]:
                raise ValueError(f"Frozen Booster metadata mismatch for seed {seed}")
    return spec, original


def _write_portable_side(side: Path, original: dict, reference: Path) -> None:
    side.mkdir(parents=True)
    checksums = []
    for i, member in enumerate(original["boosters"], 1):
        (side / f"model_{i}.json").write_bytes((reference / member["file"]).read_bytes())
        checksums.append(member["sha256"])
    cols = original["feature_columns"]
    scaler, verification, cal = (original[key] for key in ("scaler", "verification", "calibration"))
    keep = np.asarray(scaler["keep_mask"], dtype=bool)
    lo = np.asarray(scaler["lo"], dtype=np.float64)[keep]
    hi = np.asarray(scaler["hi"], dtype=np.float64)[keep]
    features = np.asarray(verification["features"], dtype=np.float64)
    transformed = 2.0 * (features[:, keep] - lo) / (hi - lo) - 1.0
    metadata = {
        "format": INFERENCE_FORMAT,
        "format_version": ENSEMBLE_INFERENCE_VERSION,
        "feature_cols": cols,
        "classes": ["0", "1"],
        "iteration_range": [0, 0],
        "mean_probability_boosters": checksums,
        "preprocessing": {
            "type": "minmax-bounds-v1",
            "selected_indices": np.flatnonzero(keep).tolist(),
            "lo": lo.tolist(),
            "hi": hi.tolist(),
            "nonfinite": "skip",
        },
        "calibration": {
            "type": "monotonic-platt-v1",
            "slope": cal["slope"],
            "intercept": cal["intercept"],
            "clip": [1e-5, 1.0 - 1e-5],
        },
        "verification": {
            "inputs": verification["features"],
            "transformed": transformed.tolist(),
            "raw_probability": verification["raw_prob_bag"],
            "probability": verification["cal_prob_bag"],
        },
    }
    _write_json(side / INFERENCE_FILE, metadata)
    actual = PortableClassifier(side).predict_proba(features)[:, 1]
    np.testing.assert_array_equal(actual >= freeze.FROZEN_PROB_THRESHOLD, verification["alert_B55_bag"])


def _read_reference(input_dir: Path, provenance: dict) -> tuple[pd.DataFrame, pd.Timestamp]:
    path = data.isolated(input_dir / "research_only_before_sealed_start.feather")
    if provenance["pre_sealed_archive_sha256"] != PRE_SEALED_SHA256 or data.sha256(path) != PRE_SEALED_SHA256:
        raise ValueError("Expected the same physically isolated pre-seal Feather as the frozen model")
    raw, meta = data.load_research(input_dir)
    stop = pd.Timestamp(provenance["data_end_exclusive_utc"])
    if meta["sealed_start"] != stop or freeze.data_prefix_digest(raw) != provenance["data_prefix"]:
        raise ValueError("Pre-seal history does not match the frozen data boundary and content digest")
    return raw, stop


def score_pre_seal_b55(model_dir: Path, raw: pd.DataFrame, stop: pd.Timestamp) -> pd.DataFrame:
    """Use the desktop's saved-model scoring and trend deduplication without a live timeline."""
    raw = data.validate_history(raw, stop)
    scored = predict(raw, SYMBOL, freeze.FROZEN_STRATEGY, model_dir)
    closes = scored["date"] + STEP
    exact = closes.eq(closes.dt.floor("4h"))
    if scored["prob_S"].notna().any() or scored.loc[~exact, "prob_B"].notna().any():
        raise ValueError("Unexpected S or off-4h candidate probabilities")
    # Apply the same continuous eligibility gate as desktop alerts before selecting 4h closes.
    b55 = first_alerts(scored, "B", freeze.FROZEN_PROB_THRESHOLD)
    mask = exact & closes.lt(stop)
    return pd.DataFrame({
        "decision_utc": closes.loc[mask],
        "signal_bar_close": scored.loc[mask, "close"],
        "enter_long": scored.loc[mask, "enter_long"],
        "alert_eligible_B": scored.loc[mask, "alert_eligible_B"],
        "p_B": scored.loc[mask, "prob_B"],
        "alert_B55": b55.loc[mask],
    }).reset_index(drop=True)


def compare_b55(decisions: pd.DataFrame, reference: pd.DataFrame) -> float:
    np.testing.assert_array_equal(pd.DatetimeIndex(decisions["decision_utc"]), reference.index)
    for col in ("enter_long", "alert_eligible_B", "alert_B55"):
        np.testing.assert_array_equal(decisions[col], reference[col])
    actual, expected = decisions["p_B"].to_numpy(), reference["p_B"].to_numpy()
    np.testing.assert_allclose(actual, expected, atol=PROBABILITY_ATOL, rtol=0)
    valid = np.isfinite(expected)
    return float(np.max(np.abs(actual[valid] - expected[valid]), initial=0.0))


def _replay_summary(decisions: pd.DataFrame, error: float) -> dict[str, Any]:
    winners = decisions.loc[decisions["alert_B55"]]
    return {
        "decisions": len(decisions),
        "scored_candidates": int(decisions["p_B"].notna().sum()),
        "alerts": len(winners),
        "max_probability_error": error,
        "recent_alerts": [
            {
                "decision_utc": row.decision_utc.isoformat(),
                "probability": row.p_B,
                "price": row.signal_bar_close,
            }
            for row in winners.tail(12).itertuples(index=False)
        ],
    }


def convert_frozen_long(source: Path, output: Path, *, input_dir: Path | None = None) -> dict[str, Any]:
    output = data.isolated(output)
    if not output.name.endswith(".btcmodel.zip") or output.exists():
        raise ValueError("Choose a new .btcmodel.zip output file")
    with TemporaryDirectory(prefix="btc-select-frozen-long-") as temp:
        root = Path(temp)
        reference = root / "frozen_model"
        spec, original = _read_archive(data.isolated(source), reference)
        version, strategy, cols = original["freeze_id"], original["strategy"], original["feature_columns"]
        model_dir = root / "models" / version
        _write_portable_side(model_dir / "side_B", original, reference)
        range_ = spec["data_prefix"]
        provenance = {
            "source_zip_sha256": SOURCE_SHA256,
            "source_git_head": spec["git_head"],
            "source_packages": spec["packages"],
            "frozen_model_sha256": spec["frozen_model_sha256"],
            "training_audit": spec["training_audit"],
            "pre_sealed_archive_sha256": spec["pre_sealed_archive_sha256"],
            "data_end_exclusive_utc": spec["data_end_exclusive_utc"],
            "data_prefix": range_,
        }
        offline_b55 = {
            "alert_rule": original["alert_rule"],
            "seeds": original["seeds"],
            "calibration": original["calibration"],
            "xgb_params": original["xgb_params"],
            "label": {
                **original["train_label_spec"],
                "entry_fill": "next_15m_open",
                "stop_fill": "worse_open_on_gap",
                "same_bar_priority": "stop_first",
                "positive": "net_return_gt_zero",
                "round_trip_cost": spec["execution_exit_spec"]["round_trip_cost"],
            },
            "independent_execution_study": spec["execution_exit_spec"],
            "provenance": provenance,
        }
        common = {
            "schema_version": SCHEMA_VERSION,
            "model_version": version,
            "engine_version": MODEL_ENGINE_VERSION,
            "symbol": SYMBOL,
            "strategy": strategy,
            "params": original["strategy_params"],
            "use_czsc": False,
            "versions": _runtime_versions(),
            "research_only": True,
            "label_version": LABEL_VERSION,
        }
        _write_json(model_dir / "manifest.json", {
            **common,
            "sides": {
                "B": {"status": "trained", "model_file": "side_B/inference.json", "features": cols},
                "S": {"status": "insufficient"},
            },
        })
        if input_dir is not None:
            raw, stop = _read_reference(input_dir, provenance)
            decisions = score_pre_seal_b55(model_dir, raw, stop)
            expected = freeze.score_frozen_long_frame(raw, reference)
            error = compare_b55(decisions, expected.loc[expected.index < stop])
            offline_b55["reference_replay"] = _replay_summary(decisions, error)

        _write_json(model_dir / "report.json", {
            **common,
            "feature_columns": cols,
            "data_range": {
                "start": range_["start_utc"], "end": range_["last_bar_open_utc"],
                "total_bars": range_["rows"], "sealed_start": spec["data_end_exclusive_utc"],
            },
            "details": "仅用于复核冻结模型的 B55 历史评分。封存未验收，空头未训练。",
            "sides": {
                "B": {
                    "chosen_window": "full", "fit_samples": spec["training_audit"]["train_n"],
                    "calibration_samples": original["calibration"]["oof_n"],
                    "sealed_candidates": 0,
                },
                "S": {"chosen_window": None, "fit_samples": 0, "calibration_samples": 0, "sealed_candidates": 0},
            },
            "sealed_test": {"status": "skipped", "reason": "frozen_research_package"},
            "metrics": {"B": {}, "S": {}},
            "offline_b55": offline_b55,
        })
        created = int(pd.Timestamp(spec["frozen_at_utc"]).timestamp() * 1000)
        return export_model_package(
            root=root, symbol=SYMBOL, version=version,
            record={"strategy": strategy, "created": created}, destination=output,
        )


def replay_frozen_package(package: Path, input_dir: Path) -> pd.DataFrame:
    with TemporaryDirectory(prefix="btc-select-frozen-replay-") as temp:
        staged = Path(temp)
        info = prepare_model_package_import(data.isolated(package), staged)
        report = info["report"]
        provenance = (report.get("offline_b55") or {}).get("provenance", {})
        if (
            info["version"] != freeze.FROZEN_LONG_ID
            or info["strategy"] != freeze.FROZEN_STRATEGY
            or info["symbol"] != SYMBOL
            or provenance.get("source_zip_sha256") != SOURCE_SHA256
        ):
            raise ValueError("Expected the importable frozen BTC Long model")
        raw, stop = _read_reference(input_dir, provenance)
        return score_pre_seal_b55(staged / "model", raw, stop)
