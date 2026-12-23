"""CPU XGBoost inference using native JSON and explicit numeric preprocessing."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from xgboost import Booster, DMatrix

INFERENCE_FORMAT = "btc-select-xgboost-cpu"
INFERENCE_VERSION = 1
ENSEMBLE_INFERENCE_VERSION = 2
SUPPORTED_INFERENCE_VERSIONS = (INFERENCE_VERSION, ENSEMBLE_INFERENCE_VERSION)
INFERENCE_FILE = "inference.json"
BOOSTER_FILE = "model.json"
SIDE_FILES = (INFERENCE_FILE, BOOSTER_FILE)
MAX_BOOSTERS = 8
PROBABILITY_ATOL = 1e-6
MAX_FEATURES = 8192
MAX_PROBES = 64


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError("模型推理文件不能是符号链接")
    if not path.is_file():
        raise ValueError(f"缺少可移植模型文件：{path.name}")
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError(f"可移植模型 JSON 文件过大：{path.name}")
    def reject(value):
        raise ValueError(f"可移植模型包含非有限数值：{value}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"可移植模型 JSON 无效：{path.name}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"可移植模型 JSON 顶层必须为对象：{path.name}")
    return value


def _booster_files(meta: dict[str, Any]) -> tuple[tuple[str, str | None], ...]:
    version = meta.get("format_version")
    if (
        meta.get("format") != INFERENCE_FORMAT
        or type(version) is not int
        or version not in SUPPORTED_INFERENCE_VERSIONS
    ):
        raise ValueError("不支持的可移植模型推理格式版本，请使用兼容版本的 BTC Select")
    if version == INFERENCE_VERSION:
        return ((BOOSTER_FILE, None),)
    checksums = meta.get("mean_probability_boosters")
    if (
        not isinstance(checksums, list)
        or not 2 <= len(checksums) <= MAX_BOOSTERS
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in checksums)
    ):
        raise ValueError("可移植模型的集成成员校验和列表无效")
    return tuple((f"model_{i}.json", value) for i, value in enumerate(checksums, 1))


def portable_side_layout(directory: Path) -> tuple[int, tuple[str, ...]]:
    """Derive the closed set of allowed files without loading any native model."""
    meta = _read_json(directory / INFERENCE_FILE)
    models = _booster_files(meta)
    return meta["format_version"], (INFERENCE_FILE, *(name for name, _ in models))


def _vector(value: Any, size: int, label: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"可移植模型 {label} 长度无效")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        raise ValueError(f"可移植模型 {label} 必须是数值")
    try:
        result = np.asarray(value, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError(f"可移植模型 {label} 包含超出范围的数值") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"可移植模型 {label} 包含非有限数值")
    return result


class PortableClassifier:
    """Apply the saved feature transform and Platt calibration to CPU probabilities."""

    classes_ = np.array([0, 1], dtype=np.int64)

    def __init__(self, directory: Path):
        directory = Path(directory)
        self.metadata = meta = _read_json(directory / INFERENCE_FILE)
        files = _booster_files(meta)
        self.ensemble = meta["format_version"] == ENSEMBLE_INFERENCE_VERSION
        cols = meta.get("feature_cols")
        if (
            not isinstance(cols, list) or not 0 < len(cols) <= MAX_FEATURES
            or any(not isinstance(c, str) or not c for c in cols)
            or len(set(cols)) != len(cols)
        ):
            raise ValueError("可移植模型特征列表无效")
        self.feature_cols = cols
        preprocess = meta.get("preprocessing")
        expected_type = "minmax-bounds-v1" if self.ensemble else "variance-minmax-v1"
        if not isinstance(preprocess, dict) or preprocess.get("type") != expected_type:
            raise ValueError("不支持的可移植模型特征处理方式")
        indices = preprocess.get("selected_indices")
        if (
            not isinstance(indices, list) or not indices
            or any(type(i) is not int or not 0 <= i < len(cols) for i in indices)
            or indices != sorted(set(indices))
        ):
            raise ValueError("可移植模型特征筛选索引无效")
        self.indices = indices
        if self.ensemble:
            self.lo = _vector(preprocess.get("lo"), len(indices), "lo")
            hi = _vector(preprocess.get("hi"), len(indices), "hi")
            with np.errstate(over="ignore"):
                self.span = hi - self.lo
            if (
                (self.span <= 0).any()
                or not np.isfinite(self.span).all()
                or preprocess.get("nonfinite") != "skip"
            ):
                raise ValueError("可移植模型缩放或缺失值规则无效")
        else:
            self.scale = _vector(preprocess.get("scale"), len(indices), "scale")
            self.offset = _vector(preprocess.get("offset"), len(indices), "offset")
            if (self.scale <= 0).any() or preprocess.get("nonfinite") != "zero":
                raise ValueError("可移植模型缩放或缺失值规则无效")
        calibration = meta.get("calibration")
        if not isinstance(calibration, dict) or calibration.get("type") != "monotonic-platt-v1":
            raise ValueError("不支持的可移植模型校准方式")
        params = _vector([calibration.get("slope"), calibration.get("intercept")], 2, "校准参数")
        self.slope, self.intercept = params
        if self.slope <= 0 or calibration.get("clip") != [1e-5, 1.0 - 1e-5]:
            raise ValueError("可移植模型单调校准参数无效")
        if meta.get("classes") != ["0", "1"]:
            raise ValueError("可移植模型类别映射无效")
        iterations = meta.get("iteration_range")
        if (
            not isinstance(iterations, list) or len(iterations) != 2
            or any(type(i) is not int or i < 0 for i in iterations)
            or iterations[0] != 0
        ):
            raise ValueError("可移植模型迭代范围无效")
        self.iterations = tuple(iterations)
        self.boosters = tuple(self._load_booster(directory / name, sha) for name, sha in files)
        self._verify()

    def _load_booster(self, model_path: Path, checksum: str | None) -> Booster:
        _read_json(model_path)  # Require native JSON, never a Python serialized object.
        if checksum is not None and hashlib.sha256(model_path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"集成成员 SHA-256 不匹配：{model_path.name}")
        try:
            booster = Booster(params={"device": "cpu", "nthread": 1})
            booster.load_model(model_path)
            booster.set_param({"device": "cpu", "nthread": 1})
            config = json.loads(booster.save_config())["learner"]
            if config["objective"]["name"] != "binary:logistic":
                raise ValueError("可移植模型仅支持二分类概率模型")
            if booster.num_features() != len(self.indices):
                raise ValueError("可移植模型特征数量与 Booster 不一致")
            rounds = booster.num_boosted_rounds()
            if self.iterations[1] > rounds or (self.ensemble and not rounds):
                raise ValueError("可移植模型迭代范围超出 Booster")
            return booster
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"当前 CPU 环境无法加载 XGBoost 原生模型：{exc}") from exc

    def transform(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_cols].to_numpy(dtype=np.float64)
        else:
            X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_cols):
            raise ValueError("可移植模型输入特征数量不匹配")
        if self.ensemble:
            valid = np.isfinite(X).all(axis=1)
            selected = np.full((len(X), len(self.indices)), np.nan, dtype=np.float64)
            # Preserve the operation order from the frozen fit, including near tree split boundaries.
            with np.errstate(over="ignore", invalid="ignore"):
                selected[valid] = 2.0 * (X[valid][:, self.indices] - self.lo) / self.span - 1.0
            return selected
        # FreqAI filter_features replaces NaN and +/-inf with zero before scaling.
        selected = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)[:, self.indices].copy()
        selected *= self.scale
        selected += self.offset
        return selected

    def raw_probability(self, transformed: np.ndarray) -> np.ndarray:
        if not len(transformed):
            return np.empty(0, dtype=np.float64)
        if self.ensemble:
            valid = np.isfinite(transformed).all(axis=1)
            result = np.full(len(transformed), np.nan, dtype=np.float64)
            if valid.any():
                matrix = DMatrix(transformed[valid], nthread=1)
                total = np.zeros(matrix.num_row(), dtype=np.float64)
                for booster in self.boosters:
                    p = booster.predict(matrix, iteration_range=self.iterations)
                    if p.shape != total.shape or not ((p >= 0) & (p <= 1)).all():
                        raise ValueError("可移植模型集成成员未返回有效的二分类概率")
                    total += p
                result[valid] = total / len(self.boosters)
            return result
        result = self.boosters[0].inplace_predict(
            transformed, iteration_range=self.iterations, validate_features=False,
        )
        return np.clip(np.nan_to_num(result.astype(np.float64), nan=0.5, posinf=1.0, neginf=0.0), 0, 1)

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        p = np.clip(raw, 1e-5, 1.0 - 1e-5)
        if self.ensemble:
            return expit(self.slope * logit(p) + self.intercept)
        linear = self.slope * np.log(p / (1.0 - p)) + self.intercept
        return np.clip(np.exp(-np.logaddexp(0.0, -linear)), 0.0, 1.0)

    def predict_proba(self, X: Any) -> np.ndarray:
        p = self.calibrate(self.raw_probability(self.transform(X)))
        return np.column_stack([1.0 - p, p])

    def _verify(self) -> None:
        probe = self.metadata.get("verification")
        if not isinstance(probe, dict) or not isinstance(probe.get("inputs"), list):
            raise ValueError("可移植模型缺少预测一致性验证样本")
        rows = probe["inputs"]
        if not 0 < len(rows) <= MAX_PROBES:
            raise ValueError("可移植模型验证样本数量无效")
        inputs = np.asarray([_vector(row, len(self.feature_cols), "验证输入") for row in rows])
        transformed = probe.get("transformed")
        if not isinstance(transformed, list) or len(transformed) != len(rows):
            raise ValueError("可移植模型验证特征无效")
        expected_X = np.asarray([_vector(row, len(self.indices), "验证特征") for row in transformed])
        expected_raw = _vector(probe.get("raw_probability"), len(rows), "验证原始概率")
        expected_prob = _vector(probe.get("probability"), len(rows), "验证校准概率")
        X = self.transform(inputs)
        raw = self.raw_probability(X)
        if (
            not np.allclose(X, expected_X, rtol=1e-12, atol=1e-12)
            or not np.allclose(raw, expected_raw, rtol=0, atol=PROBABILITY_ATOL)
            or not np.allclose(self.calibrate(raw), expected_prob, rtol=0, atol=PROBABILITY_ATOL)
        ):
            raise ValueError("模型跨环境预测一致性验证失败，禁止导入或启用，请在目标环境重新训练")


def save_portable_side(
    directory: Path, *, model: Any, pipeline: Any, calibrator: Any,
    feature_cols: list[str], samples: pd.DataFrame,
) -> None:
    """Extract only fitted numeric state. Never persist joblib/cloudpickle artifacts."""
    if [name for name, _ in pipeline.steps] != ["const", "scaler"]:
        raise ValueError("当前特征流水线不能保存为可移植格式")
    if list(pipeline.features_in) != feature_cols:
        raise ValueError("可移植模型特征顺序与流水线不一致")
    mask = np.asarray(pipeline["const"].mask, dtype=bool)
    scaler = pipeline["scaler"]._skl
    if scaler.clip or tuple(scaler.feature_range) != (-1, 1):
        raise ValueError("当前归一化参数不能保存为可移植格式")
    if list(model.classes_) != [0, 1]:
        raise ValueError("当前模型类别不能保存为可移植格式")
    try:
        iteration_end = int(model.best_iteration) + 1
    except AttributeError:
        iteration_end = 0
    sample_indices = np.linspace(0, len(samples) - 1, min(32, len(samples)), dtype=int)
    probes = samples.iloc[sample_indices][feature_cols].reset_index(drop=True)
    probes = probes.replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float64)
    # Also cover scaling outside the fitted range and a neutral feature vector.
    probes = pd.concat([probes, pd.DataFrame(np.zeros((1, len(feature_cols))), columns=feature_cols)])
    transformed, _, _ = pipeline.transform(probes, outlier_check=True)
    meta = {
        "format": INFERENCE_FORMAT, "format_version": INFERENCE_VERSION,
        "feature_cols": feature_cols, "classes": ["0", "1"], "iteration_range": [0, iteration_end],
        "preprocessing": {
            "type": "variance-minmax-v1", "selected_indices": np.flatnonzero(mask).tolist(),
            "scale": scaler.scale_.tolist(), "offset": scaler.min_.tolist(), "nonfinite": "zero",
        },
        "calibration": {
            "type": "monotonic-platt-v1", "slope": float(calibrator.slope),
            "intercept": float(calibrator.intercept), "clip": [1e-5, 1.0 - 1e-5],
        },
        "verification": {
            "inputs": probes.to_numpy().tolist(), "transformed": np.asarray(transformed).tolist(),
            "raw_probability": calibrator.estimator.predict_proba(probes)[:, 1].tolist(),
            "probability": calibrator.predict_proba(probes)[:, 1].tolist(),
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".portable-", dir=directory) as temp:
        staged = Path(temp)
        model.get_booster().save_model(staged / BOOSTER_FILE)
        (staged / INFERENCE_FILE).write_text(
            json.dumps(meta, ensure_ascii=False, allow_nan=False), encoding="utf-8",
        )
        PortableClassifier(staged)  # Check equivalence against the in-memory FreqAI pipeline.
        for filename in (BOOSTER_FILE, INFERENCE_FILE):
            os.replace(staged / filename, directory / filename)
