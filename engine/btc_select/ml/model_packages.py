"""Versioned, checksummed model package export and safe import helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import stat
import tempfile
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .. import BUILTIN_STRATEGIES
from .portable_model import (
    INFERENCE_FILE,
    INFERENCE_FORMAT,
    INFERENCE_VERSION,
    SUPPORTED_INFERENCE_VERSIONS,
    PortableClassifier,
    portable_side_layout,
)

PACKAGE_FORMAT = "btc-select-model-package"
PACKAGE_FORMAT_VERSION = 2
MAX_PACKAGE_ENTRIES = 2000
MAX_UNCOMPRESSED_BYTES = 1_000_000_000
MAX_PACKAGE_JSON_BYTES = 2 * 1024 * 1024
MAX_STRATEGY_BYTES = 1_000_000
_WINDOWS_RESERVED = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}



def _training_meta():
    from .training import (
        MANIFEST_FILENAME,
        MODEL_ENGINE_VERSION,
        REPORT_FILENAME,
        SCHEMA_VERSION,
        _runtime_versions,
    )

    return MANIFEST_FILENAME, REPORT_FILENAME, MODEL_ENGINE_VERSION, SCHEMA_VERSION, _runtime_versions


def _reject_json_constant(value: str):
    raise ValueError(f"JSON 包含无效数值：{value}")


def _loads_json(data: bytes, label: str) -> Any:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} 不是有效的 UTF-8 JSON") from exc
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{label} 不是有效的 JSON：{exc}") from exc


def _read_json_file(path: Path, label: str) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"无法读取 {label}：{exc}") from exc
    if len(data) > 64 * 1024 * 1024:
        raise ValueError(f"{label} 体积过大")
    parsed = _loads_json(data, label)
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} 顶层必须是 JSON 对象")
    return parsed


def _safe_filename_part(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip(" .")
    return cleaned[:120] or fallback


def default_export_filename(symbol: str, version: str) -> str:
    return (
        f"{_safe_filename_part(symbol, 'model')}-"
        f"{_safe_filename_part(version, 'version')}.btcmodel.zip"
    )


def _sha256_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _validate_zip_entry_name(name: str, *, allow_directory: bool = False) -> tuple[str, bool]:
    if not isinstance(name, str) or not name:
        raise ValueError("模型包包含空路径")
    if "\x00" in name or "\\" in name:
        raise ValueError("模型包包含不安全路径")
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise ValueError("模型包包含绝对路径或盘符")
    is_directory = name.endswith("/")
    raw = name[:-1] if is_directory else name
    if not raw:
        raise ValueError("模型包包含空路径")
    if is_directory and not allow_directory:
        raise ValueError("模型包文件路径不能以目录分隔符结尾")
    parts = raw.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError("模型包路径包含非法片段")
        if ":" in part:
            raise ValueError("模型包路径包含非法盘符或冒号")
        if part.endswith((" ", ".")):
            raise ValueError("模型包路径包含 Windows 不支持的结尾字符")
        if part.split(".", 1)[0].lower() in _WINDOWS_RESERVED:
            raise ValueError("模型包路径使用 Windows 保留文件名")
    return "/".join(parts), is_directory


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} 必须是非空字符串")
    return value


def _doc_version(doc: dict[str, Any], label: str) -> str:
    values = [
        str(doc[key])
        for key in ("model_version", "version")
        if key in doc and doc[key] not in (None, "")
    ]
    if not values:
        raise ValueError(f"{label} 缺少模型版本字段")
    if any(value != values[0] for value in values[1:]):
        raise ValueError(f"{label} 的版本字段不一致")
    return values[0]


def _looks_like_snapshot_path(value: str) -> bool:
    return (
        PurePosixPath(value).name == "strategy.py"
        or PureWindowsPath(value).name == "strategy.py"
    )


def _validate_model_identity(
    *,
    version: str,
    symbol: str,
    strategy: str,
    builtin_strategy: bool,
    manifest: dict[str, Any],
    report: dict[str, Any],
) -> None:
    actual_builtin = strategy in BUILTIN_STRATEGIES
    if builtin_strategy != actual_builtin:
        raise ValueError("模型包的内置策略标记与策略名称不一致")
    for label, doc in (("manifest.json", manifest), ("report.json", report)):
        if _doc_version(doc, label) != version:
            raise ValueError(f"{label} 的模型版本与 package.json 不一致")
        doc_symbol = _required_text(doc.get("symbol"), f"{label} symbol")
        if doc_symbol != symbol:
            raise ValueError(f"{label} 的 symbol 与 package.json 不一致")
        doc_strategy = _required_text(doc.get("strategy"), f"{label} strategy")
        if not doc_strategy:
            raise ValueError(f"{label} 缺少策略字段")
    manifest_strategy = _required_text(manifest.get("strategy"), "manifest.json strategy")
    report_strategy = _required_text(report.get("strategy"), "report.json strategy")
    if manifest_strategy != report_strategy:
        raise ValueError("manifest.json 与 report.json 的 strategy 不一致")
    if builtin_strategy:
        if manifest_strategy != strategy:
            raise ValueError("package.json 的 strategy 与 manifest.json 不一致")
    elif manifest_strategy != strategy and not _looks_like_snapshot_path(manifest_strategy):
        raise ValueError("package.json 的 strategy 与 manifest.json 不一致")


def _trained_side_specs(manifest: dict[str, Any]) -> list[tuple[str, str]]:
    sides = manifest.get("sides")
    if not isinstance(sides, dict) or not sides:
        raise ValueError("manifest.json 缺少 B/S 方向配置")
    trained: list[tuple[str, str]] = []
    for side in ("B", "S"):
        meta = sides.get(side)
        if meta is None:
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"manifest.json 的 sides.{side} 配置无效")
        if meta.get("status") != "trained":
            continue
        raw = meta.get("model_file")
        if not isinstance(raw, str) or not raw:
            raise ValueError(f"manifest.json 的 sides.{side}.model_file 无效")
        try:
            rel, _ = _validate_zip_entry_name(raw)
        except ValueError as exc:
            raise ValueError(f"manifest.json 的 sides.{side}.model_file 路径不安全") from exc
        if rel != f"side_{side}/{INFERENCE_FILE}":
            raise ValueError("旧模型推理格式已不再支持，请重新训练后导出")
        trained.append((side, rel))
    return trained


def validate_model_inference(model_dir: Path) -> dict[str, Any]:
    """Verify native artifacts before activation, without executing strategy snapshots."""
    manifest_name, _, engine_version, schema_version, _ = _training_meta()
    manifest = _read_json_file(model_dir / manifest_name, "manifest.json")
    if manifest.get("engine_version") != engine_version or manifest.get("schema_version") != schema_version:
        raise ValueError("模型推理格式不兼容，请清理旧模型并重新训练")
    for side, _ in _trained_side_specs(manifest):
        side_dir = model_dir / f"side_{side}"
        if side_dir.is_symlink() or side_dir.resolve().parent != model_dir.resolve():
            raise ValueError("模型推理目录路径不安全")
        classifier = PortableClassifier(side_dir)
        features = manifest["sides"][side].get("features")
        if features is not None and features != classifier.feature_cols:
            raise ValueError("manifest.json 与可移植模型特征列表不一致")
    return manifest


def _collect_export_entries(
    model_dir: Path,
    *,
    version: str,
    symbol: str,
    strategy: str,
    created: int,
) -> tuple[list[tuple[Path, str]], dict[str, Any], dict[str, Any], int]:
    manifest_name, report_name, _, _, _ = _training_meta()
    manifest_path = model_dir / manifest_name
    report_path = model_dir / report_name
    if not manifest_path.is_file():
        raise ValueError("模型目录缺少 manifest.json")
    if not report_path.is_file():
        raise ValueError("模型目录缺少 report.json")
    manifest = validate_model_inference(model_dir)
    report = _read_json_file(report_path, "model/report.json")
    builtin = strategy in BUILTIN_STRATEGIES
    _validate_model_identity(
        version=version,
        symbol=symbol,
        strategy=strategy,
        builtin_strategy=builtin,
        manifest=manifest,
        report=report,
    )
    entries: list[tuple[Path, str]] = [
        (manifest_path, "model/manifest.json"),
        (report_path, "model/report.json"),
    ]
    if not builtin:
        strategy_path = model_dir / "strategy.py"
        if not strategy_path.is_file():
            raise ValueError("模型目录缺少自定义策略快照 strategy.py")
        strategy_size = strategy_path.stat().st_size
        if strategy_size <= 0 or strategy_size > MAX_STRATEGY_BYTES:
            raise ValueError("自定义策略快照大小无效或超过 1 MB 限制")
        entries.append((strategy_path, "model/strategy.py"))
    inference_version = INFERENCE_VERSION
    for side, _model_rel in _trained_side_specs(manifest):
        side_dir = model_dir / f"side_{side}"
        side_version, files = portable_side_layout(side_dir)
        inference_version = max(inference_version, side_version)
        for filename in files:
            source = side_dir / filename
            if source.is_symlink() or not source.resolve().is_relative_to(model_dir.resolve()):
                raise ValueError("模型目录包含不安全的推理文件路径")
            if not source.is_file():
                raise ValueError(f"模型目录缺少 {side} 侧推理文件：{filename}")
            entries.append((source, f"model/side_{side}/{filename}"))
    seen: set[str] = set()
    for _, arc in entries:
        folded = arc.casefold()
        if folded in seen:
            raise ValueError("模型目录包含重复的推理文件")
        seen.add(folded)
    return entries, manifest, report, inference_version


def export_model_package(
    *,
    root: Path,
    symbol: str,
    version: str,
    record: dict[str, Any],
    destination: str | Path | None = None,
    created: int | None = None,
) -> dict[str, Any]:
    _, _, _, _, runtime_versions = _training_meta()
    model_dir = root / "models" / version
    if not model_dir.is_dir():
        raise ValueError("模型目录不存在，无法导出")
    created_value = int(record.get("created") if created is None else created)
    entries, manifest, report, inference_version = _collect_export_entries(
        model_dir,
        version=version,
        symbol=symbol,
        strategy=str(record["strategy"]),
        created=created_value,
    )
    if destination is None:
        exports_dir = root / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        dest = exports_dir / default_export_filename(symbol, version)
    else:
        dest = Path(destination).expanduser().resolve()
        models_root = (root / "models").resolve()
        try:
            dest.relative_to(models_root)
        except ValueError:
            pass
        else:
            raise ValueError("导出路径不能位于 models 目录内")
        if dest.exists() and dest.is_dir():
            raise ValueError("导出路径不能是目录")
        dest.parent.mkdir(parents=True, exist_ok=True)
    files_meta: list[dict[str, Any]] = []
    for source, arc in entries:
        size, checksum = _sha256_file(source)
        files_meta.append({"path": arc, "size": size, "sha256": checksum})
    label_version = manifest.get("label_version", report.get("label_version"))
    acceptance_mode = manifest.get("acceptance_mode", report.get("acceptance_mode"))
    use_czsc = bool(manifest.get("use_czsc", report.get("use_czsc", True)))
    params = manifest.get("params")
    if params is None:
        params = report.get("params") or {}
    runtime = manifest.get("versions") or report.get("versions") or runtime_versions()
    package = {
        "format": PACKAGE_FORMAT,
        "format_version": PACKAGE_FORMAT_VERSION,
        "inference_format": INFERENCE_FORMAT,
        "inference_version": inference_version,
        "exported_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "version": version,
        "symbol": symbol,
        "strategy": str(record["strategy"]),
        "created": created_value,
        "engine_version": manifest.get("engine_version"),
        "label_version": label_version,
        "acceptance_mode": acceptance_mode,
        "use_czsc": use_czsc,
        "params": params,
        "dependency_versions": runtime,
        "versions": runtime,
        "python_version": platform.python_version(),
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
        "builtin_strategy": str(record["strategy"]) in BUILTIN_STRATEGIES,
        "files": files_meta,
    }
    package_bytes = json.dumps(
        package,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.",
        suffix=".tmp",
        dir=dest.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            zf.writestr("package.json", package_bytes)
            for source, arc in sorted(entries, key=lambda item: item[1]):
                zf.write(source, arcname=arc)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return {
        "path": str(dest.resolve()),
        "filename": dest.name,
        "size": dest.stat().st_size,
    }


def _compatibility_warnings(package: dict[str, Any]) -> list[str]:
    _, _, _, _, runtime_versions = _training_meta()
    warnings: list[str] = []
    saved_deps = package.get("dependency_versions", package.get("versions"))
    if not isinstance(saved_deps, dict):
        warnings.append("模型包缺少依赖版本信息，无法核对运行环境")
    else:
        current = runtime_versions()
        for name in sorted(set(saved_deps) | set(current)):
            if name not in saved_deps:
                warnings.append(f"模型包缺少依赖 {name} 的版本信息")
            elif name not in current:
                warnings.append(f"当前环境未记录模型包依赖 {name} 的版本（包内 {saved_deps[name]}）")
            elif str(saved_deps[name]) != str(current[name]):
                warnings.append(
                    f"依赖版本不一致：{name} 模型包 {saved_deps[name]}，当前 {current[name]}"
                )
    current_python = platform.python_version()
    saved_python = package.get("python_version")
    if not saved_python:
        warnings.append("模型包缺少 Python 版本信息")
    elif str(saved_python) != current_python:
        warnings.append(f"Python 版本不一致：模型包 {saved_python}，当前 {current_python}")
    current_system = platform.system()
    saved_system = package.get("platform_system")
    if not saved_system:
        warnings.append("模型包缺少操作系统信息")
    elif str(saved_system) != current_system:
        warnings.append(f"操作系统不一致：模型包 {saved_system}，当前 {current_system}")
    current_machine = platform.machine()
    saved_machine = package.get("platform_machine")
    if not saved_machine:
        warnings.append("模型包缺少 CPU 架构信息")
    elif str(saved_machine) != current_machine:
        warnings.append(f"CPU 架构不一致：模型包 {saved_machine}，当前 {current_machine}")
    return warnings


def _parse_created(package: dict[str, Any]) -> int:
    raw = package.get("created")
    if raw is None:
        return time.time_ns() // 1_000_000
    if isinstance(raw, bool):
        raise ValueError("模型包 created 字段无效")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("模型包 created 字段无效") from exc
    if not math.isfinite(value):
        raise ValueError("模型包 created 字段无效")
    return int(value)


def prepare_model_package_import(source_path: Path, temp_root: Path) -> dict[str, Any]:
    manifest_name, report_name, engine_version, schema_version, _ = _training_meta()
    if not source_path.is_file():
        raise ValueError("模型包文件不存在")
    try:
        if source_path.stat().st_size > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("模型包文件过大")
        with zipfile.ZipFile(source_path, "r") as zf:
            infos = zf.infolist()
            if not infos:
                raise ValueError("模型包为空")
            if len(infos) > MAX_PACKAGE_ENTRIES:
                raise ValueError("模型包文件数量超过限制")
            entries: dict[str, tuple[zipfile.ZipInfo, bool]] = {}
            seen_entry_names: set[str] = set()
            declared_total = 0
            for info in infos:
                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise ValueError("模型包包含不允许的符号链接")
                if info.flag_bits & 0x1:
                    raise ValueError("模型包不支持加密条目")
                canonical, is_dir = _validate_zip_entry_name(info.filename, allow_directory=True)
                folded = canonical.casefold()
                if folded in seen_entry_names:
                    raise ValueError(f"模型包包含重复条目：{canonical}")
                seen_entry_names.add(folded)
                entries[canonical] = (info, is_dir)
                if not is_dir:
                    if info.file_size < 0:
                        raise ValueError("模型包包含无效文件大小")
                    declared_total += info.file_size
                    if declared_total > MAX_UNCOMPRESSED_BYTES:
                        raise ValueError("模型包解压大小超过限制")
            package_entry = entries.get("package.json")
            if package_entry is None or package_entry[1]:
                raise ValueError("模型包缺少 package.json")
            package_info = package_entry[0]
            if package_info.file_size > MAX_PACKAGE_JSON_BYTES:
                raise ValueError("模型包 package.json 体积过大")
            package = _loads_json(zf.read(package_info), "package.json")
            if not isinstance(package, dict):
                raise ValueError("package.json 顶层必须是 JSON 对象")
            if package.get("format") != PACKAGE_FORMAT:
                raise ValueError("模型包格式标识不支持")
            format_version = package.get("format_version")
            if (
                isinstance(format_version, bool)
                or not isinstance(format_version, int)
                or format_version != PACKAGE_FORMAT_VERSION
            ):
                raise ValueError(f"不支持的模型包格式版本：{format_version}")
            if (
                package.get("inference_format") != INFERENCE_FORMAT
                or type(package.get("inference_version")) is not int
                or package["inference_version"] not in SUPPORTED_INFERENCE_VERSIONS
            ):
                raise ValueError("不支持的可移植模型推理格式，请使用兼容版本的 BTC Select")
            version = _required_text(package.get("version"), "package.json version")
            symbol = _required_text(package.get("symbol"), "package.json symbol")
            strategy = _required_text(package.get("strategy"), "package.json strategy")
            builtin = package.get("builtin_strategy")
            if not isinstance(builtin, bool):
                raise ValueError("package.json 缺少有效的 builtin_strategy 字段")
            files = package.get("files")
            if not isinstance(files, list) or not files:
                raise ValueError("package.json 缺少 files 文件清单")
            expected: dict[str, tuple[int, str]] = {}
            expected_names: set[str] = set()
            for item in files:
                if not isinstance(item, dict):
                    raise ValueError("package.json files 条目格式无效")
                raw_path = item.get("path")
                canonical, is_dir = _validate_zip_entry_name(
                    raw_path,
                    allow_directory=False,
                )
                if is_dir or not canonical.startswith("model/"):
                    raise ValueError("package.json files 路径必须位于 model/ 下")
                folded = canonical.casefold()
                if folded in expected_names:
                    raise ValueError(f"package.json files 包含重复路径：{canonical}")
                expected_names.add(folded)
                size = item.get("size")
                if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                    raise ValueError(f"package.json files 文件大小无效：{canonical}")
                checksum = item.get("sha256")
                if (
                    not isinstance(checksum, str)
                    or not re.fullmatch(r"[0-9a-fA-F]{64}", checksum)
                ):
                    raise ValueError(f"package.json files 校验和无效：{canonical}")
                expected[canonical] = (size, checksum.lower())
            file_entries = {
                name for name, (_, is_dir) in entries.items() if not is_dir
            }
            declared_names = set(expected) | {"package.json"}
            missing_declared = declared_names - file_entries
            if missing_declared:
                raise ValueError(
                    f"模型包缺少声明的文件：{sorted(missing_declared)[0]}"
                )
            extra_files = file_entries - declared_names
            if extra_files:
                raise ValueError(
                    f"模型包包含未在 files 中声明的未知文件：{sorted(extra_files)[0]}"
                )
            temp_root.mkdir(parents=True, exist_ok=True)
            temp_resolved = temp_root.resolve()
            actual_total = 0
            for name in sorted(expected):
                info = entries[name][0]
                actual_size, expected_sha = expected[name]
                dest = temp_root.joinpath(*PurePosixPath(name).parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.resolve(strict=False).is_relative_to(temp_resolved):
                    raise ValueError("模型包解压路径超出临时目录")
                digest = hashlib.sha256()
                written = 0
                with zf.open(info, "r") as source, dest.open("wb") as target:
                    while chunk := source.read(1024 * 1024):
                        written += len(chunk)
                        actual_total += len(chunk)
                        if actual_total > MAX_UNCOMPRESSED_BYTES:
                            raise ValueError("模型包解压大小超过限制")
                        digest.update(chunk)
                        target.write(chunk)
                if written != actual_size:
                    raise ValueError(f"模型包文件大小校验失败：{name}")
                if digest.hexdigest() != expected_sha:
                    raise ValueError(f"模型包文件校验失败（sha256 不匹配）：{name}")
    except zipfile.BadZipFile as exc:
        raise ValueError("模型包不是有效的 zip 文件") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"读取模型包失败：{exc}") from exc

    staged = temp_root / "model"
    if not staged.is_dir():
        raise ValueError("模型包缺少 model 目录")
    manifest_path = staged / manifest_name
    report_path = staged / report_name
    if not manifest_path.is_file() or not report_path.is_file():
        raise ValueError("模型包缺少 manifest.json 或 report.json")
    if manifest_path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("manifest.json 体积过大")
    if report_path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("report.json 体积过大")
    manifest = _read_json_file(manifest_path, "model/manifest.json")
    report = _read_json_file(report_path, "model/report.json")
    _validate_model_identity(
        version=version,
        symbol=symbol,
        strategy=strategy,
        builtin_strategy=builtin,
        manifest=manifest,
        report=report,
    )
    manifest_schema = manifest.get("schema_version")
    if (
        isinstance(manifest_schema, bool)
        or not isinstance(manifest_schema, int)
        or manifest_schema != schema_version
    ):
        raise ValueError(
            f"不支持的模型 manifest schema_version：{manifest_schema}（当前仅支持 {schema_version}）"
        )
    package_engine = manifest.get("engine_version")
    if package_engine != engine_version:
        raise ValueError(
            f"模型包 engine_version 不兼容：{package_engine}（当前引擎为 {engine_version}）"
        )
    trained_sides = _trained_side_specs(manifest)
    allowed_paths = {"model/manifest.json", "model/report.json"}
    required_paths = {"model/manifest.json", "model/report.json"}
    if not builtin:
        allowed_paths.add("model/strategy.py")
        required_paths.add("model/strategy.py")
    inference_version = INFERENCE_VERSION
    for side, _ in trained_sides:
        side_version, files = portable_side_layout(staged / f"side_{side}")
        inference_version = max(inference_version, side_version)
        for filename in files:
            path = f"model/side_{side}/{filename}"
            allowed_paths.add(path)
            required_paths.add(path)
    missing_required = required_paths - set(expected)
    if missing_required:
        raise ValueError(f"模型包缺少必要文件：{sorted(missing_required)[0]}")
    unknown = set(expected) - allowed_paths
    if unknown:
        raise ValueError(f"模型包包含未知或多余文件：{sorted(unknown)[0]}")
    if package["inference_version"] != inference_version:
        raise ValueError("模型包与可移植模型推理版本不一致")
    if not builtin:
        strategy_path = staged / "strategy.py"
        if not strategy_path.is_file():
            raise ValueError("自定义策略模型包缺少 model/strategy.py 快照")
        strategy_size = strategy_path.stat().st_size
        if strategy_size <= 0 or strategy_size > MAX_STRATEGY_BYTES:
            raise ValueError("自定义策略快照大小无效或超过 1 MB 限制")
    for side, _ in trained_sides:
        classifier = PortableClassifier(staged / f"side_{side}")
        features = manifest["sides"][side].get("features")
        if features is not None and features != classifier.feature_cols:
            raise ValueError("manifest.json 与可移植模型特征列表不一致")
    warnings = _compatibility_warnings(package)
    created = _parse_created(package)
    return {
        "version": version,
        "symbol": symbol,
        "strategy": strategy,
        "created": created,
        "report": report,
        "warnings": warnings,
    }
