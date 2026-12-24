"""Assemble a relocatable CPython and the locked production dependencies on Windows."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "src-tauri" / "target" / "windows-bundle"
ROOT_DOCS = (
    "README.md",
    "AGENTS.md",
    "IMPLEMENTATION_SPEC.md",
    "VERIFICATION.md",
)


def build_control_cli() -> Path:
    """Build only the CLI target; Tauri picks btc-select via mainBinaryName."""
    manifest = ROOT / "src-tauri" / "Cargo.toml"
    subprocess.run(
        [
            "cargo",
            "build",
            "--manifest-path",
            str(manifest),
            "--release",
            "--locked",
            "--bin",
            "btc-select-ctl",
        ],
        cwd=ROOT,
        check=True,
    )
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "src-tauri" / "target"))
    if not target_dir.is_absolute():
        target_dir = ROOT / target_dir
    binary = target_dir / "release" / "btc-select-ctl.exe"
    if not binary.is_file():
        raise SystemExit(f"未找到 btc-select-ctl 构建产物: {binary}")
    return binary


def copy_docs_and_tools():
    shutil.copytree(
        ROOT / "docs",
        BUNDLE / "docs",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "research"),
    )
    for name in ROOT_DOCS:
        shutil.copyfile(ROOT / name, BUNDLE / name)
    scripts = BUNDLE / "scripts"
    scripts.mkdir(parents=True)
    for name in ("smoke-packaged.py", "verify-agent-training.py"):
        shutil.copy2(ROOT / "scripts" / name, scripts / name)


def main():
    if sys.platform != "win32" or sys.version_info[:3] != (3, 12, 9):
        raise SystemExit("需要 Windows x64 和 uv 管理的 Python 3.12.9")
    if sys.prefix != sys.base_prefix:
        raise SystemExit("请用 uv 管理的基础解释器执行此脚本")
    required_files = (
        ROOT / "docs" / "agent-training.md",
        ROOT / "examples" / "agent-experiment.json",
        ROOT / "src-tauri" / "src" / "bin" / "btc-select-ctl.rs",
    )
    for required in required_files:
        if not required.is_file() or required.stat().st_size == 0:
            raise SystemExit(f"缺少发布所需文件: {required}")
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    BUNDLE.mkdir(parents=True)
    runtime = BUNDLE / "engine" / ".venv"

    with tempfile.TemporaryDirectory(prefix="btc-select-") as temporary:
        venv = Path(temporary) / "venv"
        subprocess.run(
            ["uv", "sync", "--directory", str(ROOT / "engine"), "--locked", "--no-dev", "--python", sys.executable],
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv)},
            check=True,
        )
        shutil.copytree(
            sys.base_prefix,
            runtime,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "site-packages"),
        )
        shutil.copytree(venv / "Lib" / "site-packages", runtime / "Lib" / "site-packages")
    # XGBoost needs these before scikit-learn has registered its private DLL path.
    for dll in ("vcomp140.dll", "msvcp140.dll"):
        if not (runtime / dll).exists():
            shutil.copyfile(runtime / "Lib" / "site-packages" / "sklearn" / ".libs" / dll, runtime / dll)
    shutil.copytree(
        ROOT / "engine" / "btc_select",
        BUNDLE / "engine" / "btc_select",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(ROOT / "examples", BUNDLE / "examples")
    copy_docs_and_tools()
    shutil.copy2(build_control_cli(), BUNDLE / "btc-select-ctl.exe")
    shutil.copyfile(ROOT / "node_modules" / "lightweight-charts" / "LICENSE", BUNDLE / "lightweight-charts.LICENSE")
    packaged_files = (
        BUNDLE / "btc-select-ctl.exe",
        BUNDLE / "docs" / "agent-training.md",
        BUNDLE / "examples" / "agent-experiment.json",
        BUNDLE / "scripts" / "smoke-packaged.py",
    )
    for packaged in packaged_files:
        if not packaged.is_file() or packaged.stat().st_size == 0:
            raise SystemExit(f"缺少打包产物: {packaged}")
    for forbidden in (
        BUNDLE / "docs" / "research",
        BUNDLE / "engine" / "btc_select_studies",
        BUNDLE / "engine" / "btc_select" / "research",
    ):
        if forbidden.exists():
            raise SystemExit(f"打包内容混入了不该分发的目录: {forbidden}")
    # Exercise the copied interpreter, rather than the original virtualenv.
    subprocess.run(
        [
            str(runtime / "python.exe"), "-B", "-c",
            (
                "import ccxt.pro, czsc, talib, xgboost, win32job; "
                "from btc_select import app, cli; from btc_select.ml import training; from btc_select.strategies import loader as strategy; print(training.FREQTRADE_VERSION)"
            ),
        ],
        cwd=BUNDLE / "engine",
        env={**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"},
        check=True,
    )
    print(f"Windows 运行环境已生成于 {BUNDLE}")


if __name__ == "__main__":
    main()
