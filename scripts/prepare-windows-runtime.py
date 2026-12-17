"""Assemble a relocatable CPython and the locked production dependencies on Windows."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "src-tauri" / "target" / "windows-bundle"


def main():
    if sys.platform != "win32" or sys.version_info[:3] != (3, 12, 9):
        raise SystemExit("需要 Windows x64 和 uv 管理的 Python 3.12.9")
    if sys.prefix != sys.base_prefix:
        raise SystemExit("请用 uv 管理的基础解释器执行此脚本")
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
    shutil.copyfile(ROOT / "node_modules" / "lightweight-charts" / "LICENSE", BUNDLE / "lightweight-charts.LICENSE")
    # Exercise the copied interpreter, rather than the original virtualenv.
    subprocess.run(
        [
            str(runtime / "python.exe"), "-B", "-c",
            (
                "import ccxt.pro, czsc, talib, xgboost, win32job; "
                "from btc_select import app, training, strategy; print(training.FREQTRADE_VERSION)"
            ),
        ],
        cwd=BUNDLE / "engine",
        env={**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"},
        check=True,
    )
    print(f"Windows 运行环境已生成于 {BUNDLE}")


if __name__ == "__main__":
    main()
