"""Check a staged or installed engine's imports and JSON Lines protocol."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

engine = Path(sys.argv[1]).resolve()
python = engine / (".venv/python.exe" if sys.platform == "win32" else ".venv/bin/python")
environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
subprocess.run(
    [str(python), "-c", "import ccxt.pro, czsc, talib, xgboost; from btc_select import app, training, strategy"],
    cwd=engine,
    env=environment,
    check=True,
    timeout=90,
)
with tempfile.TemporaryDirectory(prefix="btc-smoke-") as directory:
    # On EOF the engine drains outstanding requests before shutting down.
    result = subprocess.run(
        [str(python), "-u", "-m", "btc_select.app", directory],
        cwd=engine,
        env=environment,
        input=json.dumps({"id": 1, "method": "signal_page", "params": {}}) + "\n",
        stdout=subprocess.PIPE,
        encoding="utf-8",
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        check=True,
        timeout=90,
    )
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    if not frames or frames[0].get("event") != "initial":
        raise SystemExit("未收到引擎初始状态")
    replies = [frame for frame in frames if frame.get("id") == 1]
    if len(replies) != 1 or replies[0].get("result", {}).get("items") != []:
        raise SystemExit(f"信号记录查询失败 {replies}")
    print("包内引擎导入及 JSON Lines 握手通过")
