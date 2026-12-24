"""Verify an installed BTC Select package without needing a source checkout.

Checks the packaged Python engine imports and JSON Lines IPC, the shipped
btc-select-ctl CLI, and the packaged documentation links. Run it with an
explicit engine directory or from the installed scripts/ directory using the
bundled Python runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SOURCE_ONLY_DIRS = frozenset(
    {"engine", "src-tauri", "src", "scripts", "tests", "studies", ".agents", ".github", "node_modules"}
)
LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
LINK_DEFINITION_PATTERN = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)", re.MULTILINE)


def fail(message: str) -> None:
    raise SystemExit(message)


def verify_engine(engine: Path) -> None:
    python = engine / (".venv/python.exe" if sys.platform == "win32" else ".venv/bin/python")
    if not python.is_file():
        fail(f"包内 Python 运行时不存在: {python}")
    environment = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    subprocess.run(
        [
            str(python),
            "-c",
            "import ccxt.pro, czsc, talib, xgboost; from btc_select import app, cli; from btc_select.ml import training; from btc_select.strategies import loader as strategy",
        ],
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
            creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            check=True,
            timeout=90,
        )
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        if not frames or frames[0].get("event") != "initial":
            fail("未收到引擎初始状态")
        replies = [frame for frame in frames if frame.get("id") == 1]
        if len(replies) != 1 or replies[0].get("result", {}).get("items") != []:
            fail(f"信号记录查询失败 {replies}")
    print("包内引擎导入及 JSON Lines 握手通过")


def isolated_environment(root: Path) -> dict[str, str]:
    """Return an environment that cannot reuse the caller's authorization."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("BTC_SELECT_", "XDG_"))
    }
    home = root / "home"
    data = root / "data"
    for directory in (home, data, root / "config", root / "state", root / "cache"):
        directory.mkdir(parents=True, exist_ok=True)
    environment["HOME"] = str(home)
    environment["BTC_SELECT_DATA"] = str(data)
    if sys.platform == "win32":
        for name in ("APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
            directory = root / name.lower()
            directory.mkdir(parents=True, exist_ok=True)
            environment[name] = str(directory)
        environment["USERPROFILE"] = str(home)
    else:
        runtime = root / "runtime"
        runtime.mkdir(mode=0o700, exist_ok=True)
        os.chmod(runtime, 0o700)
        environment["XDG_RUNTIME_DIR"] = str(runtime)
        environment["XDG_CONFIG_HOME"] = str(root / "config")
        environment["XDG_DATA_HOME"] = str(data)
        environment["XDG_STATE_HOME"] = str(root / "state")
        environment["XDG_CACHE_HOME"] = str(root / "cache")
    return environment


def run_cli(ctl: Path, arguments: list[str], environment: dict[str, str], timeout: int = 30):
    return subprocess.run(
        [str(ctl), *arguments],
        env=environment,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )


def error_code(document: object) -> str:
    if not isinstance(document, dict):
        fail("CLI 错误输出不是 JSON 对象")
    if document.get("ok") is True or document.get("success") is True:
        fail("无权限调用被标记为成功")
    if document.get("result") is not None:
        fail("错误响应中混入了成功结果")
    error = document.get("error")
    if isinstance(error, str) and error.strip():
        return error.strip()
    if isinstance(error, dict):
        if error.get("ok") is True or error.get("success") is True:
            fail("错误对象被标记为成功")
        for key in ("code", "kind", "type", "error_code", "category", "reason"):
            value = error.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    for key in ("code", "error_code"):
        value = document.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    fail(f"CLI 错误缺少可读错误码: {document!r}")


def verify_cli(ctl: Path, engine: Path) -> None:
    if not ctl.is_file():
        fail(f"未找到 CLI 可执行程序: {ctl}")
    with tempfile.TemporaryDirectory(prefix="btc-ctl-smoke-") as temporary:
        root = Path(temporary)
        environment = isolated_environment(root / "help")
        help_result = run_cli(ctl, ["--help"], environment)
        help_text = help_result.stdout + help_result.stderr
        if help_result.returncode != 0:
            fail(f"CLI --help 失败，退出码 {help_result.returncode}: {help_result.stderr.strip()}")
        lowered_help = help_text.lower()
        if not help_text.strip() or "btc-select-ctl" not in lowered_help:
            fail(f"CLI --help 输出不完整: {help_text[:200]!r}")
        if "model" not in lowered_help or "indicator" not in lowered_help:
            fail(f"CLI --help 未列出 model/indicator 命令: {help_text[:200]!r}")

        model_environment = isolated_environment(root / "model")
        model_environment["BTC_SELECT_ENGINE"] = str(engine)
        listed = run_cli(
            ctl,
            ["model", "strategies", "--json"],
            model_environment,
            timeout=120,
        )
        if listed.returncode != 0:
            fail(f"CLI model strategies --json 失败，退出码 {listed.returncode}: {listed.stderr.strip()}")
        listed_output = listed.stdout.strip()
        if not listed_output:
            fail(f"model strategies 未在标准输出给出 JSON，标准错误: {listed.stderr.strip()}")
        try:
            listed_document = json.loads(listed_output)
        except json.JSONDecodeError as error:
            fail(f"model strategies 输出不是可解析 JSON: {error}; stdout={listed_output[:200]!r}")
        if not isinstance(listed_document, dict) or listed_document.get("ok") is not True:
            fail(f"model strategies 未返回成功信封: {listed_document!r}")
        result = listed_document.get("result")
        if not isinstance(result, dict):
            fail(f"model strategies 缺少结果对象: {listed_document!r}")
        builtin = result.get("builtin_strategies")
        if not isinstance(builtin, list) or not builtin or "Baseline" not in builtin:
            fail(f"model strategies 未返回内置策略列表: {result!r}")

        denied_environment = isolated_environment(root / "unauthorized")
        denied = run_cli(ctl, ["indicator", "list", "--json"], denied_environment)
        if denied.returncode == 0:
            fail("未授权环境下 indicator list --json 不应成功")
        output = denied.stdout.strip()
        if not output:
            fail(f"无权限错误未在标准输出给出 JSON，标准错误: {denied.stderr.strip()}")
        try:
            document = json.loads(output)
        except json.JSONDecodeError as error:
            fail(f"无权限错误不是可解析 JSON: {error}; stdout={output[:200]!r}")
        code = error_code(document)
    print(f"包内 CLI --help、model strategies 与未授权 indicator 错误通过（{code}）")


def verify_packaged_files(engine: Path, doc_root: Path) -> None:
    example = engine.parent / "examples" / "agent-experiment.json"
    if not example.is_file():
        fail(f"安装包缺少示例配置: {example}")
    documentation = doc_root / "docs" / "agent-training.md"
    if not documentation.is_file():
        fail(f"安装包缺操作说明: {documentation}")
    readme = doc_root / "README.md"
    if not readme.is_file():
        fail(f"安装包缺少 README: {readme}")
    if (doc_root / "docs" / "research").exists():
        fail(f"安装包不应包含本地研究归档目录: {doc_root / 'docs' / 'research'}")
    if (engine / "btc_select_studies").exists():
        fail(f"安装包不应包含离线研究模块: {engine / 'btc_select_studies'}")
    if (engine / "btc_select" / "research").exists():
        fail(f"安装包不应包含已移除的桌面研究模块: {engine / 'btc_select' / 'research'}")
    print("包内操作说明、README 与 Agent 示例配置存在")


def markdown_files(doc_root: Path) -> list[Path]:
    files = [doc_root / "README.md"]
    docs = doc_root / "docs"
    if docs.is_dir():
        for path in sorted(docs.rglob("*.md")):
            relative = path.relative_to(doc_root)
            if (
                len(relative.parts) >= 3
                and relative.parts[0] == "docs"
                and relative.parts[1] == "research"
            ):
                # Local gitignored research archives are never shipped.
                continue
            files.append(path)
    return [path for path in files if path.is_file()]


def link_targets(text: str) -> list[str]:
    targets = [match.group(1).strip() for match in LINK_PATTERN.finditer(text)]
    targets.extend(match.group(1).strip() for match in LINK_DEFINITION_PATTERN.finditer(text))
    return targets


def verify_doc_links(doc_root: Path) -> None:
    root = Path(os.path.normpath(doc_root))
    checked = 0
    skipped = 0
    for markdown in markdown_files(root):
        text = markdown.read_text(encoding="utf-8")
        for raw_target in link_targets(text):
            target = raw_target.split()[0].strip("<>")
            if not target or target.startswith("#"):
                continue
            if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target) or target.startswith("/"):
                continue
            path_part = urllib.parse.unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not path_part:
                continue
            candidate = Path(os.path.normpath(markdown.parent / path_part))
            try:
                relative = candidate.relative_to(root)
            except ValueError:
                fail(f"{markdown.relative_to(root)} 的链接超出文档目录: {raw_target}")
            if len(relative.parts) >= 2 and relative.parts[0] == "docs" and relative.parts[1] == "research":
                # Local gitignored research archives are never shipped.
                skipped += 1
                continue
            if relative.parts and relative.parts[0] in SOURCE_ONLY_DIRS:
                # Design notes link back to source files that are not shipped.
                skipped += 1
                continue
            checked += 1
            if not candidate.exists():
                fail(
                    f"{markdown.relative_to(root)} 的打包后链接无法解析: "
                    f"{raw_target} -> {candidate}"
                )
    print(f"打包后文档链接通过（检查 {checked} 个，跳过 {skipped} 个源码仓库链接）")


def resolve_targets(arguments: argparse.Namespace) -> tuple[Path, Path, Path]:
    if arguments.engine:
        engine = Path(arguments.engine).resolve()
        install_dir = engine.parent
    else:
        script_dir = Path(__file__).resolve().parent
        if script_dir.name != "scripts":
            fail("请提供安装后的引擎目录")
        install_dir = script_dir.parent
        engine = install_dir / "engine"
    if not engine.is_dir():
        fail(f"引擎目录不存在: {engine}")

    ctl = Path(arguments.ctl).resolve() if arguments.ctl else None
    if ctl is None:
        if sys.platform == "win32":
            ctl = install_dir / "btc-select-ctl.exe"
        else:
            for candidate in (Path("/usr/bin/btc-select-ctl"), install_dir / "btc-select-ctl"):
                if candidate.is_file():
                    ctl = candidate
                    break
            if ctl is None:
                found = shutil.which("btc-select-ctl")
                if found:
                    ctl = Path(found)

    doc_root = Path(arguments.doc_root).resolve() if arguments.doc_root else None
    if doc_root is None:
        if sys.platform == "win32":
            doc_root = install_dir
        else:
            installed_docs = Path("/usr/share/doc/btc-select")
            doc_root = install_dir if (install_dir / "docs/agent-training.md").is_file() else installed_docs
    return engine, ctl, doc_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", nargs="?", help="安装后的 engine 目录，省略时使用脚本所在安装目录")
    parser.add_argument("--ctl", help="btc-select-ctl 可执行文件路径")
    parser.add_argument("--doc-root", help="安装后的 README 与 docs 所在目录")
    arguments = parser.parse_args()
    engine, ctl, doc_root = resolve_targets(arguments)
    if ctl is None:
        fail("未找到 btc-select-ctl，请通过 --ctl 指定")
    verify_packaged_files(engine, doc_root)
    verify_engine(engine)
    verify_cli(ctl, engine)
    verify_doc_links(doc_root)


if __name__ == "__main__":
    main()
