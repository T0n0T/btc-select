"""Cross-layer contract checks replacing prose rules in AGENTS.md and skills."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from btc_select.cli import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
RUST_ONLY_IPC_METHODS = frozenset({"snapshot"})
LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _ts_ipc_methods(source: str) -> set[str]:
    match = re.search(r"export interface IpcRequestMap \{(.*?)\n\}", source, re.DOTALL)
    if not match:
        raise AssertionError("Could not find IpcRequestMap in src/types/ipc.ts")
    return set(re.findall(r"^  ([a-z_][a-z0-9_]*): \{", match.group(1), re.MULTILINE))


def _py_ipc_methods(source: str) -> set[str]:
    tree = ast.parse(source)
    methods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name in {"handle", "_handle"}:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Compare) and isinstance(sub.left, ast.Name) and sub.left.id == "method":
                    for comparator in sub.comparators:
                        if isinstance(comparator, ast.Constant) and isinstance(comparator.value, str):
                            methods.add(comparator.value)
                        elif isinstance(comparator, (ast.Tuple, ast.List, ast.Set)):
                            for elt in comparator.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    methods.add(elt.value)
    return methods


def _check_ipc_sync(ts_source: str, py_source: str) -> list[str]:
    expected = _ts_ipc_methods(ts_source) - RUST_ONLY_IPC_METHODS
    actual = _py_ipc_methods(py_source)
    errors: list[str] = []
    if missing := sorted(expected - actual):
        errors.append(
            f"IPC methods in src/types/ipc.ts missing from engine/btc_select/app.py: {missing}"
        )
    if extra := sorted(actual - expected):
        errors.append(
            f"IPC methods in engine/btc_select/app.py missing from src/types/ipc.ts: {extra}"
        )
    return errors


def _cli_subcommands() -> set[str]:
    parser = build_parser()
    for action in parser._actions:
        if action.choices and isinstance(action.choices, dict):
            return set(action.choices.keys())
    raise AssertionError("Could not extract subcommands from btc_select.cli.build_parser()")


def _check_ctl_usage_sync(ctl_source: str, cli_commands: set[str]) -> list[str]:
    usage_match = re.search(r'const USAGE: &str = "(.*?)";', ctl_source, re.DOTALL)
    if not usage_match:
        raise AssertionError("Could not find USAGE in src-tauri/src/bin/btc-select-ctl.rs")
    usage_cmds = set(re.findall(r"^\s+model ([a-z][a-z0-9-]*)\b", usage_match.group(1), re.MULTILINE))
    empty_match = re.search(r"缺少 model 子命令（可用: ([^）]+)）", ctl_source)
    if not empty_match:
        raise AssertionError("Could not find empty-model-subcommand hint in btc-select-ctl.rs")
    hint_cmds = {part.strip() for part in empty_match.group(1).split(",") if part.strip()}
    errors: list[str] = []
    if usage_cmds != cli_commands:
        errors.append(
            f"btc-select-ctl.rs USAGE model commands {sorted(usage_cmds)} != cli.py {sorted(cli_commands)}"
        )
    if hint_cmds != cli_commands:
        errors.append(
            f"btc-select-ctl.rs missing-command hint {sorted(hint_cmds)} != cli.py {sorted(cli_commands)}"
        )
    return errors


def _broken_links(doc_path: Path, text: str) -> list[str]:
    broken: list[str] = []
    for raw in LINK_PATTERN.findall(text):
        target = raw.split()[0].strip("<>")
        if not target or target.startswith(("#", "/")) or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target):
            continue
        path_part = target.split("#", 1)[0].split("?", 1)[0]
        if path_part and not (doc_path.parent / path_part).exists():
            broken.append(f"{doc_path.relative_to(REPO_ROOT)} -> {raw}")
    return broken


def test_ipc_methods_match_frontend_types() -> None:
    ts_source = (REPO_ROOT / "src/types/ipc.ts").read_text(encoding="utf-8")
    py_source = (REPO_ROOT / "engine/btc_select/app.py").read_text(encoding="utf-8")
    assert _check_ipc_sync(ts_source, py_source) == []


def test_ipc_sync_detects_drift() -> None:
    ts_source = "export interface IpcRequestMap {\n  snapshot: { params: {}; result: {} };\n  foo: { params: {}; result: {} };\n}\n"
    py_source = "class D:\n    async def handle(self, method, params):\n        if method == 'bar':\n            pass\n"
    errors = _check_ipc_sync(ts_source, py_source)
    assert len(errors) == 2
    assert "['foo']" in errors[0]
    assert "['bar']" in errors[1]


def test_ctl_model_subcommands_match_python_cli() -> None:
    ctl_source = (REPO_ROOT / "src-tauri/src/bin/btc-select-ctl.rs").read_text(encoding="utf-8")
    assert _check_ctl_usage_sync(ctl_source, _cli_subcommands()) == []


def test_ctl_usage_sync_detects_drift() -> None:
    ctl_source = (
        'const USAGE: &str = "\n  model alpha\n";\n'
        'let msg = "缺少 model 子命令（可用: alpha）";\n'
    )
    errors = _check_ctl_usage_sync(ctl_source, {"alpha", "beta"})
    assert len(errors) == 2
    assert "beta" in errors[0]
    assert "beta" in errors[1]


def test_agent_doc_links_resolve() -> None:
    docs = [
        REPO_ROOT / "AGENTS.md",
        *sorted((REPO_ROOT / ".agents/skills").rglob("SKILL.md")),
    ]
    broken: list[str] = []
    for doc in docs:
        broken.extend(_broken_links(doc, doc.read_text(encoding="utf-8")))
    assert broken == [], f"Broken agent doc links: {broken}"


def test_broken_links_detects_missing_file() -> None:
    broken = _broken_links(REPO_ROOT / "AGENTS.md", "[missing](does-not-exist-xyz.md)")
    assert len(broken) == 1
