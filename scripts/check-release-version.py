"""Ensure an explicit release tag matches all shipped package versions."""

import json
import re
import sys
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tag = sys.argv[1]
match = re.fullmatch(r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-(alpha|beta|rc)\.(0|[1-9]\d*))?", tag)
if not match:
    raise SystemExit("标签应为 v主版本.次版本.补丁版本，或带 -alpha.N、-beta.N、-rc.N")
major, minor, patch, phase, number = match.groups()
version = tag[1:]
python_version = f"{major}.{minor}.{patch}"
if phase:
    python_version += {"alpha": "a", "beta": "b", "rc": "rc"}[phase] + number
versions = {
    "package.json": json.loads((root / "package.json").read_text(encoding="utf-8"))["version"],
    "src-tauri/tauri.conf.json": json.loads((root / "src-tauri/tauri.conf.json").read_text(encoding="utf-8"))["version"],
    "src-tauri/Cargo.toml": tomllib.loads((root / "src-tauri/Cargo.toml").read_text(encoding="utf-8"))["package"]["version"],
}
for filename, actual in versions.items():
    if actual != version:
        raise SystemExit(f"{filename} 中的版本 {actual} 与标签 {tag} 不一致")
actual = tomllib.loads((root / "engine/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
if actual != python_version:
    raise SystemExit(f"engine/pyproject.toml 中的版本 {actual} 应为 {python_version}")


def _locked_package_version(path: Path, package_name: str) -> str | None:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for pkg in data.get("package", ()):
        if pkg.get("name") == package_name:
            return pkg.get("version")
    return None


for lock_rel, pkg_name, expected in (
    ("src-tauri/Cargo.lock", "btc-select", version),
    ("engine/uv.lock", "btc-select-engine", python_version),
):
    lock_actual = _locked_package_version(root / lock_rel, pkg_name)
    if lock_actual != expected:
        raise SystemExit(f"{lock_rel} 中 {pkg_name} 的版本 {lock_actual} 应为 {expected}")
print(f"版本校验通过 {tag}")
