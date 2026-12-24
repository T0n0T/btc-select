#!/usr/bin/env bash
# Build on Ubuntu 24.04 amd64. Build inputs may be prepared on another Linux host.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(dpkg --print-architecture) != amd64 ]]; then
  echo '需要 amd64 构建环境' >&2
  exit 1
fi
for required in docs/agent-training.md examples/agent-experiment.json src-tauri/src/bin/btc-select-ctl.rs; do
  if [[ ! -s $required ]]; then
    echo "缺少发布所需文件: $required" >&2
    exit 1
  fi
done
if [[ -z ${RUNTIME_DIR:-} ]]; then
  pnpm install --frozen-lockfile
  pnpm build
  RUNTIME_DIR=$(mktemp -d)
  export RUNTIME_DIR
  temporary_runtime=$RUNTIME_DIR
  trap 'rm -rf "$temporary_runtime"' EXIT
  bash scripts/prepare-runtime.sh "$RUNTIME_DIR"
fi
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/src-tauri/target}"
# Build both binaries explicitly so Cargo and packaging never select the CLI as the desktop app.
cargo build --manifest-path src-tauri/Cargo.toml --release --features custom-protocol --locked --bin btc-select --bin btc-select-ctl

stage=$(mktemp -d)
trap 'rm -rf "$stage" "${temporary_runtime:-}"' EXIT
app=$stage/opt/btc-select
mkdir -p "$app/engine" "$app/scripts" "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/share/applications" "$stage/usr/share/doc/btc-select"
install -m755 "$CARGO_TARGET_DIR/release/btc-select" "$app/"
install -m755 "$CARGO_TARGET_DIR/release/btc-select-ctl" "$stage/usr/bin/btc-select-ctl"
# mktemp creates the source directory with mode 0700. The installed runtime
# belongs to root and must remain accessible to the desktop user.
cp -a "$RUNTIME_DIR" "$app/engine/.venv"
chmod -R a+rX "$app/engine/.venv"
cp -a engine/btc_select "$app/engine/"
cp engine/{pyproject.toml,uv.lock} "$app/engine/"
cp -a examples "$app/"
install -m755 scripts/smoke-packaged.py scripts/verify-agent-training.py "$app/scripts/"
find "$app" -type d -name __pycache__ -prune -exec rm -rf '{}' +
ln -s /opt/btc-select/btc-select "$stage/usr/bin/btc-select"
install -Dm644 src-tauri/icons/icon.png "$stage/usr/share/pixmaps/btc-select.png"
install -Dm644 node_modules/lightweight-charts/LICENSE "$stage/usr/share/doc/btc-select/lightweight-charts.LICENSE"
# Keep essential guides outside distributions' optional /usr/share/doc filters.
for doc in README.md AGENTS.md IMPLEMENTATION_SPEC.md VERIFICATION.md; do
  install -m644 "$doc" "$app/"
done
# Never bundle local gitignored research archives or bytecode under docs/.
mkdir -p "$app/docs"
tar -C docs --exclude=research --exclude=__pycache__ --exclude='*.pyc' -cf - . | tar -C "$app/docs" -xf -
ln -s /opt/btc-select/README.md "$stage/usr/share/doc/btc-select/README.md"
ln -s /opt/btc-select/AGENTS.md "$stage/usr/share/doc/btc-select/AGENTS.md"
ln -s /opt/btc-select/docs "$stage/usr/share/doc/btc-select/docs"
for doc in IMPLEMENTATION_SPEC.md VERIFICATION.md; do
  ln -s "/opt/btc-select/$doc" "$stage/usr/share/doc/btc-select/$doc"
done
ln -s /opt/btc-select/examples "$stage/usr/share/doc/btc-select/examples"
test -s "$app/docs/agent-training.md"
test -s "$app/examples/agent-experiment.json"
# Guard against local-only research archives leaking into the package.
test ! -e "$app/docs/research"
test ! -e "$app/engine/btc_select_studies"
test ! -e "$app/engine/btc_select/research"
cat > "$stage/usr/share/applications/io.btcselect.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=BTC Select
Comment=OKX perpetual market monitor
Comment[zh_CN]=OKX 永续合约行情与趋势转折盯盘
Exec=/usr/bin/btc-select
Icon=btc-select
Categories=Office;Finance;
Terminal=false
StartupNotify=true
EOF
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' src-tauri/Cargo.toml | head -1)
# Debian sorts prereleases before the corresponding final version.
debian_version=${version/-/"~"}
cat > "$stage/DEBIAN/control" <<EOF
Package: btc-select
Version: $debian_version
Section: utils
Priority: optional
Architecture: amd64
Maintainer: BTC Select developers <btc-select@localhost>
Depends: libwebkit2gtk-4.1-0, libgtk-3-0t64, libgomp1, libstdc++6, libc6 (>= 2.39), libssl3t64, libayatana-appindicator3-1, ca-certificates
Recommends: fonts-noto-cjk
Installed-Size: $(du -sk "$stage/opt" | cut -f1)
Description: Local OKX USDT perpetual market monitor and CPU research tools
 Includes a private Python runtime. No API keys or trading capabilities.
EOF
(
  cd "$app/engine"
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 .venv/bin/python -c 'from btc_select import app, cli; from btc_select.ml import training; from btc_select.strategies import loader as strategy; print("Freqtrade", training.FREQTRADE_VERSION)'
)
(
  cd "$app"
  test -x scripts/smoke-packaged.py
)
dest=${RELEASE_DIR:-$PWD/release}
mkdir -p "$dest"
package=btc-select_${version}_amd64.deb
chmod 755 "$stage"
dpkg-deb --root-owner-group -Zzstd -z6 --build "$stage" "$dest/$package"
(cd "$dest" && sha256sum "$package" > "$package.sha256")
