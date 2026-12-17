#!/usr/bin/env bash
# Build on Ubuntu 24.04 amd64. Build inputs may be prepared on another Linux host.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(dpkg --print-architecture) != amd64 ]]; then
  echo '需要 amd64 构建环境' >&2
  exit 1
fi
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
cargo build --manifest-path src-tauri/Cargo.toml --release --features custom-protocol --locked

stage=$(mktemp -d)
trap 'rm -rf "$stage" "${temporary_runtime:-}"' EXIT
app=$stage/opt/btc-select
mkdir -p "$app/engine" "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/share/applications"
install -m755 "$CARGO_TARGET_DIR/release/btc-select" "$app/"
# mktemp creates the source directory with mode 0700. The installed runtime
# belongs to root and must remain accessible to the desktop user.
cp -a "$RUNTIME_DIR" "$app/engine/.venv"
chmod -R a+rX "$app/engine/.venv"
cp -a engine/btc_select "$app/engine/"
cp engine/{pyproject.toml,uv.lock} "$app/engine/"
cp -a examples "$app/"
find "$app" -type d -name __pycache__ -prune -exec rm -rf '{}' +
ln -s /opt/btc-select/btc-select "$stage/usr/bin/btc-select"
install -Dm644 src-tauri/icons/icon.png "$stage/usr/share/pixmaps/btc-select.png"
install -Dm644 node_modules/lightweight-charts/LICENSE "$stage/usr/share/doc/btc-select/lightweight-charts.LICENSE"
install -Dm644 README.md "$stage/usr/share/doc/btc-select/README.md"
for doc in IMPLEMENTATION_PLAN.md IMPLEMENTATION_SPEC.md VERIFICATION.md btc-select-prototype.html; do
  install -m644 "$doc" "$stage/usr/share/doc/btc-select/"
done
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
Depends: libwebkit2gtk-4.1-0, libgtk-3-0t64, libgomp1, libstdc++6, libc6 (>= 2.39), libssl3t64, ca-certificates
Recommends: fonts-noto-cjk
Installed-Size: $(du -sk "$stage/opt" | cut -f1)
Description: Local OKX USDT perpetual market monitor and CPU research tools
 Includes a private Python runtime. No API keys or trading capabilities.
EOF
(
  cd "$app/engine"
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 .venv/bin/python -c 'from btc_select import app, training, strategy; print("Freqtrade", training.FREQTRADE_VERSION)'
)
dest=${RELEASE_DIR:-$PWD/release}
mkdir -p "$dest"
package=btc-select_${version}_amd64.deb
chmod 755 "$stage"
dpkg-deb --root-owner-group -Zzstd -z6 --build "$stage" "$dest/$package"
(cd "$dest" && sha256sum "$package" > "$package.sha256")
