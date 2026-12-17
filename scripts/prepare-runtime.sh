#!/usr/bin/env bash
# Copy a relocatable standalone CPython plus locked, non-development wheels.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=$(realpath -m "${1:?provide an empty runtime directory}")
mkdir -p "$dest"
test -z "$(ls -A "$dest")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python=$(uv python find --managed-python 3.12.9)
UV_PROJECT_ENVIRONMENT="$tmp/venv" uv sync --directory engine --locked --no-dev --python "$python"
base=$("$python" -c 'import sys; print(sys.base_prefix)')
cp -a "$base"/. "$dest"
site=lib/python3.12/site-packages
rm -rf "${dest:?}/$site"
cp -a "$tmp/venv/$site" "$dest/$site"
find "$dest" -type d -name __pycache__ -prune -exec rm -rf '{}' +
find "$dest/bin" -type f ! -name python3.12 -delete
find "$dest/bin" -xtype l -delete
"$dest/bin/python" -B -c 'import freqtrade, xgboost, czsc, talib, ccxt.pro; print(freqtrade.__version__)'
