#!/usr/bin/env bash
# E053: download the upstream vLLM v0.33.0 files listed in SOURCES.txt into ./src and check their sha256.
# usage: ./fetch_sources.sh [src dir]     (needs curl and network access to raw.githubusercontent.com)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${1:-$HERE/src}
grep -v '^#' "$HERE/SOURCES.txt" | while IFS='|' read -r path url sum; do
  path=$(echo "$path" | xargs); url=$(echo "$url" | xargs); sum=$(echo "$sum" | xargs)
  [ -n "$path" ] || continue
  out="$SRC/${path#src/}"
  mkdir -p "$(dirname "$out")"
  curl -fsSL -o "$out" "$url"
  echo "$sum  $out" | sha256sum -c --quiet - || { echo "sha256 mismatch: $path"; exit 1; }
  echo "OK $path"
done
