#!/usr/bin/env sh
# Assemble a slim bundle for Vercel in .vercel-build/ and deploy it.
# Usage: sh deploy/vercel/build.sh [--prod]
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/.vercel-build"
rm -rf "$OUT" && mkdir -p "$OUT/api"
cp -r "$ROOT/app" "$ROOT/data" "$ROOT/web" "$OUT/"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
cp "$ROOT/deploy/vercel/index.py" "$OUT/api/index.py"
cp "$ROOT/deploy/vercel/requirements.txt" "$ROOT/deploy/vercel/vercel.json" "$OUT/"
[ -d "$ROOT/.vercel" ] && cp -r "$ROOT/.vercel" "$OUT/"
cd "$OUT" && vercel deploy --yes "$@"
