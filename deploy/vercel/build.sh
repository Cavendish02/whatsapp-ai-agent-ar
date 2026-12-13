#!/usr/bin/env sh
# Assemble a slim bundle for Vercel in .vercel-build/ and deploy it.
# Usage: sh deploy/vercel/build.sh [--prod]
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/.vercel-build"
# keep .vercel (project link) between builds
[ -d "$OUT" ] && find "$OUT" -mindepth 1 -maxdepth 1 ! -name .vercel -exec rm -rf {} +
mkdir -p "$OUT"
cp -r "$ROOT/data" "$ROOT/web" "$OUT/"
# renamed so Vercel uses index.py (public routes only), not its FastAPI auto-detection of app/main.py
cp -r "$ROOT/app" "$OUT/core"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
cp "$ROOT/deploy/vercel/index.py" "$ROOT/deploy/vercel/requirements.txt" "$OUT/"
[ -d "$ROOT/.vercel" ] && cp -r "$ROOT/.vercel" "$OUT/"
cd "$OUT"
if [ ! -d .vercel ]; then vercel link --yes --project "${VERCEL_PROJECT:-raddad}" && cp -r .vercel "$ROOT/"; fi
vercel deploy --yes "$@"
