#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/vendor/py-soulseek-lib"
if [[ -d "$DEST/.git" ]] || [[ -f "$DEST/pynicotine/pynicotine.py" ]]; then
  echo "py-soulseek-lib already present at $DEST"
  exit 0
fi
mkdir -p "$ROOT/vendor"
git clone --depth 1 https://github.com/59de44955ebd/py-soulseek-lib.git "$DEST"
echo "Cloned py-soulseek-lib to $DEST"
