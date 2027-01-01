#!/bin/sh
# Thin wrapper: scripts/run.sh [check|offline|gpu|all] [harness.py flags...]
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
exec python3 "$ROOT/harness.py" "$@"
