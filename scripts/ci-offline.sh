#!/bin/sh
# Offline CI gate: unit tests + clean-clone static/offline checks.
# Environment: HARNESS_ROOT, HARNESS_WORKDIR, C_PY, BLOOD_BIN (all optional).
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
WORKDIR="${HARNESS_WORKDIR:-/tmp/opencode/runtime-harness}"
PY="${PYTHON:-python3}"

"$PY" -m py_compile "$ROOT/harness.py" "$ROOT/scripts/server_e2e.py" \
  "$ROOT/tests/test_harness.py" "$ROOT/tests/test_server_e2e.py"
"$PY" "$ROOT/tests/test_harness.py"
"$PY" "$ROOT/tests/test_server_e2e.py"

if [ -n "${HARNESS_ROOT:-}" ]; then
  exec "$PY" "$ROOT/harness.py" offline --root "$HARNESS_ROOT" --workdir "$WORKDIR" \
    --json "$WORKDIR/reports/ci-offline.json" --md "$WORKDIR/reports/ci-offline.md"
fi
exec "$PY" "$ROOT/harness.py" offline --workdir "$WORKDIR" \
  --json "$WORKDIR/reports/ci-offline.json" --md "$WORKDIR/reports/ci-offline.md"
