#!/usr/bin/env bash
# Reproduce the historical-replay per-group rollout decision end to end.
# Uses a repo-local SQLite state file so the default /tmp policy vault stays clean.
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  echo "python3 is required" >&2
  exit 1
fi

DB_PATH="${ARCHERY_REPLAY_DB:-$ROOT/.replay_state/rollout.sqlite3}"
RECEIPT_PATH="${ARCHERY_REPLAY_RECEIPT:-$ROOT/receipts/replay_rollout_receipt.json}"

mkdir -p "$(dirname "$DB_PATH")" "$(dirname "$RECEIPT_PATH")"

# The demo state DB is disposable and repo-local; reset it so every invocation
# reproduces the canonical v1-baseline vs candidate-v2 decision narrative.
rm -f "$DB_PATH" "$DB_PATH-wal" "$DB_PATH-shm"

# 1) Regenerate the deterministic historical feed + candidate policy fixture.
"$PY" scripts/build_replay_fixture.py

# 2) Publish the candidate through the existing policy interface, replay history,
#    compare old/new rankings, decide each group from its own evidence, and
#    atomically write the receipt.
PYTHONPATH="$ROOT/src" "$PY" -m archery_range_rank.cli \
  --db-path "$DB_PATH" \
  replay \
  --history-file "$ROOT/sample_data/replay_history.json" \
  --candidate-policy-file "$ROOT/configs/replay_candidate_policy.json" \
  --receipt-path "$RECEIPT_PATH" \
  --replay-id "REPLAY-20261208-01"

# 3) Show the version actually serving each group after the run.
PYTHONPATH="$ROOT/src" "$PY" -m archery_range_rank.cli \
  --db-path "$DB_PATH" \
  rollout status

echo "Replay receipt: $RECEIPT_PATH"
