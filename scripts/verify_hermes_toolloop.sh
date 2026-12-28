#!/usr/bin/env bash
set -euo pipefail

# Fail-closed verification: run a real Hermes oneshot/tool call against the local
# asm-llm shim and FAIL if Hermes silently fell back to another provider/model.
#
# Critical: --base-url only applies with --provider custom. Without --provider
# custom, Hermes may resolve an unknown model via a cloud provider and silently
# fall back (e.g. "Model fallback: qwen35-2b via anthropic ... using claude-sonnet-5-6").
#
# Usage:
#   scripts/verify_hermes_toolloop.sh [BASE_URL] [MODEL]
# Defaults:
#   BASE_URL=http://127.0.0.1:8091/v1
#   MODEL=qwen35-2b

BASE_URL="${1:-http://127.0.0.1:8091/v1}"
MODEL="${2:-qwen35-2b}"
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT

echo "== hermes toolloop verification =="
echo "base_url=$BASE_URL model=$MODEL"

# 1) shim health
health="$(curl -fsS --max-time 5 "${BASE_URL%/v1}/health")"
echo "health=$health"
echo "$health" | grep -Eq '"ok"[[:space:]]*:[[:space:]]*true' || { echo "FAIL: shim not healthy"; exit 1; }

# 2) corrected oneshot (MUST include --provider custom)
set +e
timeout 300 hermes chat \
  --provider custom \
  --base-url "$BASE_URL" \
  --api-key local \
  -m "$MODEL" \
  -q "Use the terminal tool to run exactly this command: echo HERMES_TOOL_OK
Then reply with only the command output." \
  --oneshot >"$TMP" 2>&1
rc=$?
set -e

cat "$TMP"

if grep -Eqi 'Model fallback|provider retry wait|could not respond .*using ' "$TMP"; then
  echo "FAIL: Hermes fell back to another provider/model (output contaminated)"
  exit 2
fi

if [ "$rc" -ne 0 ]; then
  echo "FAIL: hermes exited rc=$rc"
  exit "$rc"
fi

if ! grep -q 'HERMES_TOOL_OK' "$TMP"; then
  echo "FAIL: expected grounded tool output HERMES_TOOL_OK not found"
  exit 3
fi

echo "PASS: hermes toolloop used local shim (no fallback tell, tool output grounded)"
