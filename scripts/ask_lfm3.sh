#!/usr/bin/env bash
set -euo pipefail

# Safe local LFM3 delegate wrapper around the llm.asm arm64 variant.
# Prints model answer to stdout; metrics to stderr only with --metrics.
# Defaults chosen for responsive Pi use (no lockup): nice -n 10, -t 2.

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${LFM3_BIN:-$ROOT/01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm}"
MODEL="${LFM3_MODEL:-$ROOT/../models/lfm3-1.7b-qad-q4_0.max64k.asmbin}"
THREADS="${LFM3_THREADS:-2}"
NICE="${LFM3_NICE:-10}"
MAX_TOKENS="${LFM3_MAX_TOKENS:-128}"
TEMP="${LFM3_TEMP:-0}"
SYSTEM="${LFM3_SYSTEM:-You are a helpful assistant. Answer briefly and directly.}"
SHOW_METRICS="${LFM3_SHOW_METRICS:-0}"
RAW=0
THINK=0
PROMPT=""
MODE="prompt" # prompt|chat|stdin

usage() {
	cat >&2 <<'EOF'
usage: ask_lfm3.sh [options] [PROMPT]
  --prompt TEXT        prompt text (alternative to positional)
  --stdin              read prompt from stdin
  --chat               interactive chat REPL (keeps model loaded)
  -n, --max-tokens N   max generated tokens (default: 128)
  -t, --threads N      CPU threads (default: 2; responsive on Pi)
  --temp N             temperature in hundredths (default: 0 = greedy, 60 = 0.60)
  --system TEXT        system prompt
  --think              allow thinking (default: no-think)
  --raw                raw prompt mode (no chat template)
  --metrics            print PREFILL/DECODE metrics to stderr
  --model PATH         model .asmbin path
  --bin PATH           asm-llm binary path
  -h, --help           show help
env: LFM3_BIN LFM3_MODEL LFM3_THREADS LFM3_NICE LFM3_MAX_TOKENS LFM3_TEMP LFM3_SYSTEM LFM3_SHOW_METRICS
EOF
}

need_arg() { if [ "${2:-0}" -lt 2 ]; then echo "ask_lfm3.sh: $1 requires a value" >&2; exit 2; fi; }

while [ $# -gt 0 ]; do
	case "$1" in
		--prompt) need_arg "$1" "$#"; PROMPT="$2"; shift 2 ;;
		--stdin) MODE="stdin"; shift ;;
		--chat) MODE="chat"; shift ;;
		-n|--max-tokens) need_arg "$1" "$#"; MAX_TOKENS="$2"; shift 2 ;;
		-t|--threads) need_arg "$1" "$#"; THREADS="$2"; shift 2 ;;
		--temp) need_arg "$1" "$#"; TEMP="$2"; shift 2 ;;
		--system) need_arg "$1" "$#"; SYSTEM="$2"; shift 2 ;;
		--think) THINK=1; shift ;;
		--raw) RAW=1; shift ;;
		--metrics) SHOW_METRICS=1; shift ;;
		--model) need_arg "$1" "$#"; MODEL="$2"; shift 2 ;;
		--bin) need_arg "$1" "$#"; BIN="$2"; shift 2 ;;
		-h|--help) usage; exit 0 ;;
		--) shift; PROMPT="${*:-}"; break ;;
		-*) echo "ask_lfm3.sh: unknown option: $1" >&2; usage; exit 2 ;;
		*) if [ -z "$PROMPT" ]; then PROMPT="$1"; else PROMPT="$PROMPT $1"; fi; shift ;;
	esac
done

if [ "$MODE" = "stdin" ]; then
	STDIN_PROMPT="$(cat)"
	if [ -n "$PROMPT" ]; then
		PROMPT="${PROMPT}"$'\n\n'"${STDIN_PROMPT}"
	else
		PROMPT="$STDIN_PROMPT"
	fi
fi

if [ "$MODE" != "chat" ] && [ -z "$PROMPT" ]; then
	echo "ask_lfm3.sh: prompt required (pass PROMPT, --prompt, or --stdin)" >&2
	usage
	exit 2
fi

[ -x "$BIN" ] || { echo "ask_lfm3.sh: binary not found/executable: $BIN" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "ask_lfm3.sh: model not found: $MODEL" >&2; exit 1; }

cmd=(nice -n "$NICE" "$BIN" -m "$MODEL" -t "$THREADS" --system "$SYSTEM" --temp "$TEMP" -n "$MAX_TOKENS")
if [ "$THINK" -eq 0 ]; then
	cmd+=(--no-think)
else
	cmd+=(--think)
fi
if [ "$RAW" -eq 1 ]; then
	cmd+=(--raw)
fi

if [ "$MODE" = "chat" ]; then
	# Chat keeps model loaded; run attached with stdio passthrough.
	if [ -n "$PROMPT" ]; then
		exec "${cmd[@]}" --chat -p "$PROMPT"
	fi
	exec "${cmd[@]}" --chat
fi

cmd+=(-p "$PROMPT")

# asm-llm prints answer to stdout and metrics to stderr; capture separately.
tmp_err="$(mktemp)"
trap 'rm -f "$tmp_err"' EXIT
answer="$("${cmd[@]}" 2>"$tmp_err")" || { cat "$tmp_err" >&2; exit 1; }
metrics="$(grep -E '^(PREFILL_MS:|DECODE_MS:|DECODE_TOKENS:|PROMPT_TOKENS:)' "$tmp_err" | tail -n 1 || true)"

# Trim surrounding blank lines for clean capture (preserve internal spacing).
printf '%s' "$answer" | python3 -c 'import sys; s=sys.stdin.read(); sys.stdout.write(s.strip("\n") + ("\n" if s.strip("\n") else ""))'
if [ "$SHOW_METRICS" = "1" ] && [ -n "$metrics" ]; then
	printf '%s\n' "$metrics" >&2
fi
