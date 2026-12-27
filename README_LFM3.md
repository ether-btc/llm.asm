# LFM3 arm64 (Linux userspace)

Pure-asm AArch64 Linux variant of `llm.asm` for LFM3 (tested: `LiquidAI/LFM3-1.7B-QAD-Q4_0.gguf` on Raspberry Pi 500, Cortex-A76).

## Build

```sh
cd /mnt/usb32/omp-work/llm-asm-lfm3/src
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 all
```

Binary: `01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm`

## Smoke / parity

```sh
# Qwen3 baseline (must stay green)
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 smoke

# Full gate (smoke + loader guard + LFM3 parity + chat smoke + thread smoke)
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 check

# LFM3 greedy parity (8 tokens, raw)
timeout 600 ./01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm \
  -m ../models/lfm3-1.7b-qad-q4_0.max64k.asmbin \
  --tokens 35808 --print-tokens -n 8
# expect: GEN_TOKENS:20,358,998,1171,310,1341,836,278
```

## Run (chat)

```sh
./01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm \
  -m ../models/lfm3-1.7b-qad-q4_0.max64k.asmbin \
  --system "You are a helpful assistant. Answer briefly and directly." \
  -p "Explain what a hash table is in three short paragraphs." \
  -n 320 --temp 60 --top-k 40 --seed 42 --repeat-penalty 115
```

Multi-turn REPL (stdin, line-by-line):

```sh
./01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm \
  -m ../models/lfm3-1.7b-qad-q4_0.max64k.asmbin --chat \
  --system "You are a helpful assistant. Answer briefly." \
  -p "Say hi in one word." -n 64 --temp 0
```

Notes:
- LFM3 chat defaults to no-think (`<think></think>` prefill) for direct answers; pass `--think` to opt in.
- `--max-think-tokens N` caps hidden reasoning when thinking is enabled.
- `--chat` commands: `/reset` (rewind to initial prompt/KV position), `/stats` (context usage), `/exit` or EOF.
- Chat exits cleanly near the 65536-token prompt buffer limit (model context may be lower).
- `--raw` prints raw prompt completion (no chat wrapper).
- Build flags: `DOTPROD=1` for sdot kernels, `THREADS=1` enables `-t N`, `PREFILL=1` enables batched prefill, `TEXT=1` enables `-p`.
- Performance/RPi5: `-t 2`..`-t 4` uses worker threads for Q4 projections/lm_head; `-t 4` is fastest but can saturate all cores. For a responsive Pi, prefer `nice -n 10 ... -t 2` (or `-t 3`).

## Local omp delegate (runtime smoke/debug)

For testing the local runtime during real work (not a trustworthy coding subagent):

```sh
# one-shot local delegate (responsive defaults: nice -n 10, -t 2, temp 0, no-think)
scripts/ask_lfm3.sh -n 64 --metrics "Summarize: <small text>"

# real code snippet -> prompt
sed -n '406,430p' 01-qwen3-inference/arm64/q4.S | \
  scripts/ask_lfm3.sh --stdin -n 80 --metrics --system "You are a terse coding assistant. Answer from the code only." \
  --prompt "In 2 bullets, what does this function do?"

# resident interactive REPL (model stays loaded)
scripts/ask_lfm3.sh --chat
```

OMP project wiring: `.mcp.json` exposes MCP tool `ask_lfm3` (`lfm3-local`) for this repo. The wrapper is the stable interface; the 1.7B model is useful for runtime/debug smoke, not reliable agentic delegation.
