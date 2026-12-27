# LFM3 arm64 (Linux userspace) — DEPRECATED

> **Deprecated.** LFM3 is no longer wired into omp and is not the supported local model path. Use Qwen3.5 via `scripts/openai_compat_shim.py` (see top-level `../README_LFM3.md`). This file is kept as historical reference.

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

## Local omp delegate (deprecated)

LFM3 omp wiring and delegate scripts (`.mcp.json`, `scripts/ask_lfm3.sh`, `scripts/lfm3_mcp_server.py`, `scripts/test_lfm3_delegate.py`) were removed. Use `scripts/openai_compat_shim.py` for local Qwen3.5 inference.
