# Benchmark: Raon-1-nano (ik_llama.cpp) vs Qwen3.5-2B (llm.asm) on Raspberry Pi 500

## Goal
Publishable, reproducible throughput/memory comparison of two small-LLM inference stacks on the same Raspberry Pi 500:

- **Raon-1-nano Q4_K_M** (`KRAFTON/Raon-1-nano-gguf`, 2.08 GiB GGUF) via **ik_llama.cpp** (Raon-1-nano support merged, PR #2903; Raon-specific opts present).
- **Qwen3.5-2B Q4_0 max64k** (`qwen35-2b-q4_0-v3.max64k.asmbin`, 1.3 GiB) via **llm.asm** pure-ASM ARM64 engine (DOTPROD=1 THREADS=1 PREFILL=1 TEXT=1).

Not a model-quality benchmark. Throughput/latency/resource benchmark on identical hardware.

## Hardware / OS (capture verbatim)
- Board: Raspberry Pi 500 Rev 1.0
- SoC/CPU: Cortex-A76 (aarch64), 4 cores, max 2400 MHz (`scaling_governor=performance`)
- RAM: 8 GiB (MemTotal ~8256432 kB)
- Kernel/OS: 6.12.119+rpt-rpi-2712, Debian/RPi OS (`/etc/os-release` captured)
- Thermals/throttle: record `vcgencmd get_throttled` and `/sys/class/thermal/thermal_zone0/temp` before/after each suite; abort if throttled != 0x0.
- Power: stock Pi 500 power (document exact supply if known).

## Artifacts (pin + hash)
- Raon GGUF: `KRAFTON/Raon-1-nano-gguf` `raon-1-nano-Q4_K_M.gguf`, sha256 recorded, source URL recorded.
- Qwen asmbin: `qwen35-2b-q4_0-v3.max64k.asmbin`, sha256 recorded.
- ik_llama.cpp: git commit recorded, `cmake -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` (ARCH_FLAGS logged), gcc version recorded.
- llm.asm: git commit recorded (`/mnt/usb32/omp-work/llm-asm-lfm3/src`), binary path + build flags (DOTPROD=1 THREADS=1 PREFILL=1 TEXT=1) recorded.

## Metrics
- **Prompt processing (pp)**: tokens/s for prompt lengths {128, 512, 1024} (synthetic/token-id prompt), generation n=0 or minimal as tool allows.
- **Text generation (tg)**: tokens/s for n=128 generated tokens after short prompt (and optionally after 512-token prompt).
- **TTFT / prefill latency**: ms to first token / prefill ms.
- **Memory**: peak RSS (VmHWM) / USS where measurable; model file size; note page-cache state.
- **Correctness smoke**: one coherent short generation captured per engine (not scored).

## Protocol
- CPU governor `performance`, threads fixed to 4 (`-t 4` / `-t 4`).
- No other heavy workload; record `uptime`, `free -h`, temp, throttled.
- Warmup: 1 discarded warmup run per configuration (loads model/pages).
- Repeats: >=3 measured runs per data point; report median, min, max, mean, stdev.
- For llama-bench: `-r 3` (or more) per test; capture raw JSON/CSV output.
- For llm.asm: run the binary N times (warm page cache) with identical args; parse `PREFILL_MS`, `DECODE_MS`, `PROMPT_TOKENS`, `DECODE_TOKENS`. Also record one cold run (cache dropped only if safe/authorized; otherwise label as "first-run/cold cache state unknown").
- Same machine, same session, back-to-back where possible; record timestamps.

## Fairness / caveats (must publish)
- Different models: Raon-1-nano 3.1B total (1.596B per-layer embeddings + ~1.53B effective), hybrid 18 RDA + 6 gated MLA, 259,840 vocab, NoPE; Qwen3.5-2B 2B-class, different arch/tokenizer. Tokenizers differ => tok/s is engine+model-specific; report tokens and also chars/bytes where practical.
- Different runtimes: ik_llama.cpp is a general GGUF runtime with generic kernels; llm.asm is a purpose-built pure-ASM engine for Qwen3.5 only. This is an implementation comparison as much as a model comparison.
- Quantization differs (Q4_K_M vs Q4_0). Note.
- Context/KV: Raon uses fixed RDA state + KV only for 6 MLA layers (~7 KiB/token BF16 per card); Qwen3.5 uses its own hybrid layout. Bench uses small contexts (<=1024 prompt) to avoid confounding memory pressure.
- Raon model card notes "RDA processes prompt tokens sequentially, so long-prompt prefill can be slow" and requires KRAFTON-fork-compatible build.
- The llm.asm binary loads/maps model per invocation (non-server CLI) unless server mode is used; we report warm-cache CLI runs for simplicity and note this.

## Commands (planned)
### ik_llama.cpp / llama-bench
```sh
./build/bin/llama-bench -m ~/models/raon/raon-1-nano-Q4_K_M.gguf \
  -t 4 -p 128,512,1024 -n 0,128 -r 5 -o json
./build/bin/llama-bench -m ~/models/raon/raon-1-nano-Q4_K_M.gguf \
  -t 4 -p 512 -n 128 -r 5 -o csv
```
(Exact flags adjusted to ik_llama.cpp supported options; `--help` captured.)

### llm.asm (Qwen3.5-2B)
```sh
BIN=.../01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm
MODEL=.../models/qwen35-2b-q4_0-v3.max64k.asmbin
# prompt = N token ids (1,2,3,...,N) for controlled pp; -n 128 for tg
$BIN -m $MODEL -t 4 --tokens "$(seq -s, 1 128)" -n 128 2>run.stderr
```
Parse `PREFILL_MS PROMPT_TOKENS DECODE_MS DECODE_TOKENS`.

## Outputs
- `system.txt` - hardware/software snapshot
- `versions.txt` - commits, hashes, build flags
- `llama-bench.json` / `.csv` / raw logs
- `llm-asm-runs.jsonl` / raw stderr logs
- `summary.md` - table + caveats
