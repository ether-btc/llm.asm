# Raon-1-nano (ik_llama.cpp) vs Qwen3.5-2B (llm.asm) — Raspberry Pi 500

**Date (UTC):** 2026-12-28 (bench run ~17:17Z–17:38Z)  
**Status:** measured, reproducible artifacts saved under `bench/raon-vs-qwen35/`.

## System

| Field | Value |
|---|---|
| Board | Raspberry Pi 500 Rev 1.0 |
| CPU | Cortex-A76 (ARMv8.2-A), 4 cores, aarch64 (`fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp`) |
| Max freq / governor | 2400 MHz / `performance` (observed 2400000 kHz during runs) |
| RAM | 8 GiB (`MemTotal 8256432 kB`), swap 11 GiB present |
| OS / kernel | Debian GNU/Linux 12 (bookworm), `6.12.119+rpt-rpi-2712`, aarch64 |
| Compiler | gcc (Debian 12.2.0-14+deb12u1) 12.2.0; cmake 3.25.1 |
| Thermals / throttle | `throttled=0x0` before/after; temp 46.3°C pre-Raon, 50.7°C post-Raon, 49.6°C post-llm.asm |

## Artifacts

| Artifact | Value |
|---|---|
| Raon model | `KRAFTON/Raon-1-nano-gguf` `raon-1-nano-Q4_K_M.gguf` (2,082,677,632 B; llama-bench reports `model_size=2097383104`, `n_params=3155977264`) |
| Raon sha256 | `90e9ea83613626457c1249bb85e8d8471dd8874e62b4fa707d40c96737d764b6` (matches HF LFS oid) |
| Raon source | https://huggingface.co/KRAFTON/Raon-1-nano-gguf (branch/file main) |
| Qwen model | `qwen35-2b-q4_0-v3.max64k.asmbin` (1.3G, max64k context) |
| Qwen sha256 | `51cb917d3aec0718d3b19104f64b3ca635d2f9c6421f72d5e6cbb439c33604d6` |
| ik_llama.cpp | `https://github.com/ikawrakow/ik_llama.cpp` `main` @ `8a618637240ea5ccc8094817c0a8a030f2c74895` ("json-schema-to-grammar : fix integer minimum/maximum bounds (#3364)") |
| ik_llama.cpp build | `cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON`; built targets `llama-bench`, `llama-cli` |
| llm.asm | `/mnt/usb32/omp-work/llm-asm-lfm3/src` `lfm3-arm64` @ `d0cde3f4d20df5f96e7c47ab9f7d9ab36efd7c73` |
| llm.asm binary | `01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm` (121K, 2026-12-28 14:58 CST), sha256 `0c2dd4070a07227bafacde9c0cd4a11a21568116cee581b4335c498e22fee4a8` |
| llm.asm build flags | `DOTPROD=1 THREADS=1 PREFILL=1 TEXT=1` (ARM64 asm engine) |

## Method

- CPU governor pinned to `performance`, 4 threads (`-t 4`).
- No other heavy workload during measurement; `throttled=0x0` observed.
- Raon: `llama-bench -m .../raon-1-nano-Q4_K_M.gguf -t 4 -p 128,512,1024 -n 128 -r 5 -o json` (warmup default on, flash_attn on, mmap on, f16 KV). Raw: `raon-llama-bench.json`.
- Qwen/llm.asm: 1 warmup + 5 measured runs per prompt size; synthetic token-ID prompt (`--tokens 1..N` for 128/1024, offset 10000.. for 512 rerun), `-n 128`, `-t 4`; per-run internal timers parsed from `PREFILL_MS/DECODE_MS/PROMPT_TOKENS/DECODE_TOKENS`. Raw: `llm-asm-results.json`, `llm-asm-results-512-rerun.json`.
- Memory: peak RSS via `/usr/bin/time -v` on a small generation (separate from throughput runs). llama-bench reported `rss_hwm_mib=-1`.
- Correctness smoke: both engines loaded and generated tokens. Raon ChatML sanity (`<|im_start|>user ... <|im_end|><|im_start|>assistant` + `<think>` token, `llama-cli -f prompt.txt -t 4 -c 4096 -n 256 --temp 0.1`, clean prompt file, no ZWSP) produced coherent answer ("Zero-copy mmap lets a program map memory directly into a file without copying the data..." / avoids duplication overhead). Earlier prompt attempts accidentally contained a ZWSP in the typed `<think>` token (artifacts kept); model still answered coherently. Post-hoc clean sanity run logged 0.78 tok/s decode because system load was high (~7.4) at that moment; benchmark throughput numbers were measured earlier under recorded lower-load/no-throttle conditions. Raw no-template prompt produced garbled repetition (prompt-format issue, not model). llm.asm chat probe (`-p 'Hello' -n 8`, chat mode) produced coherent text ("Hello! How can I help you today").

## Results (throughput)

### Prompt processing (pp, tokens/s, higher is better)

| System | pp128 | pp512 | pp1024 |
|---|---:|---:|---:|
| Raon-1-nano Q4_K_M / ik_llama.cpp | **50.86** ± 3.10 (med 51.25, min 45.99, max 54.65) | **53.15** ± 2.11 (med 52.47, min 50.43, max 55.56) | **48.77** ± 7.18 (med 50.85, min 36.13, max 53.68) |
| Qwen3.5-2B Q4_0 max64k / llm.asm | 16.56 ± 1.25 (med 16.83, min 14.81, max 18.10) | 13.88 ± 0.98 (med 14.26, min 12.22, max 14.68) | 13.00 ± 0.49 (med 13.07, min 12.19, max 13.51) |

### Text generation (tg, tokens/s, higher is better)

| System | tg128 (after short/128 prompt) | tg128 after pp512 | tg128 after pp1024 |
|---|---:|---:|---:|
| Raon-1-nano Q4_K_M / ik_llama.cpp | **6.14** ± 1.14 (med 6.59, min 4.16, max 6.92) | n/a (llama-bench tg test used n_prompt=0) | n/a |
| Qwen3.5-2B Q4_0 max64k / llm.asm | 5.97 ± 0.35 (med 6.08, min 5.37, max 6.24) | 5.32 ± 0.41 (med 5.51, min 4.69, max 5.71) | 5.34 ± 0.11 (med 5.33, min 5.20, max 5.46) |

### Memory (peak RSS, /usr/bin/time -v)

| System | Peak RSS | Model file |
|---|---:|---:|
| Raon-1-nano Q4_K_M / ik_llama.cpp (`llama-cli -c 512 -n 8`) | 2,214,432 kB (~2.11 GiB) | 2.0 GiB |
| Qwen3.5-2B Q4_0 max64k / llm.asm (`-n 8`, 16-token prompt) | 1,307,696 kB (~1.28 GiB) | 1.3 GiB |

## Raw samples

Raon llama-bench (ns per run, 5 samples each):
- pp128: `[2495513234, 2497663768, 2342179272, 2783032870, 2504322628]` ns => `[51.29, 51.25, 54.65, 45.99, 51.11]` tok/s
- pp512: `[9309141265, 10153334495, 9793028531, 9758856432, 9216092371]` ns => `[55.00, 50.43, 52.28, 52.47, 55.56]` tok/s
- pp1024: `[19076693853, 19437624473, 20268218436, 28338868349, 20137696661]` ns => `[53.68, 52.68, 50.52, 36.13, 50.85]` tok/s (outlier last-2nd)
- tg128: `[19421838761, 18489287934, 18857686558, 20456943717, 30774942840]` ns => `[6.59, 6.92, 6.79, 6.26, 4.16]` tok/s (outlier last)

llm.asm per-run JSON: see `llm-asm-results.json` and `llm-asm-results-512-rerun.json`.

## Caveats (publish with results)

- **Not a model-quality comparison.** Different models/tasks/strengths (Raon is Korean/English instruction+tool-call tuned; Qwen3.5-2B is a general small model). Only throughput/latency/resource on this hardware.
- **Different architectures.** Raon-1-nano: 3.1B total (1.596B per-layer embeddings + ~1.53B effective compute), hybrid 18 RDA (linear, recurrent, fixed-state) + 6 Gated MLA, 259,840 vocab, NoPE, Raon-mHC 4-stream, per-layer embedding 256/layer. Qwen3.5-2B: 2B-class hybrid (GatedDeltaNet/full-attn per llm.asm plan), 151936 vocab. Parameter counts and "effective compute" are not equivalent.
- **Different quantization.** Raon `Q4_K_M` (gguf) vs Qwen `Q4_0` (asmbin). Q4_K_M is typically higher quality/size than Q4_0 at same nominal bits.
- **Different runtimes.** ik_llama.cpp is a general GGUF engine (CPU-optimized, Raon-specific fused SiTU/MLA paths present). llm.asm is a purpose-built pure-ASM ARM64 engine for Qwen3.5. This measures *systems*, not just models.
- **Tokenizer/token count semantics differ.** tok/s is model tokens per second; cross-model tokens are not equal bytes/words.
- **Benchmark harness difference.** llama-bench measures inside one process (model loaded once, warmup on). llm.asm runs each measurement as a fresh process invocation (model mmap'd per run; warm page cache; internal PREFILL_MS/DECODE_MS exclude process startup but wall_s includes it).
- **llm.asm 512-token tg anomaly (fixed).** Initial synthetic prompt (`1..512 mod 1000`) caused early EOS (7 decode tokens). Reran pp=512 with offset token IDs (`10000+`) producing full 128-token decode; rerun values (pp and tg) used for the pp=512 row. Original 512 prefill was similar (14.56 tok/s mean) but decode was invalid.
- **Raon prefill note.** Model card: "RDA processes prompt tokens sequentially, so long-prompt prefill can be slow." ik_llama.cpp includes Raon-prefill optimizations (PRs 2799/2804/2763 family); measured pp is good at these sizes.
- **Variance.** Raon pp1024 and tg128 show one outlier each (36.1 / 4.16 tok/s); raw samples included. No throttling observed (`throttled=0x0`).
- **Single host, single run session.** For publication, repeat on a cold-boot idle system and add power/clock telemetry.

## Reproduce

```sh
# Raon (ik_llama.cpp)
git clone https://github.com/ikawrakow/ik_llama.cpp && cd ik_llama.cpp && git checkout 8a618637
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build build --config Release -j4 --target llama-bench llama-cli
./build/bin/llama-bench -m /path/raon-1-nano-Q4_K_M.gguf -t 4 -p 128,512,1024 -n 128 -r 5 -o json

# Qwen3.5 2B (llm.asm, repo at commit above)
# binary: 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm
python3 bench/raon-vs-qwen35/bench_llm_asm.py \
  --bin .../asm-llm --model .../qwen35-2b-q4_0-v3.max64k.asmbin \
  --threads 4 --prompt-tokens 128 512 1024 --n-gen 128 --repeats 5 --warmup 1 \
  --out llm-asm-results.json
```

## Files

- `summary.md` (this report)
- `METHODOLOGY.md`
- `system.txt`, `versions.txt`, `pre_bench_state.txt`, `post_raon_state.txt`, `post_llm_asm_state.txt`
- `raon-llama-bench.json`, `raon-llama-bench.stderr`
- `llm-asm-results.json`, `llm-asm-results-512-rerun.json`
- `bench_llm_asm.py`
- `raon-sanity*.txt` (non-chat-template smoke; garbled, prompt-format issue)
