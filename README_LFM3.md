# llm.asm LFM3 (ARM64 Linux, Phase 1)

Linux userspace ARM64 port/adaptation of `llm.asm` Phase 1 for **LFM3** (LiquidAI), built on Pi 500 (Cortex-A76, Debian 12, 8 GB).

- Base engine: `alesha-pro/llm.asm` (`01-qwen3-inference/arm64` + `shared/arm64`)
- LFM3 reference: `FyrbyAdditive/llm.asm-pi5` pinned at `d11cc7e` (MIT), see `ref/llm.asm-pi5/`
- Working source: `src/` (branch `lfm3-arm64`)

## What works

- GGUF (`LFM3-1.7B-QAD-Q4_0.gguf`) → `.asmbin` v7 export (`scripts/export_lfm3.py`)
- LFM3 forward pass in pure arm64 asm (`lfm3_forward.S`): Q6_K embedding/lm_head, Q4_0 projections/FFN, conv/attention/FFN layers, RoPE (full/near), fp16 KV cache, sliding-window ring.
- Greedy token parity with llama.cpp (8-token prompt `Hello`): `20,358,998,1171,310,1341,836,278`.
- Coherent generation (chat template). Qwen3 smoke still passes.

## Build

```sh
cd /mnt/usb32/omp-work/llm-asm-lfm3/src
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 all
```

Binary: `src/01-qwen3-inference/arm64/build/dotprod/threads/text/asm-llm`

## Export model

```sh
cd /mnt/usb32/omp-work/llm-asm-lfm3
# source GGUF (QAD-Q4_0): models/LFM3-1.7B-QAD-Q4_0.gguf
python3 src/scripts/export_lfm3.py \
  --gguf models/LFM3-1.7B-QAD-Q4_0.gguf \
  --out  models/lfm3-1.7b-qad-q4_0.max64k.asmbin \
  --max-seq 65536
```

## Run

```sh
cd /mnt/usb32/omp-work/llm-asm-lfm3/src
./01-qwen3-inference/arm64/build/dotprod/threads/text/asm-llm \
  -m ../models/lfm3-1.7b-qad-q4_0.max64k.asmbin \
  -p "Explain what a hash table is in one paragraph." -n 64 --raw
```

## Checks

```sh
cd /mnt/usb32/omp-work/llm-asm-lfm3/src
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 smoke   # Qwen3 regression
python3 scripts/test_export_lfm3.py                                  # synthetic export/layout
```

## Notes

- Q6_K rows are stored linear (`q[k] int8 (value-32), sc[k/16] int8, d[k/256] fp16`); re-export if using an older asmbin.
- KV cache is per attention layer (full=`max_seq`, sliding=`sliding_window+1`); conv layers keep only conv state. 64k max_seq fits 8 GB (~1.8 GB model+arena).
- lm_head is a fused NEON Q6_K dot (correct, still a perf target for a dedicated matvec kernel).
- No llama.cpp benchmark was run; llama.cpp was used only as a correctness reference.
