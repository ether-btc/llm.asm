# llm.asm ARM64 Phase 1 — LFM3 adaptation plan (pausable/resumable)

Status: **COMPLETE (Phase 1 LFM3 on Pi 500, pausable/resumable)** (2026-12-27)
Owner: agent session on this Pi 500
Last action: local LFM3 omp-runtime delegate wiring (2026-12-27): added `scripts/ask_lfm3.sh` (safe one-shot local delegate: `nice -n 10 -t 2` defaults, clean stdout, optional stderr metrics, `--chat/--stdin/--prompt`) and `scripts/lfm3_mcp_server.py` + `.mcp.json` (project MCP tool `ask_lfm3`, server `lfm3-local`) so omp sessions can run local LFM3 runtime smoke/debug calls during real work; NOT registered as an omp provider/agent model (1.7B is not reliable for tool-using subagents). Real-codebase smoke: explained `q4.S:matmul_q4_0_4tok_range` via wrapper (runtime OK, answer weak/partial; `PREFILL_MS:20886 DECODE_MS:9234 DECODE_TOKENS:80 PROMPT_TOKENS:435`).
Next action (polish): add a tiny smoke test for the local delegate wrapper/MCP server (no model load in unit test; real-model smoke already manual), document the delegate workflow in README, then judge/steer (mcode, or commandcode/opencode substitute if rate-limited). Optional later only if measured need appears: deeper Q4 kernel micro-opts / batched-attention tuning (bandwidth-bound), 64k soak (skipped), broader llama.cpp bench (skipped by constraint). Remaining hardening gap: loader/forward not formally proven for every inner field deref (sectional/end-range checks + 149-case mutator smoke in place).

## 0. Goal (exact)

Build a **Linux userspace `llm.asm` variant (AArch64, Debian/Pi OS, runs on this Pi 500 under the current OS)** that can run **LFM3 text models** (primary target: `LiquidAI/LFM3-1.7B`, GGUF Q4_K_M available) with the llm.asm-style pure-asm/no-libc engine approach used by Phase 1.

Not in scope (for this project):
- llama.cpp route (rejected by user for speed-path preference).
- Bare-metal llm.asm-pi5 boot image (cannot run inside this Linux session; different runtime).
- x86/RTX 00-engine flagship.
- Qwen4-35B or any model that does not fit 8 GB.

## 1. Baseline (known-good, verified this session)

Machine: Raspberry Pi 500 Rev 1.0, Cortex-A76 (aarch64), 8 GB RAM, Debian 12 bookworm, kernel `6.12.119+rpt-rpi-2712`, `/mnt/usb32` mounted (writable workdir).

Working base clone (do not break):
- `/mnt/usb32/omp-work/llm.asm` (upstream `alesha-pro/llm.asm`, shallow clone)
- Built binary: `/mnt/usb32/omp-work/llm.asm/01-qwen3-inference/arm64/build/dotprod/threads/text/asm-llm`
- Build that worked: `make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 -j4`
- Smoke: `make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 smoke` => `PASS 7 prompts / 56 token IDs`

Required local fixes already applied to this clone (keep/reapply on fresh clone):
1. `shared/arm64/math.S`: inserted `D_ZERO_PAD` at start of `mc_d` table so no referenced constant is at offset 0 (binutils 2.40 link quirk: `R_AARCH64_LDST64_ABS_LO12_NC` against abs-0 symbol failed).
2. `shared/arm64/linux.mk`: DOTPROD arch changed `-march=armv8-a+dotprod` -> `-march=armv8.2-a+dotprod` (Debian binutils 2.40 rejects `sdot` under `armv8-a+dotprod` but accepts `armv8.2-a+dotprod`).

Measured baseline (Qwen3-0.6B Q8_0, 64K-capable engine, this Pi): ~16.3 tok/s decode @ `-t 2` (DOTPROD), 4 threads slower (memory-bandwidth bound). `llama-bench` on existing `qwen2.5-1.5b-instruct-q5_k_m.gguf` (llama.cpp, 2t) = 7.55 tok/s decode for comparison.

## 2. Target model (primary)

`LiquidAI/LFM3-1.7B` (text-only LFM3). HF config (`config.json`) key facts:
- arch `Lfm3ForCausalLM`, `model_type=lfm3`, dtype bfloat16
- `hidden_size=2048`, `intermediate_size=7680` (FFN), `num_hidden_layers=24`
- `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=128`
- `vocab_size=128000`, `tie_word_embeddings=true`
- `max_position_embeddings=262144`, `norm_eps=1e-05`
- hybrid `layer_types` (24): pattern `conv, conv, full_attention, conv, sliding_attention, ... , full_attention, conv` (5 full_attention, 5 sliding_attention, 14 conv)
- `conv_L_cache=7`, `conv_bias=false`, `sliding_window=256`, `use_sandwich_norm=true`
- RoPE per attention type: `full_attention` rope_theta=1,000,000 partial_rotary_factor=0.5; `sliding_attention` rope_theta=10,000
- tokens: bos=124894 eos=124900 pad=124893
- quant target for Pi 8GB: **QAD-Q4_0 GGUF (~0.99 GB, preferred)**; Q4_K_M (~1.10 GB) as fallback. (Decision 2026-12-25: go with QAD-Q4_0 — smaller/faster on CPU, good tool-calling accuracy.) Must remain >=64K context capable per Hermes; engine must not hard-limit below practical 64K.

## 3. Architecture delta (why this is non-trivial)

Phase 1 is Qwen3-only:
- uniform transformer layers (attention + MLP), RoPE as Qwen3 does it, RMSNorm, SwiGLU
- Qwen3 tokenizer / BPE merge format as exported
- `.asmbin` v1/v2/v4 (Q8_0/Q4_0, FP16/FP32 scales), uniform layer stride, Qwen3 header fields
- no convolution layers, no sliding-window attention variant, no sandwich norm, no per-layer-type dispatch

LFM3 needs:
- per-layer-type dispatch: `conv` vs `full_attention` vs `sliding_attention`
- short-conv block (conv_L_cache=7, depthwise/causal conv form per LFM3) + FFN
- attention block with sliding-window for some layers and full for others; per-type RoPE params (theta + partial_rotary_factor 0.5 on full_attention)
- sandwich norm (norm before/after sub-block as per LFM3)
- tied embeddings, different vocab/tokenizer ids
- new weight names/shapes and export layout
- 256K max pos is theoretical; runtime cap must be memory-safe on 8 GB.

## 4. Strategy (recommended)

**Do not rewrite from scratch.** Extend Phase 1 in place as a new model backend (`lfm3`) while preserving Qwen3 behavior.

Reference for LFM3 math/structure (proven on Pi 5 A64, but bare-metal runtime):
- `https://github.com/FyrbyAdditive/llm.asm-pi5` files: `engine/lfm3.s`, `engine/lfm3mm.s`, `engine/lfm3out.s`, `engine/lfm3x.s`, `engine/matmul4.s`, `engine/tokenizer.s`, `engine/constants.inc`, `tools/lfm3_export.py` (fetch when needed).
- Keep in mind runtime differences: pi5 is bare-metal boot image (no Linux syscalls, custom memory layout, BSS/arena model); Phase 1 is Linux ELF, mmap, syscalls, argv/stdin/stdout.

Format decision (Milestone 0): prefer **`.asmbin` v7-style layout compatible with pi5 LFM3 export semantics** (or a documented v7a) so export + engine agree. Alternative is direct GGUF load, but that is a larger loader/parser change and diverges from llm.asm conventions. **Default: .asmbin path.**

## 5. File-by-file plan

Legend: `[ ]` todo, `[~]` in progress, `[x]` done, `[!]` blocked, `[-]` skipped (with reason)

### Milestone 0 — Freeze baseline / decisions (resume point)
- [x] M0.1 Confirm clean baseline still builds/tests from `/mnt/usb32/omp-work/llm.asm` (`DOTPROD=1 THREADS=1 TEXT=1 smoke`). **PASS 2026-12-25** (`DOTPROD=1 THREADS=1 TEXT=1 smoke` => `PASS 7 prompts / 56 token IDs`; also prompt/generation bounds, context overflow, EOS, malformed headers/tensor ranges, argmax NaN cases all PASS).
- [x] M0.2 Create working branch/worktree for adaptation (do not dirty baseline). **Done 2026-12-25.** Choice: `cp -a /mnt/usb32/omp-work/llm.asm /mnt/usb32/omp-work/llm-asm-lfm3/src` (34M, models already removed), then `git checkout -b lfm3-arm64` in `src`. Baseline remains at `/mnt/usb32/omp-work/llm.asm` (untouched). Working copy `src` is on branch `lfm3-arm64` @ `55aa033` with the same 2 verified dirty local fixes (`shared/arm64/linux.mk`, `shared/arm64/math.S`).
- [x] M0.3 Lock format decision: `.asmbin` v7-compatible for LFM3. **Done 2026-12-25.** Wrote `/mnt/usb32/omp-work/llm-asm-lfm3/docs/LFM3_ASMBIN.md` (v7 header/sections/layer kinds/rotations/tokenizer/embedding notes; deltas + verification checklist; flags QAD/Q4 block-format confirmation needed at M1.1/M4.1).
- [x] M0.4 Fetch llm.asm-pi5 reference files needed (pin commit hash). **Done 2026-12-25.** Pinned `FyrbyAdditive/llm.asm-pi5` @ `d11cc7e4e3f307f309889d1ec121cb6ad7b386fe` ("Started by the boot loader..." 2026-12-25T16:26:50Z). Saved to `/mnt/usb32/omp-work/llm-asm-lfm3/ref/llm.asm-pi5/` (`COMMIT`, `SOURCE`, `engine/{lfm3,lfm3mm,lfm3out,lfm3x,matmul4,matmul,tokenizer,constants,transformer}.s`, `tools/lfm3_export.py`, `docs/DESIGN.md`).

### Milestone 1 — Model export (Python, host-side)  (can run on this Pi)
- [x] M1.1 `scripts/export_lfm3.py` (new): GGUF -> `.asmbin` v7-compatible exporter. **Done 2026-12-25** at `/mnt/usb32/omp-work/llm-asm-lfm3/src/scripts/export_lfm3.py` (syntax-checked, `--help` OK). Ported/adapted from pinned pi5 `tools/lfm3_export.py` (`d11cc7e`, MIT) with MTP/head removed and Linux/CLI adjustments.
  - Inputs: `--gguf`, `--out`, `--max-seq` (default 8192). (GGUF chosen as primary because QAD-Q4_0 is distributed as GGUF with ready Q4_0/Q6_K tensors; HF-safetensors+requant path deferred.)
  - Maps LFM3 tensor names (embed, per-layer conv/attn/ffn/norms, final norm, tied lm_head). 
  - Encodes per-layer kind from `head_count_kv`/`sliding_window_pattern`.
  - Encodes RoPE/theta/partial_rotary/sliding_window/conv_L_cache in header/rotations.
  - Tokenizer packing ported from pi5 reference (b2t/offsets/bytes/ht/cls/vt).
  - Validation present: arch/tensor type checks, shape asserts, 64B alignment, 8192-rotation SHA256 check.
  - Confirmed from remote GGUF header (QAD-Q4_0): `Q6_K token_embd.weight [2048,128000]`, `Q4_0` projections, `F32` norms/conv/rope_freqs — matches exporter assumptions.
- [x] M1.2 `scripts/test_export_lfm3.py`: synthetic LFM3-shaped GGUF fixture (tiny dims) exported and validated. **PASS 2026-12-25** (`python3 scripts/test_export_lfm3.py` => `OK`, layer kinds `[0,1,2]`, header/offsets/alignment/file_size validated).
- [x] M1.3 Export real `LFM3-1.7B` to asmbin on this Pi. **Done 2026-12-25.**
  - Download: `hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-QAD-Q4_0.gguf --local-dir /mnt/usb32/omp-work/llm-asm-lfm3/models`
  - GGUF: `LFM3-1.7B-QAD-Q4_0.gguf` (1001M, 2026-12-25)
  - Export cmd: `cd /mnt/usb32/omp-work/llm-asm-lfm3 && python3 src/scripts/export_lfm3.py --gguf models/LFM3-1.7B-QAD-Q4_0.gguf --out models/lfm3-1.7b-qad-q4_0.max64k.asmbin --max-seq 65536`
  - Output: `models/lfm3-1.7b-qad-q4_0.max64k.asmbin` (1,184,842,304 bytes, 1.2G)
  - SHA256: `eba80718c470fc6547af13aeb0f5fdbc8ca98701021544d60473b63b8dec7c72`
  - Header: dim=2048 hidden=7680 layers=24 heads=16 kv=4 head_dim=128 vocab=128000 max_seq=65536 eos=(124900,124895) conv_L=7 sliding_window=256 rope full=1e6 near=10000
  - Offsets: tok=128 emb=10827840 layers=291403840 final_norm=1117725248 rot=1117733440 size=1184842304

### Milestone 2 — Engine header/constants/runtime layout
- [x] M2.1 `01-qwen3-inference/arm64/constants.inc`: add LFM3 header/version/constants (ASMBIN v7, layer kind enum CONV/FULL_ATTN/SLIDING_ATTN, CTX offsets for conv cache / sliding KV / per-layer metadata pointers). **Done 2026-12-25.** Added additive LFM3 section (v7, KIND_CONV/FULL/NEAR, WINDOW/TAPS, tokenizer CLS/VT offsets, LFM3 token IDs, LFM3_CTX_* extension offsets, ARCH ids). Qwen3 constants unchanged. Verified: `make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 smoke` PASS in `src`.
- [x] M2.2 `01-qwen3-inference/arm64/lfm3.inc` (new) or extend constants: LFM3-specific struct offsets (model header, layer desc, ctx). **Done 2026-12-25.** Added `src/01-qwen3-inference/arm64/lfm3.inc` (v7 header aliases, on-disk layer block layout for conv/attn+FFN, runtime per-layer meta record `LFM3_LM_*`, tokenizer v6 header offsets, Q4_0/Q6_K block constants). Runtime layout is M3-owned and may evolve. Smoke still PASS.
- [x] M2.3 `01-qwen3-inference/arm64/main.S`: detect model version/arch (v1/v2/v4 Qwen3 vs v7 LFM3) and dispatch to `model_init_qwen3` / `model_init_lfm3` and `forward_qwen3` / `forward_lfm3` (or unified entry with arch flag). **Done 2026-12-25.** Wired in `transformer.S`: v7 header accepted -> `lfm3_model_init` stub; `g_model_arch` flag set; `transformer_forward` tail-dispatches to `lfm3_forward` when arch!=0. Added `lfm3_stub.S` (returns "lfm3 model support not implemented yet (M3)") and Makefile object. Qwen3 smoke PASS. v7 dispatch confirmed (running exported LFM3 asmbin prints stub message, not "bad header").
- [x] M2.4 `01-qwen3-inference/arm64/text.S` / tokenizer path: support LFM3 tokenizer format/ids (BOS/EOS/pad/special tokens from header or LFM3 defaults). **Done 2026-12-25 (minimal).** Core BPE unchanged (same b2t/offsets/ht layout). Added arch-aware chat template selection via `g_model_arch`: Qwen3 template unchanged; LFM3 template uses LFM3 token IDs (`<|im_start|>user\n` / `<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n`). CLS/VT tables not yet used (defer). Qwen3 smoke PASS.

### Milestone 3 — LFM3 forward pass (core)
- [~] M3.1 `01-qwen3-inference/arm64/lfm3_forward.S` (new): model init + forward for LFM3. **Correctness fixed 2026-12-26; Q4 projections threaded 2026-12-27 (1/2/4tok row-split workers).**
  - [x] `model_init_lfm3`: validates v7 header, fills ctx dims/pointers/EOS/rot pointers, allocates arena (scratch + KV cache + conv state + logits), defaults max_seq to exported header max_seq (64k-capable); user override clamped to header max.
  - [x] Layer metadata walk in init (v7 on-disk layout -> per-layer `LFM3_LM_*` records: kind/norms/weight ptrs/FFN ptrs/next).
  - [x] `emb_row_q6k` ported (Q6_K dequant). **Fixed 2026-12-26:** exporter stores permuted q (`rows_q6` transpose); dequant now unpermutes on read (embedding + tied lm_head).
  - [x] Forward loop: embed -> per-layer dispatch (CONV/ATTN) -> FFN (norm2, gate/up Q4_0 matmul, silu_mul, down Q4_0 matmul, norm3, residual) -> final RMSNorm -> tied Q6_K lm_head logits.
  - [x] Attention operator (first pass): pre-norm, Q/K/V/gate Q4_0 projections, per-head QK RMSNorm, RoPE via existing `rope_apply` (FULL/NEAR cos tables), fp16 KV store, scalar GQA attention (NEAR window 256), sigmoid gate per head, out proj, post-norm residual.
  - [x] Conv operator (first pass): pre-norm, in_proj Q4_0 (3*dim) -> Bx=u=seg0*seg2 -> depthwise conv over TAPS=7 ring state with [TAPS,dim] weights -> C gate (seg1) -> out_proj Q4_0 -> post-norm residual.
  - [x] Correctness pass (2026-12-26): root cause was Q6_K dequant permutation, not conv/attn/rope/cache. Greedy parity vs llama.cpp (`Hello`, 8 tokens): asm `20,358,998,1171,310,1341,836,278` == llama.cpp. Coherent chat output confirmed (`-p "Hello" -n 32 --raw`).
  - [~] lm_head perf: fused Q6_K dequant+dot (no temp buffer), NEON 16-wide inner loop, linear q layout in exporter/runtime (re-export required). 16 tokens / 5.82s wall incl. load on Pi 500 (single-thread build). Further: dedicated Q6_K matvec kernel / better blocking.
  - [~] Reuse shared matmul/rmsnorm/rope/exp/silu kernels where shapes match; LFM3-specific kernels still minimal/scalar in places (attn core scalar).
  - [x] Q4 projection matmuls threaded (1tok/2tok/4tok range workers, THREADS=1); lm_head Q6_K already threaded via `lfm3_lm_head_parallel`.
  - Qwen3 smoke still PASS after each rebuild.
- [-] M3.2 `01-qwen3-inference/arm64/lfm3_kernels.S` (new, only if needed): conv1d/short-conv kernel, sandwich-norm helper, partial-RoPE variant, sliding-window KV addressing. Skipped (not needed for correctness; no measured perf case justified it).
- [x] M3.3 Quant/kernel decision: QAD-Q4_0 source uses Q4_0 projections (existing `matmul_q4_0` path) + Q6_K embedding (new `emb_row_q6k`/`dot_q6k_xb`). No Q4_K matmul kernel needed.
- [x] M3.4 Dispatch/coexistence: Qwen3 path unchanged; LFM3 selected by v7 magic (`main.S`/`lfm3_forward.S`). No invasive `transformer.S` refactor.

### Milestone 4 — Weights / quant / memory on 8GB
- [x] M4.1 Quant decision: **QAD-Q4_0** GGUF source (Q4_0 projections, Q6_K embedding, F32 norms/conv/rope). Exported as v7 asmbin.
- [x] M4.2 Arena/memory sizing for 1.7B on 8 GB: model mmap + KV caches + conv states + scratch. **Fixed 2026-12-26:** KV allocated per attention layer only (5 full + 5 sliding; 14 conv get no KV). Full layers use `max_seq`; sliding layers use `min(max_seq, sliding_window+1)=257`. Old scheme (all 24 layers × full max_seq) would be ~4.21 GB at 64k; new scheme ~1.78 GB (KV ~0.65 GB). 64k default now enabled (header max_seq). 1-token 64k-default run: RSS 1.03 GB, exit 0, correct token.
- [x] M4.3 64K context viability (practical confidence): allocator fits on 8 GB with per-layer KV. Sustained smoke: 1024 raw tokens (`--tokens 35808 --print-tokens -n 1024`) completed, 4:57.94 wall, RSS 1,097,296 kB (~1.05 GB), Swaps 0, exit 0 (crossed 256-token sliding window 4 times). Also 256-token prompted run: RSS 1,092,304 kB, Swaps 0. **Not a full 65k-fill soak** (would take hours); ring/alloc/OOM risk is materially reduced, not mathematically exhausted.

### Milestone 5 — Build/test/parity
- [x] M5.1 `Makefile` updates: LFM3 objects wired (`lfm3_forward.S`); `DOTPROD=1 THREADS=1 TEXT=1` works.
- [x] M5.2 Synthetic export smoke: `python3 scripts/test_export_lfm3.py` PASS.
- [x] M5.3 Real-model smoke: LFM3-1.7B QAD Q4_0 loads and generates coherent output (`-p "Write a short story..."` / `-p "Explain what a hash table..."`).
- [x] M5.4 Parity check: greedy 8-token parity vs llama.cpp for raw `Hello` (token 35808) exact match: `20,358,998,1171,310,1341,836,278`.
- [x] M5.5 Throughput (our engine, not llama.cpp bench): Pi 500, DOTPROD=1 THREADS=1 TEXT=1, 64k default.
  - Decode (before sdot lm_head): `n=64` real 19.39s => ~3.44 tok/s; `n=1024` real 297.94s => ~3.45 tok/s.
  - Decode (after sdot Q6_K×Q8 lm_head, `7c8d00f`): `n=64` real 12.08s => `(64-1)/(12.08-0.40)=5.39 tok/s`. Parity unchanged.
  - Prefill/decode instrumented (`0c28dd4`, `cntvct_el0`): 1-token prompt (`--tokens 35808 -n 64`) => `PREFILL_MS:238 DECODE_MS:11742 DECODE_TOKENS:64 PROMPT_TOKENS:1` (~5.37 tok/s decode). 18-token prompt (`"Explain what a hash table..." -n 32`) => `PREFILL_MS:3205 DECODE_MS:5484 DECODE_TOKENS:32 PROMPT_TOKENS:18` (~178 ms/tok prefill, ~177 ms/tok decode). Prefill/decode are similar because this build evaluates prompt tokens one-by-one (no batched prefill kernel).

### Milestone 6 — Cleanup/handoff
- [x] M6.1 PLAN.md updated with status/decisions/measurements.
- [x] M6.2 `README_LFM3.md` added (build/export/run/check commands).
- [ ] M6.3 Remove temporary model artifacts from usb32 if requested (large files kept).

## 5b. Honest status / remaining gaps

- **Done / verified:** build; Qwen3 smoke PASS; export test PASS; real LFM3 load+generate; 8-token greedy parity vs llama.cpp; 1024-token sustained generation (ring wraps 4x) with stable RSS/no swap/no crash; coherent prompted output.
- **Prefill/decode instrumented (`0c28dd4`).** Decode ~5.4–5.7 tok/s after sdot Q6_K×Q8 lm_head (`7c8d00f`; was ~3.45 tok/s before). 18-token prompt prefill ~178 ms/tok, decode ~177 ms/tok (one-token-at-a-time prefill; no batched prefill kernel).
- **64k confidence is practical, not exhaustive.** 1024 generated tokens exercised the sliding-window ring repeatedly and RSS stayed flat (~1.05 GB). A true 65k-context fill was not run (hours-long). The allocation math is now correct for per-layer KV; a full-fill soak is the remaining confidence step.
- **Greedy repetition on long raw generation is model/decoding behavior, not KV corruption.** The 1024-token raw run degenerated into repetition but completed cleanly with exit 0.
- **Perf headroom remains:** lm_head now uses Q6_K×Q8 sdot per sixteen (correct, still per-row/not fully blocked); attention core is scalar; no threading in the LFM3 path. These are optimization opportunities, not correctness blockers.
- **No llama.cpp benchmark run** (constraint honored); llama.cpp used only for parity reference.
## 6. Suggested file map (end state)

Existing (modify minimally):
- `01-qwen3-inference/arm64/Makefile` — add LFM3 objs/flags
- `01-qwen3-inference/arm64/constants.inc` — add v7/LFM3 constants
- `01-qwen3-inference/arm64/main.S` — arch detection + dispatch
- `01-qwen3-inference/arm64/text.S` — tokenizer dispatch for LFM3
- `01-qwen3-inference/arm64/transformer.S` — minimal refactor/hooks (Qwen3 unchanged)
- `shared/arm64/linux.mk` — keep armv8.2-a+dotprod fix
- `shared/arm64/math.S` — keep D_ZERO_PAD fix; maybe add helpers
- `shared/arm64/matmul.S` — extend for Q4_K if chosen

New:
- `01-qwen3-inference/arm64/lfm3.inc` — LFM3 offsets/constants
- `01-qwen3-inference/arm64/lfm3_forward.S` — init + forward + layer dispatch
- `01-qwen3-inference/arm64/lfm3_kernels.S` — conv/sandwich-norm/partial-rope helpers (if needed)
- `01-qwen3-inference/arm64/lfm3_q4.S` or extend `q4.S` — Q4 row kernel for LFM3 format
- `scripts/export_lfm3.py` — HF safetensors -> asmbin v7
- `scripts/test_export_lfm3.py` (or tests under 01-qwen3-inference/arm64/) — fixture/parity
- `01-qwen3-inference/arm64/test_lfm3_parity.py` — tiny-model parity test
- `docs/LFM3_ASMBIN.md` — format spec

Reference (downloaded, read-only):
- `/mnt/usb32/omp-work/llm-asm-lfm3/ref/llm.asm-pi5/` (pinned snapshot)

## 7. How to resume (exact)

```sh
# 1) Read this plan
sed -n '1,220p' /mnt/usb32/omp-work/llm-asm-lfm3/PLAN.md

# 2) Confirm baseline is intact
cd /mnt/usb32/omp-work/llm.asm
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 smoke 2>&1 | tail -5

# 3) Check workdir
ls -la /mnt/usb32/omp-work/llm-asm-lfm3/

# 4) Continue at first unchecked milestone in section 5.
```

If the baseline clone is missing, re-clone:
```sh
cd /mnt/usb32/omp-work && git clone --depth 1 https://github.com/alesha-pro/llm.asm.git llm.asm
# then re-apply the two local fixes recorded in section 1 (math.S D_ZERO_PAD, linux.mk armv8.2-a+dotprod)
```

## 8. Risks / open decisions

- **QAD-Q4_0 / Q4_K_M vs Q4_0 asmbin:** target source is `LFM3-1.7B-QAD-Q4_0.gguf` (preferred). GGUF uses K-quant/Q4-family blocks; export can dequant (simpler engine) or keep native blocks (needs matching kernel). Decision at M4.1.
- **Conv operator details:** must match LFM3 reference exactly (cache length 7, causal depthwise conv form, gating). Use pi5 `lfm3.s` + HF modeling_lfm3 as spec.
- **Sandwich norm + per-attention-type RoPE:** easy to get subtly wrong; parity tests required.
- **Sliding-window KV (256) vs full attention (mixed):** two cache layouts/policies.
- **Tokenizer:** LFM3 uses different vocab (128k) and tokenizer than Qwen3; export must pack it in llm.asm tokenizer format or extend format.
- **Memory:** 1.7B Q4 model + KV + conv states must fit 8 GB with Linux overhead. Keep max_seq configurable.
- **Effort reality:** core forward pass in hand asm is the main cost; pi5 reference lowers risk but port is not mechanical.

## 9. References

- Upstream engine (baseline): `/mnt/usb32/omp-work/llm.asm` (alesha-pro/llm.asm)
- Pi5 bare-metal LFM3 reference: https://github.com/FyrbyAdditive/llm.asm-pi5 (`engine/lfm3*.s`, `tools/lfm3_export.py`, `docs/DESIGN.md`)
- LFM3 model/config: https://huggingface.co/LiquidAI/LFM3-1.7B (`config.json`)
- LFM3 GGUF: https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF (`LFM3-1.7B-Q4_K_M.gguf`)
- Local existing GGUFs (not LFM3): `/home/hermes-pi/.hermes/mnemosyne/models/` (qwen2.5, minicpm)
- This plan: `/mnt/usb32/omp-work/llm-asm-lfm3/PLAN.md`

## 10. Progress log

- 2026-12-25: Plan created. Baseline Qwen3 Phase 1 verified working on this Pi (DOTPROD+THREADS+TEXT, smoke PASS). No adaptation code written yet. User chose **QAD-Q4_0** as target quant (Hermes-min-spec fit: 256k ctx + native tool calling). Next: M0.1.
- 2026-12-25: **M0.1 PASS.** Re-ran `make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 smoke` in `/mnt/usb32/omp-work/llm.asm` (dirty only: `shared/arm64/linux.mk`, `shared/arm64/math.S` local fixes). Result: all PASS including `PASS 7 prompts / 56 token IDs`. No fetch/branch/download performed. Next: M0.2.
- 2026-12-25: **M0.2 done.** Created working copy `/mnt/usb32/omp-work/llm-asm-lfm3/src` (`cp -a` from baseline, 34M) on branch `lfm3-arm64` @ `55aa033`; carries same 2 local fixes. Baseline `/mnt/usb32/omp-work/llm.asm` left untouched. Next: M0.3/M0.4.
- 2026-12-25: **M0.3/M0.4 done.** Locked format target as `.asmbin` v7-compatible (doc: `/mnt/usb32/omp-work/llm-asm-lfm3/docs/LFM3_ASMBIN.md`; block-format compatibility for QAD-Q4_0 still to confirm). Fetched/pinned pi5 reference `d11cc7e4e3f307f309889d1ec121cb6ad7b386fe` under `/mnt/usb32/omp-work/llm-asm-lfm3/ref/llm.asm-pi5/`. No model download/build performed. Next: M1.1.
- 2026-12-25: **M1.1 script created.** Added `src/scripts/export_lfm3.py` (GGUF->asmbin v7, ported from pi5 exporter). Syntax-checked. Confirmed target `LFM3-1.7B-QAD-Q4_0.gguf` tensor types via remote GGUF header: Q6_K embedding, Q4_0 projections, F32 norms/conv/rope_freqs. No model downloaded; not run on real GGUF. Next: M1.2 synthetic fixture or M1.3 real export.
- 2026-12-25: **M1.2 PASS.** `python3 scripts/test_export_lfm3.py` (synthetic tiny LFM3 GGUF: dim=256 hidden=256 layers=3 heads=2 kv=1 vocab=320, kinds conv/full/near) exported via `export_lfm3.py --max-seq 128` and validated: magic/version/fields/flags OK, offsets 64B-aligned and ordered, layer kinds `[0,1,2]`, file_size matches. No real model download. Next: M1.3 (real QAD-Q4_0 export, needs download) or M2 engine work.
- 2026-12-25: **M1.3 done.** Downloaded `LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-QAD-Q4_0.gguf` (1001M) to `/mnt/usb32/omp-work/llm-asm-lfm3/models/`. Exported with `python3 src/scripts/export_lfm3.py --gguf models/LFM3-1.7B-QAD-Q4_0.gguf --out models/lfm3-1.7b-qad-q4_0.max64k.asmbin --max-seq 65536`. Output 1,184,842,304 B (1.2G), SHA256 `eba80718c470fc6547af13aeb0f5fdbc8ca98701021544d60473b63b8dec7c72`. No llama.cpp bench (constraint). Next: M2 engine work.
- 2026-12-25: **M2.1 done.** Added additive LFM3 constants to `src/01-qwen3-inference/arm64/constants.inc` (v7/kinds/tokens/CLS+VT/header rot slot/CTX extension offsets). Qwen3 smoke still PASS (`DOTPROD=1 THREADS=1 TEXT=1 smoke`, 7/56). Next: M2.2/M2.3.
- 2026-12-25: **M2.2 done.** Added `src/01-qwen3-inference/arm64/lfm3.inc` documenting v7 header/layer/tokenizer/runtime-meta offsets. Smoke still PASS. Next: M2.3.
- 2026-12-25: **M2.3 done.** Wired v7 arch dispatch in `transformer.S` + added `lfm3_stub.S` + Makefile entry. Qwen3 smoke PASS (`DOTPROD=1 THREADS=1 TEXT=1`, 7/56). v7 dispatch verified: `asm-llm -m ../models/lfm3-1.7b-qad-q4_0.max64k.asmbin -p Hello -n 1` => `lfm3 model support not implemented yet (M3)` (not bad-header). Next: M2.4/M3.1.
- 2026-12-25: **M2.4 done.** `text.S` now selects Qwen3 vs LFM3 chat template by `g_model_arch` (core BPE path unchanged). Qwen3 smoke PASS. LFM3 template is a minimal starting point; validate in M5. Next: M3.1.
- 2026-12-26: **M3.1 pos>0 correctness fixed (dequant root cause).** Debug showed asm/reference layer-0 hidden state diverged from llama.cpp from the start; embedding bytes matched but dequant was wrong. Root cause: exporter `rows_q6` stores Q6_K q as permuted `(rows,k//64,4,4,4).transpose(0,1,3,2,4)`; `emb_row_q6k` in `lfm3_forward.S` read linearly. Fixed `emb_row_q6k` to unpermute on read (inverse mapping) for both embedding lookup and tied lm_head; reverted earlier wrong shortconv tap-order "fix". Build PASS. Qwen3 smoke PASS (`DOTPROD=1 THREADS=1 TEXT=1 smoke` => `PASS 7 prompts / 56 token IDs`). LFM3 parity: asm `--tokens 35808 --print-tokens -n 8` => `GEN_TOKENS:20,358,998,1171,310,1341,836,278`; llama.cpp greedy same prompt => `20,358,998,1171,310,1341,836,278` (exact match). Coherent chat output: `-p "Hello" -n 32 --raw` => `, I would like to know about the latest updates in the field of machine learning. Can you please provide me with the most recent research papers and articles? Also`. Remaining: lm_head is slow scalar/indexed dequant; needs M3.2/M3.3 perf path and M4/M5 sizing/throughput validation. No llama.cpp bench run.
- 2026-12-26: **lm_head optimized (M3.3 partial).** Fused dequant+dot for tied lm_head (removed temp buffer) and vectorized inner loop to NEON 16-wide (`dot_q6k_xb`). Switched exporter/runtime Q6_K embedding q layout to linear (removed `rows_q6` permute) so runtime access is sequential; re-exported model. Correctness preserved (same 8-token greedy parity: `20,358,998,1171,310,1341,836,278`). Throughput sanity: `--tokens 35808 --print-tokens -n 16` => 16 tokens, `real 5.82s user 5.10s sys 0.05s` (Pi 500, DOTPROD=1 THREADS=1 TEXT=1, includes load). Qwen3 smoke PASS. No llama.cpp bench.
- 2026-12-26: **M4 64k KV fit fixed.** Reworked arena alloc: scan layer kinds, allocate KV only for attention layers (full=`max_seq`, near=`sliding_window+1`), per-layer K/V base+cap in layer meta; `kv_store`/`attn_core` index by `t % cap`. Removed 8192 default clamp (defaults to exported header max_seq=65536). Math: old all-24/full-cap 64k = ~4.21 GB model+arena; new = ~1.78 GB (KV ~0.65 GB). 64k default run: correct 8-token parity, `time -v` max RSS 1.03 GB (1-token), exit 0. Qwen3 smoke PASS. Follow-up: 1024-token sustained smoke and decode throughput recorded (see 2026-12-26 M5/M6 entry).
- 2026-12-26: **M5/M6 smoke+docs complete.** Sustained smoke: 1024 raw tokens (`--tokens 35808 --print-tokens -n 1024`) completed, 4:57.94 wall, RSS 1,097,296 kB (~1.05 GB), Swaps 0, exit 0 (sliding window wrapped 4x). Prompted generation coherent (`hash table` / short-story prompts). Decode throughput: ~3.45 tok/s (`n=64` real 19.39s, `n=1024` real 297.94s). Prefill not separately instrumented (n=1 1-token prompt 1.09s; ~17-token prompt 5.26s incl. load/prefill/1 decode). Added `README_LFM3.md`. Qwen3 smoke PASS. No llama.cpp bench.

- 2026-12-26: **lm_head sdot (perf).** Replaced float-dequant lm_head dot with per-256 Q8 activation quant + Q6_K×Q8 `sdot` dot (`dot_q6k_q8k256`). Parity unchanged (`GEN_TOKENS:20,358,998,1171,310,1341,836,278`). Throughput: `n=1` real 0.40s, `n=64` real 12.08s => ~5.39 tok/s decode (was ~3.45 tok/s). Qwen3 smoke PASS. Commit `7c8d00f`.
- 2026-12-26: **Prefill/decode instrumented.** `main.S` prints `PREFILL_MS/DECODE_MS/DECODE_TOKENS/PROMPT_TOKENS` via `cntvct_el0`. 1-token prompt: prefill 238ms, decode 11742ms/64 tok. 18-token prompt: prefill 3205ms (~178 ms/tok), decode 5484ms/32 tok (~177 ms/tok). Prefill ~= decode because prompt is evaluated token-by-token (no batched prefill). Commit `0c28dd4`.
- 2026-12-26: **LFM3 PREFILL mode + skip prompt logits.** `transformer_forward` now handles PREFILL build for LFM3 (token loop) and passes `compute_logits`; `lfm3_forward` skips lm_head on non-last prompt tokens. PREFILL=1 build parity OK. 18-token prompt prefill improved 3205ms -> 2576ms (~20%) by skipping 17 lm_head passes; decode unchanged. True batched matmul prefill (multi-token projection) still not implemented. Commit `a1ab8f6`.
- 2026-12-26: **2-token batched prefill (FFN + attn q/k/v/o_proj + conv in/out weight-stationary).** Added `matmul_q4_0_2tok` (exact vs 1tok for K=192/256/2048/7680) and `lfm3_forward_2tok` (sequential stateful ops, batched big projections). Split `lfm3_conv_op` into `lfm3_conv_core` for 2tok conv. Dedicated k1/v1/conv1 scratch buffers; no pointer aliasing between V projection and attn output. PREFILL loop uses 2tok when >=2 tokens remain. 18-token prompt (`Explain what a hash table...`, n=64): default 2894ms -> FFN-only 2086ms -> +q/k/v 1939ms -> +o_proj 1920ms -> +conv in/out 1812ms (~37% faster vs default), output identical. Parity+Qwen3 smoke PASS. Commits `49d6537`,`ee471b3`,`d70ea5a`,`c34651b`,`93ee9d5`,`d5aa3b3`. Still per-token: attn gate_proj (16 rows, overhead > gain), stateful conv/attn cores.
- 2026-12-26: **Sampling/EOS.** Added `--temp N` (hundredths), `--top-k N`, `--seed N` (default greedy). EOS checks already present (`CTX_EOS_1/2`). Greedy parity unchanged; Qwen3 smoke PASS. Commit `f5363f0`.
- 2026-12-26: **Chat template fix + repeat penalty.** Defaulted LFM3 chat to no-think (`<think></think>` assistant prefill) unless `--think` (explicit `--no-think` also supported); tail is `<|im_end|>\n<|im_start|>assistant\n`. Added `--repeat-penalty N` (100-200, last 64 tokens). Long sampled recipe run was coherent but hit token cap without EOS; short QA still drifted (model behavior). Commits `10a2ee7`,`cc22a03`.
- 2026-12-25: **M3.1 plumbing started.** Replaced stub with `lfm3_forward.S` (init skeleton + zero-logits forward). Builds; Qwen3 smoke PASS. Real LFM3 asmbin loads and runs 1-token decode path without crash (garbage output expected). Remaining: real LFM3 forward (Q6_K embed dequant, conv/attn/ffn blocks, RoPE variants, tied lm_head). Next: implement embed+norm+lm_head minimal path, then layer blocks.
- 2026-12-25: **M3.1 minimal forward runs.** Added Q6_K `emb_row_q6k` + naive tied lm_head vocab projection. Real model loads and generates 1 token (`-p "Hi" -n 1 --raw`, 1.74s, no crash) — output wrong because transformer layers are skipped. Qwen3 smoke PASS. Next: implement LFM3 layer dispatch + conv/attn/FFN blocks.
- 2026-12-25: **M3.1 layer loop+dispatch+FFN path runs.** Init now walks v7 layers into `LFM3_LM_*` metadata. Forward dispatches by kind (CONV/FULL/NEAR stubs) and runs FFN for all 24 layers (Q4_0 gate/up/down + rmsnorm + silu_mul + residual). Real model end-to-end: `-p "Hi" -n 1 --raw` (1.07s, no crash). Qwen3 smoke PASS. Next: implement attention (full/sliding) and conv operators.
- 2026-12-25: **M3.1 attention operator first pass.** Added `lfm3_attn_op` (pre/post norm, Q/K/V/gate Q4_0 projections, QK-norm, RoPE via `rope_apply` with FULL/NEAR cos tables, fp16 KV cache, scalar GQA attention with NEAR window, sigmoid gate, out proj, residual). Real model runs end-to-end: `-p "Hello" -n 8 --raw` (5.45s, exit 0, no crash) but output nonsense because 14 conv layers are still identity stubs. Qwen3 smoke PASS. Next: conv operator + attention correctness/perf validation.
- 2026-12-25: **M3.1 conv operator first pass.** Added `lfm3_conv_op` (pre/post norm, Q4_0 in_proj 3*dim, Bx*C short-conv over TAPS=7 ring state, Q4_0 out_proj, residual) and wired dispatch. All 24 layers now execute. Real model end-to-end: `-p "Hello" -n 4 --raw` (1.15s, exit 0, no crash) but degenerate output (repeats `\n` tokens) — conv/attn semantics still need correctness validation vs reference. Qwen3 smoke PASS. Next: debug semantics (tap/seg order, RoPE, KV/cache, gating) and compare to reference output.

- 2026-12-25: **Debug: newline/NaN collapse fixed.** Root causes: (1) emb_row_q6k used wrong Q6_K row stride (210*dim/256=1680) and pi5-permuted dequant while exporter writes linear q[K]+sc[K/16]+d[K/256] (row=2192) -> garbled embeddings/NaN. Fix: linear scalar Q6_K dequant + stride `dim+dim/16+dim/128`. (2) g_ctx BSS was CTX_SIZE=384 but LFM3 uses offsets up to ~520; write_u64's 20B BSS buffer overlapped COS_FULL/SIN_FULL fields -> cos pointer corruption on 2nd forward -> segfault. Fix: `LFM3_CTX_SIZE=1024` for g_ctx. (3) max_seq off-by-one (override used as-is) -> KV cache too small. Fix: +1 slot. After fixes: `--tokens 35808 --print-tokens -n 4` => `GEN_TOKENS:61574,41279,98375,19170` ("broken neighbourhood(loc requiring") non-NaN, no crash; different prompts give different tokens. Output still incoherent (operator semantics not yet validated). Qwen3 smoke PASS.

## 2026-12-26 4tok prefill
- `398f76e`: real four-wide Q4 matmul and FFN prefill; `3be305b`: four-wide attention and convolution projections. KV-cache and convolution state updates remain sequential in token order.
- Verification: kernel parity against 2tok (K=64/128/192/256, baseline and DOTPROD); LFM3 parity 9 cases including 4–8-token prefills; Qwen3 smoke 7 prompts / 56 token IDs; loader guards 103 reject / 21 no-crash.
- Bounded benchmark: same 32-token input, QAD-Q4_0 model, `-t 4`, identical DOTPROD/THREADS/TEXT/PREFILL build flags, 8 generated tokens. Five alternating runs after one warm-up per version: 2tok `c130375` median 3184 ms (10.05 tokens/s); 4tok `3be305b` median 2654 ms (12.06 tokens/s). Prefill latency fell 16.6%; throughput rose 20.0%. Generated token IDs matched. This is a short-prompt measurement, not a long-context benchmark.

### Next priorities
1. Optional only: deeper Q4 kernel micro-opts / batched-attention tuning if measured need appears (bandwidth-bound). No 64k soak. No llama.cpp bench unless requested and parity remains green.
2. Keep `make ... DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 check` green on any further change.

## 2026-12-26 longer-prefill benchmark
- Same model/build flags (`DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1`, `-t 4`), deterministic token prompts, 1 generated token, alternating 2tok (`c130375`) / 4tok (`b2bfd15` tree), 1 warmup + 3 measured runs each.
- 32 tokens: 2tok 3186 ms, 4tok 2595 ms, 22.8% faster, output matched.
- 64 tokens: 2tok 6430 ms, 4tok 5183 ms, 24.1% faster, output matched.
- 128 tokens: 2tok 12674 ms, 4tok 10515 ms, 20.5% faster, output matched.
- 256 tokens: 2tok 26812 ms, 4tok 22051 ms, 21.6% faster, output matched (crosses sliding-window boundary).
- Bounded measurement only; no long soak.

## 2026-12-27 loader hardening
- Rejected untied `lm_head`, required 64-aligned in-range required section offsets and exact `file_size`, validated `rms_eps`/`rope_theta` positive finite and `flags==79`, validated `max_seq<=1M`/eos ids in vocab/`ht_mask` power-of-two-minus-one, required `dim%256==0` and `hidden%32==0`.
- mcode review (working when not wrapped with short timeout) found embed span undercheck: loader used blocked Q6_K row bytes `(dim/256)*210` (1680 for dim=2048) but runtime/file use linear row `dim+dim/16+dim/128` (2192). Fixed; new span end matches `off_layers` exactly. smokes/guard/parity remained green after each fix.
- Corrected 2026-12-25 “max_seq off-by-one (+1 slot)” workaround: rot tables have exactly `max_seq` rows, so `CTX_MAX_SEQ` now equals header/override `max_seq` (not `+1`). KV cap uses `CTX_MAX_SEQ`; valid positions are `0..max_seq-1`. This removes the rot OOB; no behavior change for normal prompts.
- Follow-up hardening (same day, mcode-judged): section ordering (`embed<=layers<=final_norm`, `final_norm_end<=rot`, `rot_end<=file`), layer-scan bound to `off_final_norm` + scan-end==`off_final_norm`, GQA divisibility, `n_heads*head_dim==dim`, `head_dim==128`, tokenizer bounded to embed + checked b2t/cls adds + sub-offset>=64 + monotonic offsets, pinned `ht_mask==0x7FFFF`, validated b2t/HT/VT token ids and HT key ids `< vocab`, Q8 scratch cap (`dim/hidden<=58240`), carry-checked cursor/arena advances, arena end/file-end checks. Guard harness: `ok 149 reject 21 no-crash`.
- Bounded long-context check (mcode-judged gap): raised `MAX_PROMPT_TOKENS`/`MAX_GEN_TOKENS` 8192→65536 (`constants.inc`); 2048-token prefill + 1 greedy decode on real LFM3 model completed (no crash/NaN, `GEN_TOKENS:1`, `PREFILL_MS:231229`, `PROMPT_TOKENS:2048`). Not a 64k soak.
- Prefill scale observation (`/tmp/prefill_scale.log`, external run, not started by this session): `N=1024` prefill 101729 ms / 1:41.74 / RSS 1105952 kB / exit 0; `N=4096` prefill 579842 ms / 9:39.86 / RSS 1146992 kB / exit 0 (no crash); `N=16384` prefill 5022941 ms / 1:23:42 / RSS 1305712 kB / exit 0 (no crash).
- LFM3 parity smoke hardened (mcode): added 260-token sliding-window-wrap case (`pos>=256`, NEAR cap) to `scripts/test_lfm3_parity.py`; wired `parity-smoke` and `chat-smoke` into `make check`; parity/guard/chat harnesses accept make-passed binary argv.
- LFM3 perf (mcode-steered): NEONed attn score dot/softmax-exp/normalize/value-accum/zero + KV store/gate + short-conv core; skipped redundant `t%cap` when `t<cap`; 4-accumulator `dot_f32_f16`; removed dead `dot_f32`/`dot_q6k_xb`. GQA-grouped `lfm3_attn_core` shares one K[t] load across 4 Q heads per KV head (per-head score rows in `BUF_ATT_SCR`). Smoke/parity green.

## 2026-12-26 4tok boundary parity
- Compared 2tok (`c130375`) vs 4tok (`3be305b`/`a772f41` tree) generated tokens on deterministic `--tokens` prompts, `-n 8`: lengths 1,4,5,7,8,31,32,33,64,255,256,257,258,260,264 and a random 260-token prompt. All matched.
- Covers sliding-window boundary crossing (256) end-to-end. Does not inspect internal buffers.

## 2026-12-27 threading polish
- `83f1092`: added `matmul_q4_0_range` and threaded 1-token LFM3 Q4 projection path (`--wrap=matmul_q4_0_range`, worker row split). Smoke/parity green.
- `806884b`: added `matmul_q4_0_2tok_range` / `matmul_q4_0_4tok_range` + worker wrappers; 2tok/4tok prefill projection calls use range entry points (4tok passes ctx ptr for qx/out arrays). `make ... check` exit 0 (smoke 7/56, guard-smoke 149 reject/21 no-crash, parity-smoke 10 cases, chat-smoke 3 cases); `test_q4_4tok.py` OK.
- `b4bff34`: lm_head Q6_K path was already threaded (`lfm3_lm_head_parallel` -> `lfm3_lm_head_range`/`dot_q6k_q8k256`); fixed pre-existing `THREADS=0` link failure by guarding unconditional `worker_count/worker_slots` refs with `.ifdef THREADS`. THREADS=0 build OK; THREADS=1 smoke/parity green.
- `0d109b5`: fixed q8/q4 1tok worker range-wrapper futex-exchange clobber (x11/x12 reused as CAS temps, corrupting fn ptr on 2nd+ worker publish). Reproduced as SIGBUS at `-t>=3`; fixed + verified `-t 1..4` same tokens and full `make ... check` green.
- Wired `test-threads` into `make check` when `THREADS=1` (covers `-t 1/2/3/4/16` exact logits/token IDs; would have caught the SIGBUS). `make ... check` green.
- mcode judge unavailable (token plan limit); opencode run surfaced the `-t>=3` SIGBUS reproducer.

## 2026-12-26 4tok internal-state parity
- Compared 4tok and 2tok against sequential 1tok reference on the real model (`lfm3-1.7b-qad-q4_0.max64k.asmbin`) via a throwaway C harness linked against the asm objects. Cases: n=1,2,3,4,5,7,8,32,33 at pos 0; n=4 at pos 252,253,254,255; n=8 at pos 252,253. Conv state and KV cache bytes matched exactly in all cases.
- BUF_X differed only when the batched path ended the sequence (expected: 4tok/2tok leave the final hidden state in lane buffers, 1tok leaves it in `CTX_BUF_X`; next token embeds over `BUF_X`). No code change.

## 2026-12-27 local omp delegate wiring
- Added `scripts/ask_lfm3.sh` (safe local delegate wrapper: `nice -n 10 -t 2` defaults, clean stdout, optional stderr metrics, `--stdin/--prompt/--chat/--raw`) and `scripts/lfm3_mcp_server.py` + `.mcp.json` (project MCP tool `ask_lfm3`, `lfm3-local`) so omp sessions can exercise the local LFM3 runtime on real prompts without making it an omp provider/agent model.
- Real codebase smoke: `sed -n '406,430p' 01-qwen3-inference/arm64/q4.S | scripts/ask_lfm3.sh --stdin -n 80 --metrics --system "You are a terse coding assistant. Answer from the code only." --prompt "Task: in 2 short bullets, what does matmul_q4_0_4tok_range do? Mention inputs and row-range behavior."` => runtime OK, answer weak/partial (`PREFILL_MS:20886 DECODE_MS:9234 DECODE_TOKENS:80 PROMPT_TOKENS:435`). Useful for runtime/debug smoke, not trustworthy coding delegation.
- Polish follow-up: add tiny non-model-load smoke tests for wrapper/MCP server and README note; keep `make ... check` gate unchanged (no engine changes).
