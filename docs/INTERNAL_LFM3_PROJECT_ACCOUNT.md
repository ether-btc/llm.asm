---
title: "LFM3 on Raspberry Pi 500 via pure-asm arm64 llm.asm (Linux userspace) — internal account"
status: internal
purpose: "machine-readable working account for later dev.to article"
last_updated: "2026-12-27"
repo: "https://github.com/ether-btc/llm.asm"
branch: "lfm3-arm64"
commit_range: "9f323d7..7899b68 (on top of 55aa033/alesha-pro llm.asm baseline)"
---

# Internal account — LFM3 on Pi 500 (llm.asm arm64 Linux userspace)

## 1) Goal

Run `LiquidAI/LFM3-1.7B-QAD-Q4_0.gguf` locally on Raspberry Pi 500 (Cortex-A76, aarch64, 8 GB RAM, Debian 12 bookworm, kernel `6.12.119+rpt-rpi-2712`) via a **Linux userspace pure-assembly `llm.asm` arm64 variant** (not llama.cpp, not bare-metal llm.asm-pi5), with correct output and practical performance, without locking up the Pi.

Secondary goal (later): wire the local LFM3 runtime into `omp` as a safe local delegate for real-work runtime smoke/debug.

## 2) Constraints / guardrails

- Linux userspace only; no bare-metal boot path.
- Work on `/mnt/usb32` (avoid root pressure).
- Keep Qwen3 baseline behavior/smoke intact.
- Reuse existing reference code where possible (`FyrbyAdditive/llm.asm-pi5`, pinned `d11cc7e`).
- Smallest complete changes (no bloat, no defensive code for impossible states).
- No hours-long proofs/soaks. No 64k soak.
- llama.cpp is correctness reference only; no llama.cpp bench unless asm variant runs and matches llama.cpp greedy output.
- Verify after last code edit with cheapest checks covering the change.
- Commits via eval `commit` namespace (not `git add`/`git commit` in this workflow).

## 3) Baseline / starting point

- Base: `alesha-pro/llm.asm` Phase 1 arm64 Qwen3 engine (Linux userspace, pure asm, no libc in hot path).
- Baseline build: `make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 -j4`
- Baseline smoke: `make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 smoke` => `PASS 7 prompts / 56 token IDs`.
- Local fixes carried forward: `shared/arm64/math.S` D_ZERO_PAD alignment/link quirk; `shared/arm64/linux.mk` `-march=armv8.2-a+dotprod`.

## 4) What was accomplished (end-to-end)

### A. Model export / format
- Added `scripts/export_lfm3.py` (GGUF -> `.asmbin` v7 LFM3 layout) + `scripts/test_export_lfm3.py`.
- Exported real model:
  - source: `LiquidAI/LFM3-1.7B-GGUF` `LFM3-1.7B-QAD-Q4_0.gguf`
  - output: `models/lfm3-1.7b-qad-q4_0.max64k.asmbin` (1,184,842,304 B)
  - SHA256: `eba80718c470fc6547af13aeb0f5fdbc8ca98701021544d60473b63b8dec7c72`
  - config: dim=2048 hidden=7680 layers=24 heads=16 kv=4 head_dim=128 vocab=128000 max_seq=65536 eos=(124900,124895) conv_L=7 sliding_window=256 RoPE full=1e6 near=10000

### B. LFM3 engine bring-up (arm64 Linux userspace)
- Added LFM3 v7 header/constants/runtime metadata (`lfm3.inc`, constants/model init/dispatch).
- Added `lfm3_forward.S` (model init + forward): Q6_K embedding row dequant, per-layer dispatch (conv/full_attention/sliding_attention), FFN (gate/up SiLU mul, down, norms/residual), final norm, tied Q6_K lm_head logits.
- Implemented attention path: Q/K/V/gate projections, QK RMSNorm, RoPE (full/near tables), fp16 KV cache, GQA attention with sliding window, sigmoid gate, out proj, residual.
- Implemented short-conv path: in_proj, Bx/conv state/ring (TAPS=7), C gate, out_proj, residual.
- Fixed critical correctness bug: Q6_K dequant layout/permutation mismatch (exporter linear q/scales vs wrong runtime assumption) -> coherent output restored.

### C. Correctness / parity
- Greedy parity vs llama.cpp reference (raw `Hello`, 8 tokens): `20,358,998,1171,310,1341,836,278` (matches).
- Qwen3 smoke remains green across changes (`PASS 7 prompts / 56 token IDs`).
- Added/used LFM3 parity smoke, chat smoke, guard smoke, loader hardening tests, thread smoke.

### D. Performance work (measured, bounded)
- lm_head: fused Q6_K dequant+dot, then Q6_K×Q8 sdot path; lm_head threaded across workers.
- Prefill/decode instrumentation: `PREFILL_MS/DECODE_MS/DECODE_TOKENS/PROMPT_TOKENS`.
- 2-token batched prefill (FFN/attn/conv projections, weight-stationary where safe), then 4-token batched prefill.
- 4tok vs 2tok bounded benchmark (same build/model, `-t 4`, 32-token prompt, 8 generated tokens, 5 alternating runs): 2tok median 3184 ms (10.05 tok/s) vs 4tok median 2654 ms (12.06 tok/s), 16.6% lower latency / 20.0% higher throughput, token IDs matched.
- Longer bounded prefill (2tok vs 4tok, 1 generated token): 32/64/128/256 tokens => 22.8/24.1/20.5/21.6% faster, outputs matched.
- Attention/conv NEON/vectorization passes (score dot, softmax exp/normalize, value accum, KV store/gate, short-conv core, 4-acc f32xf16 dot); removed dead dot kernels.
- Q4 projection threading: row-split range wrappers for 1tok/2tok/4tok matmul paths (`matmul_q4_0_{,2tok_,4tok_}range`) wired through worker mailbox; 4tok passes ctx pointer.

### E. Stability / hardening
- Loader hardening: section ordering/bounds, tokenizer bounds/monotonicity/IDs, ht_mask pin, head_dim/GQA checks, max_seq/rot constraints, arena carry/bounds checks, Q8 scratch cap, etc. Guard smoke: 149 reject / 21 no-crash (representative harness).
- Fixed 64k context off-by-one/rot-table mismatch (max_seq == rot rows).
- Raised prompt/gen caps to 65536; bounded 2048-token prefill+1 decode on real model completed (`PREFILL_MS:231229`, `PROMPT_TOKENS:2048`).
- Fixed real `-t>=3` SIGBUS: worker range-wrapper futex exchange clobbered x11/x12 (fn ptr) on 2nd+ worker publish; fixed q8/q4 1tok wrappers to use w13/w14. Verified `-t 1..4` same tokens.
- Fixed pre-existing `THREADS=0` build break (guarded worker refs).
- Added `test-threads` to `make check` when `THREADS=1`.

### F. UX / runtime features
- Chat mode (`--chat`), `/reset`, `/stats`, `/exit`.
- System prompt (`--system`), `--think/--no-think` (default no-think for direct answers), `--max-think-tokens`.
- Sampling controls: `--temp`, `--top-k`, `--seed`, `--repeat-penalty`.
- Prompt/generation token caps raised for 64k-class context handling (bounded checks only).

### G. OMP local-delegate wiring (this pass)

Problem: "use local LFM3 in omp as delegate/submodel" is ambiguous. OMP agent models are provider/model-id tool-using models; this 1.7B local CLI is not a reliable agentic provider.

Implemented (safe, real):
- `scripts/ask_lfm3.sh`: local delegate wrapper around asm-llm.
  - defaults: `nice -n 10`, `-t 2`, `temp 0` (greedy), `--no-think`, max 128
  - stdout = answer only; `--metrics` -> stderr metrics
  - supports `--prompt/--stdin/--chat/--raw/--system/-n/-t/--temp/--model/--bin`
  - validates missing option values
- `scripts/lfm3_mcp_server.py` + `.mcp.json`: project MCP tool `ask_lfm3` (`lfm3-local`) for omp sessions in this repo.
  - clamps/validates numeric args
  - returns tool errors (no server crash on malformed args)
  - timeout kills process group (avoids leaked asm-llm)
- `scripts/test_lfm3_delegate.py`: no-model-load smoke test (wrapper CLI behavior, fake backend, MCP protocol/tool call/errors/clamping).

Real codebase runtime smoke:
- command: `sed -n '406,430p' 01-qwen3-inference/arm64/q4.S | scripts/ask_lfm3.sh --stdin -n 80 --metrics --system "You are a terse coding assistant. Answer from the code only." --prompt "Task: in 2 short bullets, what does matmul_q4_0_4tok_range do? Mention inputs and row-range behavior."`
- result: runtime OK, no lockup; answer weak/partial (1.7B limitation).
- metrics: `PREFILL_MS:20886 DECODE_MS:9234 DECODE_TOKENS:80 PROMPT_TOKENS:435` (`nice -n 10 -t 2`).

## 5) Key technical decisions

- Linux userspace adaptation of Phase 1 arm64 engine (not bare-metal pi5 runtime).
- `.asmbin` v7-compatible export path (not GGUF runtime loader).
- QAD-Q4_0 target for Pi 8GB footprint/perf.
- Correctness before micro-opts; parity checked against llama.cpp greedy tokens.
- No whole-suite/soak claims; bounded measurements only.
- OMP integration as local delegate tool/MCP (runtime smoke/debug) rather than fake provider model.

## 6) Bugs found / fixed (notable)

- Q6_K dequant layout/permutation mismatch -> garbled output (fixed; parity restored).
- 64k KV/rot/max_seq off-by-one mismatch -> OOB risk (fixed).
- Loader embed-span undercheck (blocked row bytes vs linear row bytes) found by review (fixed).
- Worker range-wrapper futex exchange clobbered x11/x12 on 2nd+ worker -> `-t>=3` SIGBUS (fixed).
- THREADS=0 build break from unconditional worker refs (fixed).
- ask_lfm3 wrapper stdin+prompt composition dropped prompt (fixed).
- ask_lfm3 missing option value caused silent `set -u` exit (fixed).
- MCP server bad numeric args could crash / timeout could leak process (fixed).

## 7) Verification evidence (representative)

- Qwen3 smoke: `PASS 7 prompts / 56 token IDs` (kept green).
- LFM3 greedy parity: `GEN_TOKENS:20,358,998,1171,310,1341,836,278`.
- `make ... DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 check` green in recorded passes (smoke + guard-smoke + parity-smoke + chat-smoke + test-threads on THREADS=1).
- Bounded 2048-token prefill+1 decode: pass (`PREFILL_MS:231229`, `PROMPT_TOKENS:2048`).
- Bounded prefill scale observations recorded (1024/4096/16384; no soak).
- Delegate smoke test: `python3 scripts/test_lfm3_delegate.py` => `ok`.

## 8) Main files/artifacts

- Engine: `01-qwen3-inference/arm64/lfm3_forward.S`, `01-qwen3-inference/arm64/q4.S`, `01-qwen3-inference/arm64/workers.S`, `01-qwen3-inference/arm64/main.S`, `01-qwen3-inference/arm64/lfm3.inc`, `01-qwen3-inference/arm64/constants.inc`
- Export/tests: `scripts/export_lfm3.py`, `scripts/test_export_lfm3.py`, `scripts/test_lfm3_parity.py`, `01-qwen3-inference/arm64/test_q4_4tok.py`, loader/guard/chat smoke scripts
- Local delegate: `scripts/ask_lfm3.sh`, `scripts/lfm3_mcp_server.py`, `.mcp.json`, `scripts/test_lfm3_delegate.py`
- Docs: `docs/PLAN_LFM3.md`, `docs/LFM3_ASMBIN.md`, `README_LFM3.md`, this account
- Model (local, not in git): `/mnt/usb32/omp-work/llm-asm-lfm3/models/lfm3-1.7b-qad-q4_0.max64k.asmbin`

## 9) Remaining / optional next work

- Optional only if measured need appears: deeper Q4 kernel micro-opts / batched-attention tuning (bandwidth-bound).
- No 64k soak (by constraint).
- No llama.cpp bench unless requested and parity remains green.
- Remaining hardening gap: loader/forward not formally proven for every inner field deref (sectional/end-range checks + mutator smoke in place).
- OMP "real model provider" integration would require a proper OpenAI-compatible local serving shim + supported provider config; current MCP/wrapper is the safe debug/runtime-smoke path.

## 10) Public narrative angles (for later dev.to)

- Porting a Qwen3-only pure-asm arm64 inference engine to a hybrid LFM3 architecture (conv + sliding/full attention) on a small Pi.
- Correctness bug story: Q6_K layout/permutation mismatch looked like "model nonsense" until parity pinpointed it.
- Performance story: 2tok/4tok batched prefill + NEON attention/conv + worker-threaded Q4 projections; bounded measurements, no hype.
- Reliability story: loader hardening, guard smoke, and the `-t>=3` SIGBUS caused by a register-clobber in worker handoff.
- Practical local integration: using the model as a debug delegate/tool in omp, with honest limits for 1.7B.
