# Qwen3.5 ARM64 (llm.asm) — project plan / status

Status: **active polish (2026-12-28)**  
Branch: `lfm3-arm64` (`src` is the authoritative git repo)  
Head: `e280be8` (`fork git@github.com:ether-btc/llm.asm.git`)  
Host: Raspberry Pi 500, Cortex-A76 aarch64, 8 GB, Debian 12 bookworm, `6.12.119+rpt-rpi-2712`

## Goal
Run Qwen3.5 (2B bring-up, 4B supported) on Pi 500 via pure-asm AArch64 Linux `llm.asm` engine with correct output and practical local performance. Expose it through a local OpenAI-compatible shim for Hermes; keep Hermes tool-calling verified (fail-closed, no silent fallback).

## Constraints
- Work on `/mnt/usb32`; smallest complete changes (Ponytail).
- No hours-long proofs/soaks; no 64k soak; no llama.cpp bench unless requested.
- Prefer `nice -n 10 ... -t 2` for responsive Pi use.
- Port `8081` reserved on this host; shim uses `8091`.
- Do not touch `~/.hermes/config.yaml` or `~/.config/environment.d/*`.
- Commit with eval `commit` namespace (never `git add` / raw `git commit` flow for agent work).
- Verify every code change after the last edit with the cheapest covering checks; report checks.

## Done (evidence)
- **Models/export:** Qwen3.5 2B/4B Q4_0 v3 max4k exported+verified (`verify_export_qwen35.py` PASS). 2B max64k header-patched (`max_seq_len=65536`) is default; 4B max4k supported; 4B max64k infeasible on 8 GB (KV cache alone 16 GiB).
- **Engine correctness:** Gated DeltaNet L2 norm (`sqrt(sum(x*x)+eps)`), full-attn/delta pointer/index fixes, mixed qkv+z sizing, Qwen3.5 chat/think-stop token IDs, decode stores generated token at `prompt[prompt_len + gen_idx - 1]`, non-chat context cap honors header up to 65536.
- **Prefill perf (S5):** threaded projections (`36d42db`); 2tok batched prefill golden-correct (`b4a4beb`..`ac82dc4`); 4tok prefill golden-correct (`242bb29`, dispatch `4>2>1`, batched qkvz/qkv+gate/gate_up/down/out_proj via `matmul_q4_0_4tok_range`; stateful delta/full attn sequential per token). Golden `GEN_TOKENS:9419,1017,0`. Warm 19-token prefill `-t 2`: ~1334 ms (4tok) vs ~1536/1572 ms (2tok).
- **Persistent server mode:** `main.S --server` + `qwen35_reset_state` (`d8d4dba`); shim keeps persistent `asm-llm` worker (`ASM_LLM_SERVER=1`, fallback one-shot), serialized.
- **Shim/UX:** OpenAI-compatible `/health`, `/v1/models`, `/v1/chat/completions` (stream + non-stream), tool calls, prompt compaction (`ASM_LLM_PROMPT_CHARS` default 4000), context_length advertised (`ed76ef9`), real SSE streaming from persistent server stdout (`4c7d249`), server stderr metrics drained into `usage` (`d570795`).
- **Perf polish:** per-request KV arena reset removed; `.qmi_bzero` widened to 8-byte stores (`c7e2a6a`). max64k server-mode steady wall ~2600 ms -> ~2000 ms (-23%); shim warm e2e ~3124 ms -> ~2390 ms for the small OK probe. Init-time KV/S/conv arena zeroing removed (`e280be8`, anonymous mmap already zero) — cold server first request ~2061 ms (was ~2400-2800 ms post-c7e2a6a; 8351 ms before).
- **Hermes:** fail-closed verification requires `--provider custom`; `scripts/verify_hermes_toolloop.sh` PASS. No silent fallback accepted.
- **Cleanup:** LFM3 unwired/deprecated; LFM3 model files/delegate wiring removed. `qwen35-shim` healthy on `127.0.0.1:8091`.

## Verification (current gate set)
Run from `src/` after code changes:

```sh
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 all
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 check
python3 scripts/test_qwen35_runtime.py 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm
python3 scripts/test_qwen35_chat.py 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm
python3 scripts/test_loader_guards.py 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm
python3 scripts/test_shim_smoke.py
```

Live smoke:
```sh
curl -s http://127.0.0.1:8091/health
curl -s http://127.0.0.1:8091/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen35-2b","messages":[{"role":"user","content":"Reply with just: OK"}],"max_tokens":8,"temperature":0}'
# 4B coherence smoke (shared qwen35_forward code path)
nice -n 10 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm \
  -m ../models/qwen35-4b-q4_0-v3.max4k.asmbin -p 'What is 2+2? Answer with the number only.' --no-think -n 16 -t 2
```

## Stages

### S0 — Baseline green (maintain) [PASS]
Exit: build+check+qwen35 runtime/chat+loader guards+shim smoke pass; shim `/health` ok.

### S1 — Core perf/UX slices [DONE]
Exit: 4tok prefill golden-correct; persistent server mode; streaming; usage metrics; KV-reset cost removed; pushed; shim restarted.

### S2 — Plan/docs polish [DONE]
Exit: this plan reflects real state, constraints, gates, and remaining work; stale claims not treated as authoritative.

### S3 — Verification sweep [PASS]
Work: reran gate set on current head; confirmed shim healthy.
Evidence: make check PASS; test_qwen35_runtime.py PASS; test_qwen35_chat.py PASS; test_loader_guards.py PASS (`126 reject 0 no-crash ver=3`); test_shim_smoke.py PASS (6); 4B max4k coherence smoke PASS (`What is 2+2?` -> `4`, exit 0) on shared qwen35_forward code after KV-reset change; shim `/health` ok.

### S4 — External judge pass (mcode) [PASS - commandcode fallback]
Work: `mcode exec` attempted but quota-blocked (`Token Plan usage limit reached: 2056`); used `commandcode` read-only judge fallback.
Evidence: commandcode verdict `PASS`; actionable item (commit/push plan) completed. Residual risks accepted per constraints (no mcode/opencode independent review available; no 64k soak; 4tok validated by existing golden/gates).

### S5 — Final handoff [PASS]
Exit: clean `src` tree, pushed, shim healthy on 8091, plan current, judge satisfied (commandcode fallback; mcode quota-blocked).

### S6 — Init-zero removal [PASS] (2026-12-28)
Work: removed redundant init-time KV/S/conv bzero in `qwen35_model_init` (anonymous MAP_PRIVATE pages already zero). Reset path unchanged (S/conv zeroed per request; KV skipped).
Evidence: `make check` PASS; `test_qwen35_runtime.py` PASS; `test_qwen35_chat.py` PASS; `test_loader_guards.py` PASS (126 reject 0 no-crash); `test_shim_smoke.py` PASS (6); 4B coherence smoke PASS (`2+2->4`). Server bench (max64k, t=2): req0 2061ms, req1 1946ms, req2 1951ms (prefill ~937-957ms, decode ~1004-1097ms). Shim e2e after restart: OK, `elapsed_ms=2113`.
Exit: no regression, measurable cold-start improvement, pushed, service restarted.

## S7 (landed): server prefix-reuse checkpoints
- `qwen35_forward.S`: `qwen35_snapshot_slot` / `qwen35_restore_slot` copy per-linear-layer S/conv only (2 slots allocated at init; no KV copy). KV stays valid because attention reads only `0..pos` and suffix prefill rewrites `C..new_len`.
- `main.S` server mode: save previous prompt token IDs + end-of-prefill checkpoint (slot 0) and 256-token stride checkpoint (slot 1, last boundary). On next request compute LCP against previous IDs; restore best valid checkpoint (`slot0` exact extension, else `slot1` when `pos <= LCP < new_len`); prefill suffix only; fallback to full reset when no safe checkpoint.
- Handles template-suffix-shift case (LCP < prev_len) — verified same output as fresh on 313->318 token extension, prefill 22102ms -> 4647ms (~4.7x, stride-256 checkpoint). Same-prompt/different-prompt/full-reset paths verified.
- Limitation: single stride slot keeps only the last 256-token boundary; prompts <256 tokens or LCP below last boundary fall back to full reset (safe). Multi-slot ring is the next step if real Hermes traces show missed reuse.

## Remaining candidates (only if real/measured)
- Multi-slot stride checkpoint ring if real Hermes traces show missed reuse (single slot keeps only last 256-token boundary).
- Decode is near memory-bandwidth roofline on 2B Q4_0; low ROI for asm micro-scheduling (Slothy has no A76/SDOT model here).
- `-t 3` is ~10% faster than `-t 2` on 25-token warm prefill (median 1534 vs 1701 ms) with flat/noisy decode; service override set to `3` (default remains `2`).
- 4B max64k remains infeasible on 8 GB.
- Server streaming is incremental stdout chunks (real), not per-token engine protocol.

## Judge / legwork protocol
- **Before going idle at any stage boundary:** run `mcode exec` (read-only, bounded timeout) as judge/steer; include plan, diff/status/log, gate results, and explicit rubric. Do not yield if judge gives an actionable in-scope fix.
- **commandcode:** available for read-only legwork (`commandcode -p -t -m deepseek/deepseek-v4.1-flash --permission-mode dont-ask ...`); verify no repo changes after.
- **opencode:** CLI present but currently unusable here (workspace model access disabled / balance empty / `opencode-go` provider not configured in CLI); do not claim opencode legwork unless/until access works.
- **omp subagents:** may be used for read-only scouting/mechanical isolated tasks; no parallel source-file edits.
- After any code edit: rebuild/check the smallest covering gate set, then rerun S4 judge before idle.
