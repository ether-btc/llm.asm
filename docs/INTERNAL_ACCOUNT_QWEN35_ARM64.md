# Internal Account: Qwen3.5 on Raspberry Pi 500 via pure-asm arm64 (llm.asm)

status: active
last_updated: 2026-12-28
repo: /mnt/usb32/omp-work/llm-asm-lfm3/src
branch: lfm3-arm64
remote: fork=git@github.com:ether-btc/llm.asm.git (pushed), origin=git@github.com:alesha-pro/llm.asm.git
head: 0902826

## Purpose (for later dev.to article)
Machine-readable internal record of what was built, why, measured results, failures, and verification. Not polished prose.

## Hardware / constraints
- host: Raspberry Pi 500, Cortex-A76 aarch64, 8 GB RAM, Debian 12 bookworm, kernel 6.12.119+rpt-rpi-2712
- workspace: /mnt/usb32 (avoid root pressure)
- engine: Linux userspace pure-assembly arm64 variant (`src/01-qwen3-inference/arm64/`)
- no long proofs/soaks; no 64k soak; no llama.cpp bench unless requested
- prefer `nice -n 10 ... -t 2` for responsive Pi use
- port 8081 reserved by unrelated host service; shim uses 8091
- do not use git add; use eval commit namespace
- Hermes verification must use `--provider custom` (without it Hermes may silently fall back to cloud model)

## Goal
- Run Qwen/Qwen3.5-2B (and keep 4B available) correctly and practically on Pi 500 via pure-asm arm64 engine.
- Make Qwen3.5 usable as local Hermes model through OpenAI-compatible shim.
- Make Hermes tool-calling work end-to-end (fail-closed, no silent fallback).
- Keep Qwen path supported (LFM3 deprecated/unwired). Keep repo gates green.

## Model artifacts
- 2B max4k (exported+verified): `../models/qwen35-2b-q4_0-v3.max4k.asmbin` (1.24 GiB)
- 2B max64k (header-patched max_seq_len@36 = 65536): `../models/qwen35-2b-q4_0-v3.max64k.asmbin` (default)
- 4B max4k (exported+verified): `../models/qwen35-4b-q4_0-v3.max4k.asmbin` (2.6 GiB)
- 4B max64k header-patched exists but NOT viable on 8 GB (KV cache alone 16 GiB)
- verifier: `scripts/verify_export_qwen35.py` PASS for 2B/4B
- golden: `scripts/qwen35/golden_2b.json` prompt ids [248045,846,198,44240,15131,303,220,20,4105,13,248046,198,248045,74455,198,248068,271,248069,271], expected generated prefix GEN_TOKENS:9419,1017,0

## Milestones (chronological, key commits)
- bring-up/correctness: delta-net L2 norm `sqrt(sum(x*x)+eps)`; fixed head/index pointer arithmetic in full-attn/delta paths; mixed qkv+z buffer sizing; Qwen3.5 chat prompt/think-stop token IDs (`main.S`/`text.S`); decode stores generated token at `prompt[prompt_len + gen_idx - 1]`; qwen3.5 non-chat context cap honors header up to 65536 (`qwen35_forward.S`).
- `36d42db` S5.0: threaded Qwen3.5 projections — all 6 `matmul_q4_0` call sites in `qwen35_forward.S` converted to `matmul_q4_0_range` (x3=K,x4=0,x5=M).
- `b4a4beb`, `6c76f4c`, `aef8e52`, `dca774a`, `f1934a3`, `ac82dc4` S5: 2tok batched prefill, golden-correct. `qwen35_forward_2tok` + batched MLP/out_proj/qkvz/full-qkv+gate via `matmul_q4_0_2tok_range`; stateful per-token delta/attn sequential under `q35_skip_qkvz`/`q35_skip_outproj`. Golden `9419,1017,0`.
- `242bb29` S5: 4tok Qwen35 prefill, golden-correct. `qwen35_forward_4tok` + `matmul_q4_0_4tok_range` (ctx layout `[q8_0,q8_1,q8_2,q8_3,out0,out1,out2,out3]`, 8 pointers/64 bytes). Transformer dispatch `4 -> 2 -> 1` token chunks. Bug fixed before commit: wrong 4tok ctx layout => corrupted output (`GEN_TOKENS:8160,369,...`); corrected layout restored golden.
- `d8d4dba`: persistent engine/server mode (`asm-llm --server`) + shim reuse. Engine reads header `max_tokens temp sys_len prompt_len\n` + raw sys+prompt bytes; tokenizes/resets/prefills/decodes; emits `\n@@EOR\n`. `qwen35_reset_state(ctx)` zeroes per-layer KV/S/conv between requests.
- `caa45c0`,`3c97af5`,`a6f40bc`,`294981f`,`4c7d249`,`d570795`: shim SSE streaming, warmup opt, INFER_LOCK, SIGTERM cleanup, true incremental SSE over persistent server stdout, stderr metrics drain into usage.
- `501adc0`: LFM3 unwired/deprecated (deleted `.mcp.json`, `ask_lfm3.sh`, `lfm3_mcp_server.py`, `test_lfm3_delegate.py`; docs updated; model files deleted).
- `0e151440`: gates restored post-LFM3 removal (`test_qwen35_runtime.py`, `test_qwen35_chat.py`; Makefile parity/chat smoke -> qwen35; loader guards model-agnostic).
- `c7e2a6a` S6: removed per-request KV arena reset in `qwen35_reset_state` (full-attn reads only 0..pos; request rewrites those rows). `.qmi_bzero` widened to 8-byte stores. max64k server-mode steady wall ~2600ms -> ~2000ms (-23%).
- `e280be8` S6: removed init-time KV/S/conv arena zeroing (anonymous MAP_PRIVATE already zero-filled). `qwen35_reset_state` still zeroes S/conv between requests. max64k server bench (t=2): req0 2061ms, req1 1946ms, req2 1951ms (before c7e2a6a 8351ms).
- `8efe3cc`: shim observability (`threads`, `server_mode` in `/health` and `/v1/models`; `ASM_LLM_THREADS` env, default 2, 1-4).
- `d1dbb39` S7: server prefix-reuse checkpoints (this session). 2 S/conv slot snapshots (end-of-prefill + 256-token stride), LCP token compare, restore best safe checkpoint, prefill suffix only; full-reset fallback.
- `0902826`: plan update for S7.

## S7 detail (implemented this session)
problem:
  - persistent server removed mmap/model-load cost but still prefilled full prompt every request.
  - naive attempt (exact token-prefix extension, snapshot at prev_len) was useless for real chat/Hermes prompts: chat template suffix moves (e.g. prompt ends with user+im_end+assistant+think; extension inserts before suffix), so LCP < prev_len and exact prev_len match fails. Hermes multi-turn also re-tokenizes full conversation.
design:
  - snapshot S/conv only (per linear layer: conv ring at STATE_BASE, S at KV_BASE). No KV snapshot.
  - KV safety invariant: attention reads only 0..pos; reusing prefix C means token IDs [0..C) identical and KV rows [0..C) already written for those IDs; suffix prefill rewrites [C..new_len).
  - 2 slots: slot0=end-of-prefill (pos=prev_len), slot1=last 256-token stride boundary crossed during prefill.
  - on request: tokenize, compute LCP(prev_ids,new_ids); pick best checkpoint (slot0 exact extension; else slot1 if pos<=LCP and pos<new_len); restore slot, invalidate stale ckpts, prefill from C; else full reset + invalidate all.
  - checkpoints saved only after successful prefill, before decode (decode dirties S/conv but never becomes a checkpoint).
  - mmap-fail => ckpt disabled; b.ls fallback when new_len<=prev_len; pos 0 treated as invalid.
code:
  - `01-qwen3-inference/arm64/qwen35_forward.S`: BSS `q35_ckpt_base/slot_bytes/nslots`; `qwen35_snapshot_slot(ctx,slot)`, `qwen35_restore_slot(ctx,slot)`, `.qmi_bcopy`; init allocates 2 slots.
  - `01-qwen3-inference/arm64/main.S`: BSS `srv_prev_ids[MAX_PROMPT_TOKENS*4]`, `srv_prev_len`, `srv_ckpt_pos[2]`, `srv_ckpt_valid[2]`; LCP+restore decision in server path; stride checkpoint on 256-token boundaries in prefill loop (server mode only); end checkpoint + prev_ids save after prefill.
measured (2B max4k, server mode, -t 2, --no-think, nice not used for this micro-test):
  - case template-suffix shift: prompt A 313 tokens ("word "*300, templated) prefill 22102ms; prompt B 318 tokens (A + " extra words...") prefill 4647ms vs fresh 22039ms; output identical ("I cannot"). Reused stride checkpoint at 256; prefetched suffix 256..318 only. ~4.7x prefill reduction.
  - same prompt twice: identical output.
  - different prompt: full reset, correct output.
  - 4B max4k coherence smoke unchanged: "What is 2+2? Answer with the number only." -> `4` (PREFILL_MS 25505, DECODE_TOKENS 2).
limits:
  - single stride slot keeps only last 256-token boundary; prompts <256 tokens or LCP below last boundary fall back to full reset (safe).
  - not a multi-slot ring; real Hermes traces may justify it.
  - no checkpoint for decode-generated token state (by design).

## Performance notes (measured)
- 4tok prefill vs 2tok (19 prompt tokens, 2B max4k, -t2, warm): 4tok 1334ms vs 2tok 1536/1572ms (~-14% warm prefill).
- per-request KV arena reset removal: max64k server-mode steady wall ~2600ms -> ~2000ms (-23%).
- init-time arena zero removal (max64k, t=2): req0 2061ms, req1 1946ms, req2 1951ms (was ~2400-2800ms post-KV-no-reset; 8351ms before).
- thread sweep (25-token warm prefill, nice -n 10): t=2 median 1701ms, t=3 1534ms (~10% faster), t=4 1831ms; decode roughly flat. Service uses -t 3; default remains 2.
- prefix-reuse (S7, 313->318 templated prompt): 22102ms -> 4647ms prefill (~4.7x) with identical output.
- decode remains near memory-bandwidth roofline for 2B Q4_0 (low ROI for asm micro-scheduling).

## Shim / Hermes integration
- shim: `src/scripts/openai_compat_shim.py` (8091, /health /v1/models /v1/chat/completions, tools/tool_choice/tool_calls/role=tool translation, SSE, server mode persistent worker, INFER_LOCK, warmup opt, stderr metrics drain).
- default model alias: `qwen35-2b -> qwen35-2b-q4_0-v3.max64k.asmbin`, `qwen35-4b -> qwen35-4b-q4_0-v3.max4k.asmbin`.
- Hermes: `hermes chat --provider custom --base-url http://127.0.0.1:8091/v1 ...` (without --provider custom Hermes may silently fall back to cloud). Fail-closed guard: `scripts/verify_hermes_toolloop.sh`.

## Verification gates (green on HEAD)
- `make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 all`
- `make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 check`
- `python3 scripts/test_qwen35_runtime.py 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm`
- `python3 scripts/test_qwen35_chat.py 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm`
- `python3 scripts/test_loader_guards.py 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm`
- `python3 scripts/test_shim_smoke.py`
- manual smokes: 4B coherence (`4`), server prefix-reuse same-output check, shim e2e `/v1/chat/completions`.

## Known limitations / next candidates
- single stride checkpoint slot (last 256 boundary only); multi-slot ring if real traces miss reuse.
- prompt <256 tokens: no stride checkpoint (end checkpoint exists but only helps exact extension; template shift usually prevents exact match).
- decode bandwidth-bound.
- 4B max64k infeasible on 8 GB.
- server streaming is incremental stdout chunks, not per-token engine protocol.
- Slothy has no A76/SDOT model here.

## Key lessons
- "Prefix reuse" fails in practice when chat templates append a moving suffix: exact token-prefix match against previous full prompt breaks even though user/content prefix is shared. LCP + checkpoint restore is the safe minimal fix.
- Checkpoint S/conv only; do not snapshot KV (large, and unnecessary given bounded read/write invariant).
- Snapshot after prefill, before decode; decode-mutated S/conv must never be reused as a checkpoint.
- Anonymous MAP_PRIVATE is already zero-filled; init memset was pure waste on large contexts.
- Per-request KV reset was unnecessary because valid KV range is 0..pos and rewritten by prefill.
- Always test with real protocol format (shim sends temp as integer hundredths, not "0.0").
- Verify Hermes with `--provider custom`; without it local endpoint can be silently bypassed.
