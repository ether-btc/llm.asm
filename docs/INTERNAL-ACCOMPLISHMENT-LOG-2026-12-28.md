---
title: "Qwen3.5 on Raspberry Pi 500 via pure-asm llm.asm — internal accomplishment log"
date: 2026-12-28
status: internal
publish_target: dev.to (draft source; not public)
project: llm.asm / llm-asm-lfm3
branch: lfm3-arm64
repo: https://github.com/ether-btc/llm.asm (fork), upstream https://github.com/alesha-pro/llm.asm
head: ed76ef9e35be37909d2b0b043ec8b2ecd6760220
scope:
  - "Bring up Qwen3.5 (2B/4B) on Raspberry Pi 500 (Cortex-A76, aarch64, 8 GB) in pure AArch64 assembly inference engine (llm.asm arm64)."
  - "Make it usable through an OpenAI-compatible local shim and real Hermes tool-calling."
  - "Optimize prefill (S5) without breaking correctness."
  - "Deprecate LFM3 path."
hardware:
  host: "Raspberry Pi 500"
  cpu: "Cortex-A76 (aarch64)"
  ram_gb: 8
  os: "Debian 12 bookworm"
  kernel: "6.12.119+rpt-rpi-2712"
  constraints:
    - "Work on /mnt/usb32 (avoid root pressure)."
    - "No long-running benchmarks/soaks."
    - "Port 8081 reserved by unrelated service; shim uses 8091."
    - "Prefer nice -n 10 -t 2 for responsiveness."
---

# Internal accomplishment log (machine-readable narrative)

## 1. Outcome (current)

Qwen3.5 2B runs locally on Raspberry Pi 500 through the pure-asm arm64 engine, with a local OpenAI-compatible shim and verified Hermes tool-calling. 4B runs (max4k). LFM3 delegate/MCP wiring removed; Qwen3.5 is the supported local path.

- Default 2B model: `models/qwen35-2b-q4_0-v3.max64k.asmbin` (header max_seq=65536).
- 4B supported config: `models/qwen35-4b-q4_0-v3.max4k.asmbin` (max_seq=4096). 4B max64k is **not viable** on 8 GB (KV cache alone 16 GiB; see §6).
- Shim: `src/scripts/openai_compat_shim.py` on `127.0.0.1:8091`, advertises `context_length` in `/health` and `/v1/models`.

## 2. What was built/fixed

### 2.1 Qwen3.5 arm64 bring-up / correctness
- Exported and verified Q4_0 v3 max4k asmbins for Qwen3.5-2B/4B (`verify_export_qwen35.py` PASS).
- Fixed Gated DeltaNet numerics: L2 norm uses `sqrt(sum(x*x)+eps)` (not rsqrt-only path).
- Fixed full-attn/delta index & pointer arithmetic (q/k/v/S/conv-state/gated-norm z byte addressing).
- Fixed mixed qkv+z buffer sizing.
- Added Qwen3.5 chat prompt/think-stop token IDs (`main.S`/`text.S`); decode stores generated token at `prompt[prompt_len + gen_idx - 1]`.
- Raised Qwen3.5 non-chat context cap to honor header up to 64k (`qwen35_forward.S`: `mov x10, #65536`).
- Created max64k 2B header-patched model (`max_seq_len` at header offset 36 = 65536). 4B max64k file also created but not runnable on 8 GB.

### 2.2 Performance (S5, 2tok batched prefill)
Baseline problem: prefill was weight-bandwidth bound (~1.24 GiB/token Q4_0). 2tok weight-stationary batching reduces weight reloads.

Landed steps (all golden-preserving, `GEN_TOKENS:9419,1017,0`):
1. `b4a4beb` — structural 2tok prefill dispatch wrapper (`qwen35_forward_2tok`), no speedup (correctness scaffold).
2. `6c76f4c` — batched MLP `gate_up` + `down` across 2 tokens (`matmul_q4_0_2tok_range`, weight-stationary).
3. `aef8e52` — batched delta/full `out_proj` across 2 tokens (`q35_skip_outproj` flag; per-token stateful delta/attn kept sequential).
4. `dca774a` — added `q35_skip_qkvz` plumbing (no behavior change; enables qkvz batching).
5. `f1934a34` — batched qkvz/qkv+gate projections in 2tok prefill (delta+full): batched matmul -> split/copy mixed buffers -> stateful per-token pass with `skip_qkvz+skip_outproj` -> batched out_proj+residual.
6. `ac82dc49` — named 2tok scratch frame offsets (`QF_SCRATCH_LR`/`QF_POS1`) (no behavior change).

Measured (2B, 19 prompt tokens, `-t 2`, max64k, Pi 500, same-box noisy):
- Pre-Qwen35-threading baseline (earlier): 27068ms prefill / 6400ms decode (`-t 1`, 133tok); 20199/4591 (`-t 2`).
- S5 2tok wrapper: 2804ms prefill.
- +MLP batched: 2181ms.
- +out_proj batched: 1569ms.
- +qkvz/qkv+gate batched: golden-correct; noisy apples-to-apples run this session avg 2656ms baseline vs 1857ms patched (system load/thermals noisy; no regression). Earlier 11365ms "7x slowdown" reading was measurement noise on a loaded box, not a code regression (patch reproduced green).
- Decode unchanged (~140-150ms/tok class, near bandwidth floor).

Bandwidth ceiling (sanity): 1.24 GiB/token * 10 GB/s ≈ 124 ms/tok decode floor; 2tok prefill floor ≈ 62 ms/tok. Measured ~83 ms/tok prefill => ~26% over ceiling, modest remaining headroom.

### 2.3 OpenAI-compatible shim + Hermes tool-calling
- `src/scripts/openai_compat_shim.py`: `/health`, `/v1/models`, `POST /v1/chat/completions` (stream + non-stream), OpenAI `tools`/`tool_choice`/`tool_calls`/`role=tool` translation, SSE tool_call deltas, prompt compaction for small-context models (preserves tool schema/MUST-call tail), `ASM_LLM_DEBUG` gated logs, `SO_REUSEADDR`, default port 8091.
- Aliases: `qwen35-2b -> max64k`, `qwen35-4b -> max4k`.
- `ed76ef9` advertises `context_length` in `/health` and `/v1/models` (`ASM_LLM_CONTEXT_LENGTH` default 65536; qwen35-2b=65536, qwen35-4b=4096).
- **SUPERSEDED (verification defect, 2026-12-28):** the two Hermes-agent claims below were recorded without `--provider custom`; `hermes chat --base-url` applies only with `--provider custom`. Without it Hermes resolved `qwen35-2b` via the anthropic wire and silently fell back. Fallback tell (stderr): `Model fallback: qwen35-2b via anthropic could not respond (provider failure: HTTP 404: not found: /v1/messages); using claude-sonnet-5-6 via anthropic.` The `OK` / `HERMES_TOOL_OK` outputs from those runs cannot be attributed to local 2B.
  - ~~Hermes verified: `hermes chat --base-url http://127.0.0.1:8091/v1 --api-key local -m qwen35-2b -q "Reply with just: OK" --oneshot --quiet` => `OK`.~~
  - ~~Real tool loop verified (post-compaction fix): terminal tool dispatched/executed/result returned; grounded stdout `HERMES_TOOL_OK`.~~
- **Corrected verification (2026-12-28, `--provider custom` required):**
  - Oneshot (local shim, no fallback tell): `hermes chat --provider custom --base-url http://127.0.0.1:8091/v1 --api-key local -m qwen35-2b -q "Reply with just: OK" --oneshot --quiet` => `OK` (stderr: harmless onnxruntime DRM probe warning only; no `Model fallback` / no `provider retry wait`).
  - Agent tool loop (coordinator reverification, corrected flags): `hermes chat --provider custom --base-url http://127.0.0.1:8091/v1 --api-key local -m qwen35-2b -q '<terminal-tool task>' --oneshot` executed terminal `echo HERMES_TOOL_OK`, exit 0; duration 2m08s; 4 messages (1 user, 2 tool calls); no fallback line. API-level tool_call also confirmed (`tool_choice=required` -> `get_weather` tool_call, `finish_reason=tool_calls`, prompt_tokens=152 completion_tokens=13 prefill_ms=13218/12872 decode_ms=1925/1915).
  - Fail-closed guard: `scripts/verify_hermes_toolloop.sh` (runs corrected command; exits nonzero on `Model fallback` / `provider retry wait` / missing grounded output). Rerun this session: PASS (no fallback tell, exit 0, `HERMES_TOOL_OK` present); model echoed command as text (0 tool calls) in that run — no-fallback confirmed, weaker than coordinator's executed-tool proof.
- Live shim API smoke after restart (direct HTTP, not Hermes agent): `/health` OK with `context_length`; plain completion `OK`; `tool_choice=required` returned valid `terminal` tool_call (`echo HERMES_TOOL_OK`).

### 2.4 LFM3 deprecation
- `501adc0` removed `.mcp.json`, `src/scripts/ask_lfm3.sh`, `src/scripts/lfm3_mcp_server.py`, `src/scripts/test_lfm3_delegate.py`; updated LFM3 docs to deprecated; deleted LFM3 model files.
- `0e151440` restored green gates after removal: added `test_qwen35_runtime.py` + `test_qwen35_chat.py`; rewired Makefile parity/chat smoke to qwen35; made loader guards model-agnostic; removed broken LFM3 parity/chat tests.

### 2.5 Test/smoke
- `bec3656` added `src/scripts/test_shim_smoke.py` (fake asm-llm backend): `/health`, `/v1/models`, non-tool completion, tool_call extraction. PASS.

## 3. Verification evidence (commands)

Run from `src/` unless noted:

```sh
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 all
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 check
python3 scripts/test_qwen35_runtime.py 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm
python3 scripts/test_qwen35_chat.py 01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm
python3 scripts/test_shim_smoke.py
# fail-closed Hermes agent loop (requires running shim + hermes; rejects silent fallback):
bash scripts/verify_hermes_toolloop.sh http://127.0.0.1:8091/v1 qwen35-2b
```

Golden: `GEN_TOKENS:9419,1017,0` for prompt tokens from `scripts/qwen35/golden_2b.json`.

## 4. Key commits (this workstream)

| Commit | Summary |
|---|---|
| `36d42db` | Thread Qwen3.5 projections via `matmul_q4_0_range` (workers) |
| `560a903` | Allow 64k max_seq; default max64k model on port 8091 |
| `501adc0` | Deprecate/unwire LFM3 delegate+MCP wiring |
| `0e151440` | Replace broken LFM3 gates with Qwen3.5 runtime/chat smoke |
| `b4a4beb` | 2tok prefill dispatch wrapper (structural) |
| `6c76f4c` | Batch MLP gate_up/down across 2tok prefill |
| `aef8e52` | Batch delta/full out_proj across 2tok prefill |
| `dca774a` | Add skip_qkvz flag plumbing |
| `bec3656` | Shim smoke test |
| `f1934a3` | Batch qkvz/qkv+gate projections in 2tok prefill |
| `ac82dc4` | Name 2tok scratch frame offsets |
| `ed76ef9` | Shim advertises context_length |

## 5. Decisions / constraints

- 2B first (fits RAM, has golden). 4B same arch but RAM/latency tighter.
- 2tok batching is weight-stationary for projections; stateful delta/attn remains sequential per token (correctness-first).
- `-t 2` best measured prefill/decode tradeoff on Pi 500 for this workload.
- Port 8091 for shim (8081 reserved).
- No git-add/handmade commits; commits via eval commit namespace in agent workflow.
- Do not use 4B 64k on 8 GB.

## 6. Limits / open items

- **4B max64k infeasible on 8 GB**: 4B dims `dim=2560 hidden=9216 layers=32 heads=16 n_kv=4 hd=256` => 64k KV cache alone = 16 GiB. 4B max4k is the supported 4B config.
- **Bandwidth ceiling**: 2B Q4_0 prefill already ~26% above theoretical floor; further wins are modest (4tok path would be the next structural step, but large/risky).
- **Slothy**: installed (`0.2.2`) but cannot parse macro-heavy q4 SDOT loop as-is (missing `sdot/addv/scvtf/fcvtl/fmul/fmla` instruction models); no A76 model (nearest N1-experimental/A72). Needs hand-expanded loop slice + model extension + golden/check.
- **Hermes context_length config**: no `qwen35/8091` entry found in `~/.hermes/config.yaml`; shim now advertises context_length itself.

## 7. BGE embeddings side note (research)

Local BGE embeddings work on this Pi (CPU): `onnxruntime 1.26.0` CPUExecutionProvider + `fastembed 0.8.0`, model `BAAI/bge-small-en-v1.5` cached at `~/.cache/hermes-fastembed/`. Smoke produced 384-dim float32 vectors. The noisy `GetGpuDevices /sys/class/drm/card0|card1 ... device/vendor` warnings are harmless VC4 DRM probe noise (not CUDA failure); can be silenced via ORT log severity. Hermes LCM embedding env config exists but is currently disabled (`~/.config/environment.d/lcm-embeddings.conf.disabled`). asm-llm itself is decoder-only; BGE via fastembed is the right embedding path.

## 8. Artifacts / paths

- Engine binary: `src/01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm`
- Shim: `src/scripts/openai_compat_shim.py`
- Shim smoke: `src/scripts/test_shim_smoke.py`
- Qwen runtime/chat smoke: `src/scripts/test_qwen35_runtime.py`, `src/scripts/test_qwen35_chat.py`
- Golden/ref: `src/scripts/qwen35/golden_2b.json`, `src/scripts/qwen35/ref_numpy.py`
- Plan: `PLAN.md`
- This log: `docs/INTERNAL-ACCOMPLISHMENT-LOG-2026-12-28.md`
