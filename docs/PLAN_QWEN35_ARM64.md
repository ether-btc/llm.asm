# Qwen3.5 (4B target, 2B bring-up) — ARM64 llm.asm Linux port plan

Status: **P0 recon done (2026-12-27)**. No engine code yet.
Owner: agent session (Pi 500). Branch: `lfm3-arm64` (same repo).

## Goal
Run Qwen3.5 (target 4B, bring-up 2B) on Raspberry Pi 500 (Cortex-A76 aarch64, 8GB, Debian 12) via pure-asm arm64 Linux `llm.asm` engine. Produce local inference binary; optional Hermes OpenAI shim later.

## Non-goals (now)
- Vision/mmproj.
- Qwen4 / Qwen3.8.
- 64k soak / full benchmark.
- Touching `hermes-llama@8086` (d1omni/llama.cpp service).

## Recon facts (verified)

### Reuse in repo
- `scripts/export_weights.py` already exports Qwen3.5 v3 (`--quant q4_0|q8_0`, HF safetensors dir). v3 spec: `scripts/ASMBIN_V3.md`.
- Verifiers: `scripts/verify_export_qwen35.py`, `scripts/test_verify_export_qwen35.py`.
- Ref/golden: `scripts/qwen35/ref_numpy.py` (2B float32 reference), `scripts/qwen35/golden_2b.json`.
- x86 qwen35 algorithm refs exist (baremetal/sm86/gfx) — reference only.

### Missing (arm64 Linux target)
- `01-qwen3-inference/arm64/`: no v3 loader/dispatch, no `qwen35.inc/forward`, no DeltaNet, no Qwen3.5 gated full-attn path, no Qwen3.5 chat-template wiring.

### Model dims (HF configs)

| | Qwen3.5-2B | Qwen3.5-4B |
|---|---:|---:|
| layers (full/linear) | 24 (6/18) | 32 (8/24) |
| pattern | 3 linear + 1 full (`full_attention_interval=4`) | same |
| dim / hidden | 2048 / 6144 | 2560 / 9216 |
| heads kv / head_dim | 8/2 / 256 | 16/4 / 256 |
| linear k/v heads (kdim/vdim) | 16/16 (128/128) | 16/32 (128/128) (**v>k**) |
| conv_k / rot_dim | 4 / 64 | 4 / 64 |
| vocab / tie / eps / theta | 248320 / true / 1e-6 / 10M | same |
| mRoPE | interleaved, section [11,11,10], partial_rotary 0.25 | same |
| q4_0 alignment | ok | ok |

### Memory estimate (Q4_0 proj + Q8 emb)
- 2B weights ~1.22 GiB; 4B ~2.45 GiB (rough).
- Full-attn KV (fp16 K/V, full layers only): 2B 12 KB/tok (4k=48 MB), 4B 32 KB/tok (4k=128 MB, 8k=256 MB).
- DeltaNet fixed state (4B): S = 24 * 32 * 128 * 128 * 4B ~= 48 MB; conv ring ~= 2.3 MB.
- 4B @4k ctx ~2.8–3.1 GiB total => fits 8GB. Use Q4_0, cap `max_seq` (4k bring-up, 8k target).

### GGUF tensor map (unsloth Qwen3.5-4B-Q4_0.gguf, verified)
- Common: `token_embd.weight` Q6_K [2560,248320], `output_norm.weight` F32 [2560].
- Linear (DeltaNet) layers: `attn_norm`, `attn_qkv` Q4_0 [2560,8192], `attn_gate` Q4_0 [2560,4096], `ssm_a` F32 [32], `ssm_alpha.weight` Q8_0 [2560,32], `ssm_beta.weight` Q8_0 [2560,32], `ssm_conv1d.weight` F32 [4,8192], `ssm_dt.bias` F32 [32], `ssm_norm.weight` F32 [128], `ssm_out.weight` Q? [4096,2560], ffn/post_norm.
- Full layers (3,7,11,15,19,23,27,31): `attn_q` Q4_0 [2560,8192], `attn_k` Q4_0 [2560,1024], `attn_v` Q4_0 [2560,1024], `attn_output` Q4_0 [4096,2560], `attn_q_norm` F32 [256], `attn_k_norm` F32 [256], ffn/post_norm.
- Note: GGUF is mixed-quant (Q4_0/Q4_1/Q8_0/Q6_K/F32) and HF-name-mapped exporter expects HF safetensors. **Decision:** P1a use HF safetensors + existing exporter (2B first). P1b for 4B: temp-download HF on `/` (18G free) then delete after export, or add GGUF->v3 backend (only if disk blocks).

## Roadmap (gates per phase)

### P0 — recon/de-risk (this step)
- [x] Confirm dims/GGUF tensor map/memory fit.
- [ ] Read `ref_numpy.py` fully + v3 spec fully + exporter v3 path; DeltaNet invariant checklist.
- [ ] Lock export source/quant/ctx defaults.
- Gate: plan + decision recorded.

### P1 — export + verify (2B first, then 4B)
- [ ] 2B HF safetensors (4.55GB) downloaded temp (`/tmp`/`/`), export v3 Q4_0, verify with `verify_export_qwen35.py`, delete HF source.
- [ ] 4B HF safetensors (9.3GB) temp on `/` or GGUF backend; export v3 Q4_0, verify.
- [ ] Record SHA256/sizes in plan.
- Gate: verifier PASS (2B mandatory, 4B artifact).

### P2 — arm64 v3 loader/dispatch scaffold
- [ ] `qwen35.inc` + constants + v3 header/desc parse.
- [ ] arena: full-attn KV only for full layers; DeltaNet fixed S + conv ring; scratch/logits.
- [ ] `main.S`/`transformer.S` dispatch v3; tokenizer ids from header; chat template/no-think default.
- Gate: loads 2B/4B, no crash; `make ... DOTPROD=1 THREADS=1 TEXT=1 smoke` (Qwen3) + LFM3 parity green.

### P3 — full-attn layer (scalar-correct first)
- [ ] q/gate deinterleave per head, QK norm, partial RoPE rot_dim=64, GQA 16/4 head_dim 256, attn_output_gate before o_proj, residual.
- Gate: layer/token parity on 2B small case; Qwen3/LFM3 green.

### P4 — Gated DeltaNet layer (highest risk)
- [ ] conv4 tap-major [4][C] + SiLU, q/k/v/z split, l2n(q)/sqrt(LD)+l2n(k), a/b/negExpA/softplus decay, recurrent S update with 32v/16k head ratio, gated norm*w*silu(z), out_proj.
- [ ] scalar-correct then NEON.
- Gate: parity vs ref_numpy/golden 2B.

### P5 — end-to-end 2B parity → 4B bring-up
- [ ] 2B greedy golden token IDs match (arm64).
- [ ] 4B run on Pi (RSS/latency, capped ctx), bounded coherent output + reference parity.
- [ ] perf after correctness (reuse Q4 matmul/thread pattern).
- Gate: 2B golden PASS; 4B no OOM/crash + sane output; Qwen3/LFM3 green.

### P6 — optional Hermes shim
- [ ] local OpenAI chat_completions shim + Hermes provider config. Experimental text-only.

## Invariants checklist (from ref_numpy/spec)
- Norm: `x * rsqrt(mean(x*x)+eps) * (1+w)` (baked in v3 except DeltaNet gnorm_w plain).
- Full attn: q_proj per-head interleaved `[q_h(256)|gate_h(256)]`; deinterleave to q and gate blocks. QK norm before RoPE. Partial RoPE: rotate first 64 dims only, pairs (i,i+32), angles `pos * inv_freq[i]`, `inv_freq[i]=theta^(-2i/rot_dim)`, theta=10M.
- Scale = `head_dim^-0.5 = 256^-0.5 = 1/16`.
- Gate: `o = o * sigmoid(gate)` before o_proj.
- DeltaNet: mixed=qkv@x; z=z_proj; a/b projections. conv over last 4 (tap-major [4][C], no bias) then SiLU. q/k/v split head-major. q=l2n(q)/sqrt(LD), k=l2n(k). beta=sigmoid(b), g = -exp(A_log)*softplus(a+dt_bias). S per (key-group) [128,128] fp32: `S=S*exp(g); kv=S.T@k; delta=(v-kv)*beta; S=S+outer(k,delta); o=S.T@q`. output=`rms(o)*norm_w*silu(z)`.
- **4B head ratio:** 32 value heads / 16 key heads => value head h uses key head `h*Hk/Hv`.

## Delegation / execution rules
- Main agent owns integration, verification, commits (eval `commit` namespace).
- `opencode` for read-only scouting/judge; `mcode` judge before idle when available; `codex exec` fallback. `commandcode` only interactive.
- No parallel source-file edits by subagents.
- Every phase touching shared code: Qwen3 smoke + LFM3 parity green.

## Commands
```sh
# export (HF dir)
python3 scripts/export_weights.py --model-dir <hf_dir> --out <out.asmbin> --max-seq-len 4096 --quant q4_0
python3 scripts/verify_export_qwen35.py --model-dir <hf_dir> --asmbin <out.asmbin>

# arm64 build/check
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 all
make -C 01-qwen3-inference/arm64 DOTPROD=1 THREADS=1 TEXT=1 PREFILL=1 check
```
