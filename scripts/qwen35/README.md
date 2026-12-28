# Qwen3.5 (llm.asm arm64) — local Hermes/shim notes

## Hermes verification (MUST use `--provider custom`)

`hermes chat --base-url ...` only applies with `--provider custom`. Without it,
Hermes may resolve an unknown model name via a cloud provider and silently fall
back (e.g. `Model fallback: qwen35-2b via anthropic ... using claude-sonnet-5-6`),
which contaminates "success" output.

Correct:

```sh
hermes chat --provider custom --base-url http://127.0.0.1:8091/v1 --api-key local -m qwen35-2b \
  -q "Reply with just: OK" --oneshot --quiet
```

Fail-closed check (rejects fallback tell): `scripts/verify_hermes_toolloop.sh`.

## Shim

```sh
ASM_LLM_BIN="$PWD/01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm" \
ASM_LLM_MODEL="$PWD/../models/qwen35-2b-q4_0-v3.max64k.asmbin" \
ASM_LLM_PORT=8091 ASM_LLM_THREADS=2 ASM_LLM_NICE=10 ASM_LLM_MAX_TOKENS=128 \
python3 scripts/openai_compat_shim.py
```

Endpoints: `/health`, `/v1/models`, `POST /v1/chat/completions` (SSE streaming for plain text; buffered for tool-call extraction).
