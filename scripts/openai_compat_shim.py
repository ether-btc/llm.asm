#!/usr/bin/env python3
"""Tiny OpenAI-compatible chat-completions shim for local llm.asm arm64 binaries.

Purpose: let Hermes (or any OpenAI-compatible client) call local asm-llm as
an OpenAI chat model. Minimal, stdlib-only, single-request-per-process.

Endpoints:
  GET  /v1/models
  POST /v1/chat/completions   (stream=false only)

Environment:
  ASM_LLM_BIN      default: ../01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm
  ASM_LLM_MODEL    default: ../../models/qwen35-2b-q4_0-v3.max4k.asmbin
  ASM_LLM_THREADS  default: 2
  ASM_LLM_NICE     default: 10
  ASM_LLM_MAX_TOKENS default: 128
  ASM_LLM_TEMP     default: 0   (hundredths, 0=greedy)
  ASM_LLM_SYSTEM   default: "You are a helpful assistant. Answer briefly and directly."
  ASM_LLM_TIMEOUT  default: 300 seconds
  ASM_LLM_HOST     default: 127.0.0.1
  ASM_LLM_PORT     default: 8081
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = str(ROOT / "01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm")
DEFAULT_MODEL = str(ROOT.parent / "models" / "qwen35-2b-q4_0-v3.max4k.asmbin")


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(int(os.environ.get(name, str(default))), hi))
    except Exception:
        return default


def _run(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
    p = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except Exception:
            pass
        try:
            out, err = p.communicate(timeout=2)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
            p.kill()
            out, err = p.communicate()
        raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err)
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def _messages_to_prompt(messages: Any) -> tuple[str, str | None]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    system = None
    parts: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            # minimal content-parts support
            texts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    texts.append(part["text"])
            content = "\n".join(texts)
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError("message role/content must be strings")
        if role == "system":
            system = content if system is None else system + "\n\n" + content
        elif role == "user":
            parts.append(content)
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"{role}: {content}")
    if not parts:
        # system-only prompt: give model an empty user turn.
        parts.append("Hello.")
    return "\n\n".join(parts).strip(), system


def _metrics(stderr: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in (stderr or "").splitlines():
        # asm-llm emits: "PREFILL_MS:.. DECODE_MS:.. DECODE_TOKENS:.. PROMPT_TOKENS:.."
        for tok in line.replace(",", " ").split():
            if ":" not in tok:
                continue
            k, v = tok.split(":", 1)
            k = k.strip()
            if k in {"PREFILL_MS", "DECODE_MS", "DECODE_TOKENS", "PROMPT_TOKENS"}:
                try:
                    out[k.lower()] = int(v.strip())
                except Exception:
                    pass
    return out


def _chat_completion(body: dict[str, Any]) -> dict[str, Any]:
    if body.get("stream"):
        raise ValueError("stream=true is not supported by this minimal shim")
    model = body.get("model") or os.environ.get("ASM_LLM_MODEL", DEFAULT_MODEL)
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a string")
    prompt, msg_system = _messages_to_prompt(body.get("messages"))
    system = msg_system or os.environ.get("ASM_LLM_SYSTEM", "You are a helpful assistant. Answer briefly and directly.")
    if not isinstance(system, str):
        raise ValueError("system prompt must be a string")

    max_tokens = body.get("max_tokens", body.get("max_completion_tokens", _env_int("ASM_LLM_MAX_TOKENS", 128, 1, 512)))
    try:
        max_tokens = max(1, min(int(max_tokens), 512))
    except Exception as e:
        raise ValueError(f"max_tokens must be an integer: {e}") from e
    threads = _env_int("ASM_LLM_THREADS", 2, 1, 4)
    nice_n = _env_int("ASM_LLM_NICE", 10, 0, 19)
    timeout_s = _env_int("ASM_LLM_TIMEOUT", max(60, max_tokens * 3), 5, 3600)

    # OpenAI temperature is float; asm-llm expects hundredths int.
    temp = body.get("temperature", None)
    if temp is None:
        temp_hundredths = _env_int("ASM_LLM_TEMP", 0, 0, 200)
    else:
        try:
            temp_hundredths = max(0, min(int(round(float(temp) * 100)), 200))
        except Exception as e:
            raise ValueError(f"temperature must be a number: {e}") from e

    bin_path = os.environ.get("ASM_LLM_BIN", DEFAULT_BIN)
    model_path = model
    # Allow short aliases.
    aliases = {
        "qwen35-2b": str(ROOT.parent / "models" / "qwen35-2b-q4_0-v3.max4k.asmbin"),
        "qwen35-4b": str(ROOT.parent / "models" / "qwen35-4b-q4_0-v3.max4k.asmbin"),
        "lfm3": str(ROOT.parent / "models" / "lfm3-1.7b-qad-q4_0.max64k.asmbin"),
    }
    model_path = aliases.get(model_path, model_path)

    if not Path(bin_path).exists():
        raise FileNotFoundError(f"asm-llm binary not found: {bin_path}")
    if not Path(model_path).exists():
        raise FileNotFoundError(f"model not found: {model_path}")

    cmd = [
        "nice", "-n", str(nice_n),
        bin_path,
        "-m", model_path,
        "-p", prompt,
        "--system", system,
        "--no-think",
        "-n", str(max_tokens),
        "-t", str(threads),
        "--temp", str(temp_hundredths),
    ]
    t0 = time.time()
    p = _run(cmd, timeout=timeout_s)
    elapsed_ms = int((time.time() - t0) * 1000)
    if p.returncode != 0:
        msg = ((p.stderr or "") + "\n" + (p.stdout or "")).strip() or f"exit {p.returncode}"
        raise RuntimeError(msg)

    answer = (p.stdout or "").strip("\n")
    usage = _metrics(p.stderr)
    completion_tokens = usage.get("decode_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    finish_reason = "stop"
    if completion_tokens is not None and completion_tokens >= max_tokens:
        finish_reason = "length"

    return {
        "id": f"chatcmpl-asmllm-{int(t0 * 1000)}",
        "object": "chat.completion",
        "created": int(t0),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": (prompt_tokens + completion_tokens) if prompt_tokens is not None and completion_tokens is not None else None,
            "elapsed_ms": elapsed_ms,
            **usage,
        },
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "asmllm-openai-shim/0.1"

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as e:
            raise ValueError(f"invalid JSON: {e}") from e
        if not isinstance(obj, dict):
            raise ValueError("request body must be a JSON object")
        return obj

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[shim] {self.address_string()} {fmt % args}\n")

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/models":
            model = os.environ.get("ASM_LLM_MODEL", DEFAULT_MODEL)
            self._send_json(200, {
                "object": "list",
                "data": [
                    {"id": model, "object": "model", "owned_by": "local"},
                    {"id": "qwen35-2b", "object": "model", "owned_by": "local"},
                    {"id": "qwen35-4b", "object": "model", "owned_by": "local"},
                ],
            })
            return
        if self.path in {"/health", "/healthz"}:
            self._send_json(200, {"ok": True})
            return
        self._send_json(404, {"error": {"message": f"not found: {self.path}", "type": "not_found"}})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": f"not found: {self.path}", "type": "not_found"}})
            return
        try:
            body = self._read_json()
            resp = _chat_completion(body)
            self._send_json(200, resp)
        except ValueError as e:
            self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except FileNotFoundError as e:
            self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
        except subprocess.TimeoutExpired:
            self._send_json(504, {"error": {"message": "asm-llm timeout", "type": "timeout"}})
        except Exception as e:
            self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})


def main() -> None:
    host = os.environ.get("ASM_LLM_HOST", "127.0.0.1")
    port = _env_int("ASM_LLM_PORT", 8081, 1, 65535)
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"asm-llm OpenAI shim listening on http://{host}:{port}/v1", flush=True)
    print(f"  bin={os.environ.get('ASM_LLM_BIN', DEFAULT_BIN)}", flush=True)
    print(f"  model={os.environ.get('ASM_LLM_MODEL', DEFAULT_MODEL)}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
