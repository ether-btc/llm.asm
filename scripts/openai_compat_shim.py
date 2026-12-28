#!/usr/bin/env python3
"""Tiny OpenAI-compatible chat-completions shim for local llm.asm arm64 binaries.

Purpose: let Hermes (or any OpenAI-compatible client) call local asm-llm as
an OpenAI chat model. Minimal, stdlib-only, single-request-per-process.

Hermes (REQUIRED flag):
  hermes chat --provider custom --base-url http://127.0.0.1:8091/v1 --api-key local -m qwen35-2b ...
  --base-url only applies with --provider custom. Without it Hermes may resolve
  the model via a cloud provider and silently fall back (contaminated "success").

Endpoints:
  GET  /v1/models
  POST /v1/chat/completions   (streaming and non-streaming, tool calling)

Environment:
  ASM_LLM_BIN      default: ../01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm
  ASM_LLM_MODEL    default: ../../models/qwen35-2b-q4_0-v3.max64k.asmbin
  ASM_LLM_THREADS  default: 2
  ASM_LLM_NICE     default: 10
  ASM_LLM_MAX_TOKENS default: 128
  ASM_LLM_TEMP     default: 0   (hundredths, 0=greedy)
  ASM_LLM_SYSTEM   default: "You are a helpful assistant. Answer briefly and directly."
  ASM_LLM_TIMEOUT  default: 300 seconds
  ASM_LLM_HOST     default: 127.0.0.1
  ASM_LLM_PORT     default: 8091
  ASM_LLM_PROMPT_CHARS default: 4000 (prompt budget before compaction)
  ASM_LLM_WARMUP   default: 0 (1 = background posix_fadvise(WILLNEED) bin+model at startup)
  ASM_LLM_DEBUG    default: 0 (1 = prompt sizes + tracebacks on stderr)
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = str(ROOT / "01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm")
DEFAULT_MODEL = str(ROOT.parent / "models" / "qwen35-2b-q4_0-v3.max64k.asmbin")
DEBUG = os.environ.get("ASM_LLM_DEBUG", "0") == "1"
INFER_LOCK = threading.Lock()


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




_SERVER_LOCK = threading.Lock()
_SERVER_PROC: subprocess.Popen[bytes] | None = None
_SERVER_MODEL: str | None = None
_SERVER_METRICS: dict[str, int] = {}
_SERVER_METRICS_LOCK = threading.Lock()


def _server_enabled() -> bool:
    v = os.environ.get("ASM_LLM_SERVER", "1").strip().lower()
    return v not in {"0", "false", "no", "off"}


def _server_cmd(model_path: str) -> list[str]:
    bin_path = os.environ.get("ASM_LLM_BIN", DEFAULT_BIN)
    threads = _env_int("ASM_LLM_THREADS", 2, 1, 4)
    nice_n = _env_int("ASM_LLM_NICE", 10, 0, 19)
    return ["nice", "-n", str(nice_n), bin_path, "-m", model_path, "--server", "--no-think", "-n", "128", "-t", str(threads)]


def _kill_server_locked() -> None:
    global _SERVER_PROC, _SERVER_MODEL
    p = _SERVER_PROC
    _SERVER_PROC = None
    _SERVER_MODEL = None
    if p is None:
        return
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass
    try:
        p.wait(timeout=2)
    except Exception:
        pass


def _drain_server_stderr(p: subprocess.Popen[bytes]) -> None:
    try:
        assert p.stderr is not None
        while True:
            line = p.stderr.readline()
            if not line:
                break
            try:
                text = line.decode("utf-8", errors="replace")
            except Exception:
                continue
            m = _metrics(text)
            if m:
                with _SERVER_METRICS_LOCK:
                    _SERVER_METRICS.update(m)
    except Exception:
        pass


def _ensure_server(model_path: str) -> subprocess.Popen[bytes]:
    global _SERVER_PROC, _SERVER_MODEL
    p = _SERVER_PROC
    if p is not None and p.poll() is None and _SERVER_MODEL == model_path:
        return p
    _kill_server_locked()
    cmd = _server_cmd(model_path)
    _SERVER_PROC = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    _SERVER_MODEL = model_path
    t = threading.Thread(target=_drain_server_stderr, args=(_SERVER_PROC,), daemon=True)
    t.start()
    return _SERVER_PROC


def _server_request_stream(model_path: str, prompt: str, system: str, max_tokens: int, temp_hundredths: int, timeout_s: int):
    """Yield decoded text chunks from persistent engine until @@EOR."""
    prompt_b = prompt.encode("utf-8", errors="replace")
    system_b = system.encode("utf-8", errors="replace")
    header = f"{max_tokens} {temp_hundredths} {len(system_b)} {len(prompt_b)}\n".encode("ascii")
    deadline = time.time() + timeout_s
    with _SERVER_LOCK:
        p = _ensure_server(model_path)
        assert p.stdin is not None and p.stdout is not None
        try:
            p.stdin.write(header + system_b + prompt_b)
            p.stdin.flush()
        except Exception:
            _kill_server_locked()
            p = _ensure_server(model_path)
            assert p.stdin is not None and p.stdout is not None
            p.stdin.write(header + system_b + prompt_b)
            p.stdin.flush()
        buf = bytearray()
        sentinel = b"\n@@EOR\n"
        done = False
        try:
            while True:
                if time.time() > deadline:
                    _kill_server_locked()
                    raise subprocess.TimeoutExpired(["asm-llm-server"], timeout_s, output=buf.decode("utf-8", errors="replace"))
                try:
                    chunk = os.read(p.stdout.fileno(), 4096)
                except Exception:
                    chunk = b""
                if not chunk:
                    rc = p.poll()
                    err = b""
                    try:
                        if p.stderr:
                            err = os.read(p.stderr.fileno(), 65536) or b""
                    except Exception:
                        pass
                    _kill_server_locked()
                    raise RuntimeError((err.decode("utf-8", errors="replace") or f"server exited rc={rc}").strip())
                buf.extend(chunk)
                if sentinel in buf:
                    idx = buf.find(sentinel)
                    if idx > 0:
                        yield bytes(buf[:idx]).decode("utf-8", errors="replace")
                    done = True
                    return
                keep = len(sentinel) - 1
                if len(buf) > keep:
                    emit = bytes(buf[:-keep])
                    del buf[:-keep]
                    if emit:
                        yield emit.decode("utf-8", errors="replace")
        finally:
            if not done:
                # client/reader aborted mid-stream: stale bytes would poison next request
                _kill_server_locked()


def _server_request(model_path: str, prompt: str, system: str, max_tokens: int, temp_hundredths: int, timeout_s: int) -> str:
    return "".join(_server_request_stream(model_path, prompt, system, max_tokens, temp_hundredths, timeout_s))

def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
        return "\n".join(texts)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _tools_prompt(tools: Any, *, compact: bool = False) -> str:
    if not isinstance(tools, list) or not tools:
        return ""
    specs = []
    names = []
    for t in tools[:64]:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        names.append(name)
        desc = fn.get("description") if isinstance(fn.get("description"), str) else ""
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}}
        if compact:
            desc = desc[:60] + ("..." if len(desc) > 60 else "")
            props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
            slim_props = {}
            for k, v in list(props.items())[:8]:
                if isinstance(v, dict):
                    slim_props[k] = {"type": v.get("type", "string")}
                    if "enum" in v and isinstance(v["enum"], list):
                        slim_props[k]["enum"] = v["enum"][:8]
                else:
                    slim_props[k] = v
            orig_req = (fn.get("parameters", {}) or {}).get("required")
            params = {"type": "object", "properties": slim_props}
            if isinstance(orig_req, list):
                params["required"] = [x for x in orig_req if isinstance(x, str)][:8]
        specs.append({"name": name, "description": desc, "parameters": params})
    if not specs:
        return ""
    return (
        "\n\nTool calling is enabled.\n"
        "Available tools (JSON schema):\n"
        + json.dumps(specs, ensure_ascii=False, separators=(",", ":"))
        + "\n\nIf a tool is needed, respond with ONLY a single JSON object and no other text:\n"
        + '{"name":"<tool_name>","arguments":{...}}\n'
        + "Use an exact tool name from: " + ", ".join(names) + ".\n"
        + "If no tool is needed, respond with the normal answer text."
    )


def _messages_to_prompt(messages: Any, tools: Any = None, *, compact_tools: bool = False, system_max_chars: int = 0, max_parts: int = 0) -> tuple[str, str | None]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    system = None
    parts: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        role = m.get("role")
        if not isinstance(role, str):
            raise ValueError("message role must be a string")
        content = _content_to_text(m.get("content"))
        if role == "system":
            system = content if system is None else system + "\n\n" + content
        elif role == "user":
            parts.append(content)
        elif role == "assistant":
            tool_calls = m.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                calls = []
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    name = fn.get("name")
                    args = fn.get("arguments", "{}")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            pass
                    if isinstance(name, str) and name:
                        calls.append({"name": name, "arguments": args})
                if calls:
                    parts.append("Assistant tool call: " + json.dumps(calls[0] if len(calls) == 1 else calls, ensure_ascii=False, separators=(",", ":")))
                elif content:
                    parts.append(f"Assistant: {content}")
            else:
                parts.append(f"Assistant: {content}")
        elif role == "tool":
            name = m.get("name") if isinstance(m.get("name"), str) else "tool"
            tid = m.get("tool_call_id") if isinstance(m.get("tool_call_id"), str) else ""
            label = f"Tool result for {name}"
            if tid:
                label += f" ({tid})"
            parts.append(label + ":\n" + content)
        else:
            parts.append(f"{role}: {content}")
    if not parts:
        parts.append("Hello.")
    if max_parts > 0 and len(parts) > max_parts:
        parts = parts[-max_parts:]
    # cap individual parts (tool results / long messages can be huge)
    max_part_chars = 1500 if compact_tools else 8000
    trimmed = []
    for p in parts:
        if len(p) > max_part_chars:
            p = p[:max_part_chars] + "\n...[trimmed]..."
        trimmed.append(p)
    parts = trimmed
    if system_max_chars > 0 and system and len(system) > system_max_chars:
        keep = max(0, system_max_chars - 60)
        head = keep * 3 // 4
        tail = keep - head
        system = system[:head] + "\n...[system trimmed]...\n" + (system[-tail:] if tail > 0 else "")
    tool_txt = _tools_prompt(tools, compact=compact_tools)
    if tool_txt:
        system = (system or "") + tool_txt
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


def _repair_json(s: str) -> str:
    # common small-model glitch: stray backslash before quote like terminal\"
    t = s.replace('\\"', '"')
    # collapse repeated quotes
    while '""' in t:
        t = t.replace('""', '"')
    return t


def _extract_tool_call(text: str, tools: Any) -> dict[str, Any] | None:
    if not isinstance(tools, list) or not tools:
        return None
    names = set()
    for t in tools[:64]:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if isinstance(name, str) and name:
            names.add(name)
    s = (text or "").strip()
    if not s:
        return None
    # strip markdown fences
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    # find first JSON object
    candidates = [s]
    if "{" in s and "}" in s:
        candidates.append(s[s.find("{"):s.rfind("}") + 1])
    expanded = []
    for cand in candidates:
        expanded.append(cand)
        expanded.append(_repair_json(cand))
    for cand in expanded:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool_calls"), list) and obj["tool_calls"]:
            obj = obj["tool_calls"][0]
        if not isinstance(obj, dict):
            continue
        name = obj.get("name")
        args = obj.get("arguments")
        if not isinstance(name, str) or not name:
            continue
        if names and name not in names:
            continue
        if args is None:
            args = {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {"value": args}
        return {"name": name, "arguments": args}
    # loose regex fallback for malformed small-model JSON
    import re
    mname = re.search(r'"name"\s*:\s*"([^"\\]+)"', s)
    if mname:
        name = mname.group(1)
        if (not names) or (name in names):
            # try to capture arguments object
            margs = re.search(r'"arguments"\s*:\s*(\{.*\})', s, re.S)
            args: dict[str, Any] = {}
            if margs:
                raw = margs.group(1)
                # trim trailing junk after last }
                raw = raw[:raw.rfind("}") + 1]
                for cand in (raw, _repair_json(raw)):
                    try:
                        val = json.loads(cand)
                        if isinstance(val, dict):
                            args = val
                            break
                    except Exception:
                        pass
            return {"name": name, "arguments": args}
    return None


def _build_request(body: dict[str, Any]) -> dict[str, Any]:
    model = body.get("model") or os.environ.get("ASM_LLM_MODEL", DEFAULT_MODEL)
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a string")
    tools = body.get("tools")
    tool_choice = body.get("tool_choice")

    def _build_prompt(compact: bool, system_max_chars: int, max_parts: int) -> tuple[str, str]:
        prompt, msg_system = _messages_to_prompt(body.get("messages"), tools=tools, compact_tools=compact, system_max_chars=system_max_chars, max_parts=max_parts)
        system = msg_system or os.environ.get("ASM_LLM_SYSTEM", "You are a helpful assistant. Answer briefly and directly.")
        if isinstance(tools, list) and tools:
            if tool_choice == "required":
                system += "\nYou MUST call a tool. Respond with ONLY the JSON tool-call object."
            elif isinstance(tool_choice, dict):
                fn = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else {}
                name = fn.get("name")
                if isinstance(name, str) and name:
                    system += f"\nYou MUST call the tool named {name}. Respond with ONLY the JSON tool-call object."
        return prompt, system

    prompt_budget = _env_int("ASM_LLM_PROMPT_CHARS", 4000, 1000, 100000)
    prompt, system = _build_prompt(compact=False, system_max_chars=0, max_parts=0)
    if len(prompt) + len(system) > prompt_budget:
        prompt, system = _build_prompt(compact=True, system_max_chars=1200, max_parts=6)
    if len(prompt) + len(system) > prompt_budget:
        prompt, system = _build_prompt(compact=True, system_max_chars=400, max_parts=4)
    if len(prompt) + len(system) > prompt_budget:
        # last resort: keep user request + compact tools only
        prompt, system = _build_prompt(compact=True, system_max_chars=200, max_parts=2)
    if len(prompt) + len(system) > prompt_budget:
        # absolute last resort: drop all but last message, minimal system
        prompt, system = _build_prompt(compact=True, system_max_chars=0, max_parts=1)
        # preserve tool schema / MUST-call instruction (appended at end) when trimming
        protected = ""
        for marker in ("\nTool use:\n", "\nYou MUST call"):
            idx = system.find(marker)
            if idx != -1:
                protected = system[idx:]
                system = system[:idx]
                break
        if len(system) + len(protected) > 1500:
            room = max(0, 1500 - len(protected))
            system = ("[system trimmed]...\n" + system[-room:]) if room > 0 else "[system trimmed]\n"
        system = system + protected
        if len(prompt) > 2500:
            prompt = prompt[-2500:]
    if DEBUG:
        sys.stderr.write(f"[shim] prompt_chars={len(prompt)} system_chars={len(system)} total={len(prompt)+len(system)}\n")
    if not isinstance(system, str):
        raise ValueError("system prompt must be a string")

    max_tokens = body.get("max_tokens", body.get("max_completion_tokens", _env_int("ASM_LLM_MAX_TOKENS", 128, 1, 512)))
    try:
        max_tokens = max(1, min(int(max_tokens), 512))
    except Exception as e:
        raise ValueError(f"max_tokens must be an integer: {e}") from e
    # tool calls need room for JSON arguments
    if isinstance(tools, list) and tools and max_tokens < 128:
        max_tokens = 128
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
        "qwen35-2b": str(ROOT.parent / "models" / "qwen35-2b-q4_0-v3.max64k.asmbin"),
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
    return {
        "cmd": cmd,
        "timeout_s": timeout_s,
        "max_tokens": max_tokens,
        "model": model,
        "model_path": model_path,
        "temp_hundredths": temp_hundredths,
        "tools": tools,
        "prompt": prompt,
        "system": system,
    }


def _chat_completion(body: dict[str, Any]) -> dict[str, Any]:
    req = _build_request(body)
    t0 = time.time()
    stderr = ""
    server_used = False
    if _server_enabled():
        try:
            with _SERVER_METRICS_LOCK:
                _SERVER_METRICS.clear()
            answer = _server_request(req["model_path"], req["prompt"], req["system"], req["max_tokens"], req["temp_hundredths"], req["timeout_s"]).strip("\n")
            server_used = True
            # stderr drain thread may lag slightly behind stdout EOR
            for _ in range(20):
                with _SERVER_METRICS_LOCK:
                    after = dict(_SERVER_METRICS)
                if after.get("decode_tokens") is not None:
                    break
                time.sleep(0.05)
            else:
                with _SERVER_METRICS_LOCK:
                    after = dict(_SERVER_METRICS)
            usage = after
            stderr = ""
        except Exception:
            p = _run(req["cmd"], timeout=req["timeout_s"])
            if p.returncode != 0:
                msg = ((p.stderr or "") + "\n" + (p.stdout or "")).strip() or f"exit {p.returncode}"
                raise RuntimeError(msg)
            answer = (p.stdout or "").strip("\n")
            stderr = p.stderr or ""
            usage = _metrics(stderr)
    else:
        p = _run(req["cmd"], timeout=req["timeout_s"])
        if p.returncode != 0:
            msg = ((p.stderr or "") + "\n" + (p.stdout or "")).strip() or f"exit {p.returncode}"
            raise RuntimeError(msg)
        answer = (p.stdout or "").strip("\n")
        stderr = p.stderr or ""
        usage = _metrics(stderr)
    elapsed_ms = int((time.time() - t0) * 1000)
    completion_tokens = usage.get("decode_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    finish_reason = "stop"
    if completion_tokens is not None and completion_tokens >= req["max_tokens"]:
        finish_reason = "length"

    tool_call = _extract_tool_call(answer, req["tools"])
    if tool_call:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_asmllm_{int(t0 * 1000)}",
                    "type": "function",
                    "function": {
                        "name": tool_call["name"],
                        "arguments": json.dumps(tool_call["arguments"], ensure_ascii=False),
                    },
                }
            ],
        }
        finish_reason = "tool_calls"
    else:
        message = {"role": "assistant", "content": answer}

    return {
        "id": f"chatcmpl-asmllm-{int(t0 * 1000)}",
        "object": "chat.completion",
        "created": int(t0),
        "model": req["model"],
        "choices": [
            {
                "index": 0,
                "message": message,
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

    def _sse_chunk(self, rid: str, created: int, model: str, delta: dict[str, Any], fr: Any = None) -> bytes:
        obj = {
            "id": rid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": fr}],
        }
        return ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")

    def _send_sse(self, resp: dict[str, Any]) -> None:
        choice = resp["choices"][0]
        msg = choice["message"]
        finish_reason = choice.get("finish_reason")
        created = resp.get("created", int(time.time()))
        model = resp.get("model", "")
        rid = resp.get("id", "")

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        # role chunk
        self.wfile.write(self._sse_chunk(rid, created, model, {"role": "assistant", "content": ""}, None))
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            for i, tc in enumerate(tool_calls):
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                delta = {
                    "tool_calls": [{
                        "index": i,
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": fn.get("arguments", "{}"),
                        },
                    }]
                }
                self.wfile.write(self._sse_chunk(rid, created, model, delta, None))
        else:
            content = msg.get("content") or ""
            if content:
                self.wfile.write(self._sse_chunk(rid, created, model, {"content": content}, None))
        self.wfile.write(self._sse_chunk(rid, created, model, {}, finish_reason))
        self.wfile.write(b"data: [DONE]\n\n")
        try:
            self.wfile.flush()
        except Exception:
            pass

    def _stream_plain_text(self, body: dict[str, Any]) -> None:
        """Real token streaming for non-tool requests: pipe engine stdout as SSE deltas."""
        req = _build_request(body)
        t0 = time.time()
        rid = f"chatcmpl-asmllm-{int(t0 * 1000)}"
        created = int(t0)
        model = req["model"]
        if _server_enabled():
            it = None
            first = None
            try:
                it = iter(_server_request_stream(req["model_path"], req["prompt"], req["system"], req["max_tokens"], req["temp_hundredths"], req["timeout_s"]))
                try:
                    first = next(it)
                except StopIteration:
                    first = ""
            except Exception:
                it = None
            if it is not None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(self._sse_chunk(rid, created, model, {"role": "assistant", "content": ""}, None))
                try:
                    if first:
                        self.wfile.write(self._sse_chunk(rid, created, model, {"content": first}, None))
                        try: self.wfile.flush()
                        except Exception: pass
                    for chunk in it:
                        if chunk:
                            self.wfile.write(self._sse_chunk(rid, created, model, {"content": chunk}, None))
                            try: self.wfile.flush()
                            except Exception: break
                except Exception:
                    pass
                self.wfile.write(self._sse_chunk(rid, created, model, {}, "stop"))
                self.wfile.write(b"data: [DONE]\n\n")
                try:
                    self.wfile.flush()
                except Exception:
                    pass
                return
        p = subprocess.Popen(
            req["cmd"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        stderr_buf: list[str] = []

        def _drain_err() -> None:
            try:
                if p.stderr:
                    stderr_buf.append(p.stderr.read().decode("utf-8", errors="replace"))
            except Exception:
                pass

        err_t = threading.Thread(target=_drain_err, daemon=True)
        err_t.start()

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(self._sse_chunk(rid, created, model, {"role": "assistant", "content": ""}, None))

        emitted = 0
        timed_out = False
        dec = __import__("codecs").getincrementaldecoder("utf-8")("replace")
        try:
            assert p.stdout is not None
            while True:
                b = p.stdout.read(64)
                if not b:
                    tail = dec.decode(b"", final=True)
                    if tail:
                        emitted += len(tail)
                        self.wfile.write(self._sse_chunk(rid, created, model, {"content": tail}, None))
                    break
                text = dec.decode(b)
                if text:
                    emitted += len(text)
                    self.wfile.write(self._sse_chunk(rid, created, model, {"content": text}, None))
                    try:
                        self.wfile.flush()
                    except Exception:
                        break
            try:
                p.wait(timeout=max(1, req["timeout_s"] - int(time.time() - t0)))
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    pass
                try:
                    p.wait(timeout=2)
                except Exception:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except Exception:
                        pass
                    p.kill()
                    p.wait()
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                p.kill()
            except Exception:
                pass
            raise
        finally:
            err_t.join(timeout=2)

        stderr = "".join(stderr_buf)
        usage = _metrics(stderr)
        finish_reason = "length" if timed_out else "stop"
        completion_tokens = usage.get("decode_tokens")
        if completion_tokens is not None and completion_tokens >= req["max_tokens"]:
            finish_reason = "length"
        if p.returncode not in (0, None) and not timed_out and emitted == 0:
            err = (stderr or f"exit {p.returncode}").strip()
            self.wfile.write(self._sse_chunk(rid, created, model, {"content": f"[shim error] {err}"}, "stop"))
            self.wfile.write(b"data: [DONE]\n\n")
            try:
                self.wfile.flush()
            except Exception:
                pass
            return
        self.wfile.write(self._sse_chunk(rid, created, model, {}, finish_reason))
        self.wfile.write(b"data: [DONE]\n\n")
        try:
            self.wfile.flush()
        except Exception:
            pass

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
            ctx = _env_int("ASM_LLM_CONTEXT_LENGTH", 65536, 1, 262144)
            threads = _env_int("ASM_LLM_THREADS", 2, 1, 4)
            self._send_json(200, {
                "object": "list",
                "data": [
                    {"id": model, "object": "model", "owned_by": "local", "context_length": ctx, "threads": threads},
                    {"id": "qwen35-2b", "object": "model", "owned_by": "local", "context_length": 65536, "threads": threads},
                    {"id": "qwen35-4b", "object": "model", "owned_by": "local", "context_length": 4096, "threads": threads},
                ],
            })
            return
        if self.path in {"/health", "/healthz"}:
            ctx = _env_int("ASM_LLM_CONTEXT_LENGTH", 65536, 1, 262144)
            threads = _env_int("ASM_LLM_THREADS", 2, 1, 4)
            self._send_json(200, {"ok": True, "context_length": ctx, "threads": threads, "server_mode": _server_enabled()})
            return
        self._send_json(404, {"error": {"message": f"not found: {self.path}", "type": "not_found"}})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": f"not found: {self.path}", "type": "not_found"}})
            return
        try:
            body = self._read_json()
            stream = bool(body.get("stream"))
            tools = body.get("tools")
            # Tool-call responses need full buffered output for JSON extraction.
            # Serialize inference: one asm-llm process at a time on this Pi.
            with INFER_LOCK:
                if stream and not (isinstance(tools, list) and tools):
                    self._stream_plain_text(body)
                else:
                    resp = _chat_completion(body)
                    if stream:
                        self._send_sse(resp)
                    else:
                        self._send_json(200, resp)
        except ValueError as e:
            try:
                sys.stderr.write(f"[shim] 400 {e}\n")
            except Exception:
                pass
            self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
        except FileNotFoundError as e:
            self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
        except subprocess.TimeoutExpired:
            self._send_json(504, {"error": {"message": "asm-llm timeout", "type": "timeout"}})
        except Exception as e:
            if DEBUG:
                import traceback
                traceback.print_exc()
            self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    host = os.environ.get("ASM_LLM_HOST", "127.0.0.1")
    port = _env_int("ASM_LLM_PORT", 8091, 1, 65535)
    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"asm-llm OpenAI shim listening on http://{host}:{port}/v1", flush=True)
    print(f"  bin={os.environ.get('ASM_LLM_BIN', DEFAULT_BIN)}", flush=True)
    print(f"  model={os.environ.get('ASM_LLM_MODEL', DEFAULT_MODEL)}", flush=True)
    if os.environ.get("ASM_LLM_WARMUP", "0") == "1":
        def _warm() -> None:
            for pth in (os.environ.get("ASM_LLM_BIN", DEFAULT_BIN), os.environ.get("ASM_LLM_MODEL", DEFAULT_MODEL)):
                try:
                    fd = os.open(pth, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
                    finally:
                        os.close(fd)
                    if DEBUG:
                        sys.stderr.write(f"[shim] warmup hinted: {pth}\n")
                except Exception as e:
                    if DEBUG:
                        sys.stderr.write(f"[shim] warmup skip {pth}: {e}\n")
        threading.Thread(target=_warm, daemon=True, name="asmllm-warmup").start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
