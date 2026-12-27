#!/usr/bin/env python3
"""Minimal MCP stdio server exposing the local asm-llm LFM3 as a tool.

Purpose: let omp sessions call the local LFM3 runtime as a delegate/submodel
for real-work smoke tests and debugging. Not a general agent model.
"""
from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASK = ROOT / "scripts" / "ask_lfm3.sh"
DEFAULT_MODEL = str(ROOT.parent / "models" / "lfm3-1.7b-qad-q4_0.max64k.asmbin")
DEFAULT_BIN = str(ROOT / "01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm")

TOOLS = [{
    "name": "ask_lfm3",
    "description": (
        "Run a prompt through the local LFM3-1.7B asm-llm runtime on this Pi. "
        "Use for runtime smoke tests, short summaries/extractions/classification, "
        "and debugging local inference. Not for agentic tool-use; small model, slow. "
        "Defaults: nice -n 10, -t 2, temp 0, no-think, max 128 tokens."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Prompt text"},
            "max_tokens": {"type": "integer", "description": "Max generated tokens (default 128)", "default": 128},
            "threads": {"type": "integer", "description": "CPU threads, 1-4 (default 2)", "default": 2},
            "temp": {"type": "number", "description": "Temperature (default 0)", "default": 0},
            "system": {"type": "string", "description": "System prompt"},
            "metrics": {"type": "boolean", "description": "Include PREFILL/DECODE metrics in result", "default": False},
        },
        "required": ["prompt"],
    },
}]


def send(msg: dict) -> None:
    body = json.dumps(msg, separators=(",", ":"))
    # Use newline-delimited JSON (widely supported). Content-Length also accepted on input.
    sys.stdout.write(body + "\n")
    sys.stdout.flush()


def resp(req_id, result):
    send({"jsonrpc": "2.0", "id": req_id, "result": result})


def err(req_id, code, message):
    send({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


def tool_call(args: dict) -> dict:
    prompt = args.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return {"content": [{"type": "text", "text": "ask_lfm3: prompt required"}], "isError": True}
    max_tokens = int(args.get("max_tokens", 128))
    threads = int(args.get("threads", 2))
    temp = float(args.get("temp", 0))
    temp_s = str(int(temp)) if temp == int(temp) else str(temp)
    system = args.get("system")
    show_metrics = bool(args.get("metrics", False))
    if not ASK.exists():
        return {"content": [{"type": "text", "text": f"ask_lfm3: wrapper missing: {ASK}"}], "isError": True}
    cmd = [str(ASK), "-n", str(max_tokens), "-t", str(threads), "--temp", temp_s]
    if show_metrics:
        cmd.append("--metrics")
    if isinstance(system, str) and system:
        cmd.extend(["--system", system])
    cmd.extend(["--prompt", prompt])
    env = os.environ.copy()
    env.setdefault("LFM3_MODEL", DEFAULT_MODEL)
    env.setdefault("LFM3_BIN", DEFAULT_BIN)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=max(60, max_tokens * 2))
    except subprocess.TimeoutExpired:
        return {"content": [{"type": "text", "text": "ask_lfm3: timeout"}], "isError": True}
    if p.returncode != 0:
        msg = (p.stderr or p.stdout or f"exit {p.returncode}").strip()
        return {"content": [{"type": "text", "text": f"ask_lfm3 error: {msg}"}], "isError": True}
    answer = p.stdout.rstrip("\n")
    metrics = ""
    for line in (p.stderr or "").splitlines():
        if line.startswith("PREFILL_MS:"):
            metrics = line.strip()
    text = answer.rstrip("\n")
    if show_metrics and metrics:
        text = f"{text}\n[{metrics}]"
    return {"content": [{"type": "text", "text": text}]}


def handle(msg: dict) -> None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        resp(req_id, {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "lfm3-local", "version": "0.1.0"},
        })
        return
    if method == "notifications/initialized":
        return
    if method == "tools/list":
        resp(req_id, {"tools": TOOLS})
        return
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name != "ask_lfm3":
            err(req_id, -32601, f"unknown tool: {name}")
            return
        resp(req_id, tool_call(args))
        return
    if method == "ping":
        resp(req_id, {})
        return
    if method == "resources/list":
        resp(req_id, {"resources": []})
        return
    if method == "resources/templates/list":
        resp(req_id, {"resourceTemplates": []})
        return
    if method == "prompts/list":
        resp(req_id, {"prompts": []})
        return
    if req_id is not None:
        err(req_id, -32601, f"method not found: {method}")


def _read_messages():
    buf = sys.stdin.buffer
    while True:
        line = buf.readline()
        if not line:
            return
        # Content-Length framed?
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1].strip())
            # consume headers until blank line
            while True:
                h = buf.readline()
                if not h or h in (b"\r\n", b"\n"):
                    break
            body = buf.read(length)
            if not body:
                return
            yield json.loads(body.decode("utf-8"))
            continue
        # newline-delimited JSON
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line.decode("utf-8"))
        except Exception:
            continue


def main() -> None:
    for msg in _read_messages():
        if isinstance(msg, dict):
            handle(msg)

if __name__ == "__main__":
    main()
