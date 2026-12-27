#!/usr/bin/env python3
import json, os, stat, subprocess, tempfile, textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASK = ROOT / "scripts" / "ask_lfm3.sh"
MCP = ROOT / "scripts" / "lfm3_mcp_server.py"


def run(cmd, *, input=None, env=None, timeout=30):
    p = subprocess.run(cmd, input=input, text=True, capture_output=True, env=env, timeout=timeout)
    return p


def assert_eq(a, b, msg):
    if a != b:
        raise SystemExit(f"{msg}: {a!r} != {b!r}")


def main():
    # wrapper --help
    p = run([str(ASK), "--help"])
    assert_eq(p.returncode, 0, "help rc")
    assert "usage: ask_lfm3.sh" in p.stderr
    assert p.stdout == ""

    # missing prompt
    p = run([str(ASK)])
    assert_eq(p.returncode, 2, "missing prompt rc")
    assert "prompt required" in p.stderr

    # missing option value
    p = run([str(ASK), "--prompt"])
    assert_eq(p.returncode, 2, "missing opt rc")
    assert "requires a value" in p.stderr

    # missing binary/model
    p = run([str(ASK), "--bin", "/nope/bin", "--model", "/nope/model", "hi"])
    assert_eq(p.returncode, 1, "missing bin rc")
    assert "binary not found" in p.stderr
    p = run([str(ASK), "--bin", "/bin/sh", "--model", "/nope/model", "hi"])
    assert_eq(p.returncode, 1, "missing model rc")
    assert "model not found" in p.stderr

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fake_bin = td / "fake-llm"
        fake_model = td / "model.asmbin"
        fake_model.write_text("x")
        # Fake asm-llm: prints answer to stdout, metrics to stderr.
        fake_bin.write_text(textwrap.dedent("""\
            #!/usr/bin/env bash
            set -euo pipefail
            prompt=""
            while [ $# -gt 0 ]; do
              case "$1" in
                -p) prompt="$2"; shift 2 ;;
                -m|-t|-n|--temp|--top-k|--seed|--repeat-penalty|--system|--max-think-tokens) shift 2 ;;
                --raw|--chat|--think|--no-think|--print-tokens) shift ;;
                --tokens) shift 2 ;;
                *) shift ;;
              esac
            done
            echo "ANSWER:${prompt}"
            echo "PREFILL_MS:1 DECODE_MS:2 DECODE_TOKENS:3 PROMPT_TOKENS:4" >&2
        """))
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

        # wrapper captures answer, hides metrics by default
        p = run([str(ASK), "--bin", str(fake_bin), "--model", str(fake_model), "--prompt", "hello"])
        assert_eq(p.returncode, 0, "fake rc")
        assert_eq(p.stdout, "ANSWER:hello\n", "fake stdout")
        assert_eq(p.stderr, "", "fake stderr hidden")

        # wrapper shows metrics when asked
        p = run([str(ASK), "--bin", str(fake_bin), "--model", str(fake_model), "--metrics", "--prompt", "hello"])
        assert_eq(p.returncode, 0, "fake metrics rc")
        assert_eq(p.stdout, "ANSWER:hello\n", "fake metrics stdout")
        assert "PREFILL_MS:1" in p.stderr

        # stdin + prompt composition
        p = run([str(ASK), "--bin", str(fake_bin), "--model", str(fake_model), "--stdin", "--prompt", "TASK"],
                input="CODE\n")
        assert_eq(p.returncode, 0, "stdin rc")
        assert p.stdout.startswith("ANSWER:TASK\n\nCODE"), p.stdout

        # MCP server protocol + tool call using fake wrapper
        fake_ask = td / "fake-ask.sh"
        fake_ask.write_text(textwrap.dedent("""\
            #!/usr/bin/env bash
            set -euo pipefail
            prompt=""; metrics=0
            while [ $# -gt 0 ]; do
              case "$1" in
                --prompt) prompt="$2"; shift 2 ;;
                --metrics) metrics=1; shift ;;
                -n|-t|--temp|--system|--model|--bin) shift 2 ;;
                --stdin|--chat|--raw|--think) shift ;;
                *) shift ;;
              esac
            done
            echo "OK:${prompt}"
            if [ "$metrics" = "1" ]; then echo "PREFILL_MS:9 DECODE_MS:8 DECODE_TOKENS:7 PROMPT_TOKENS:6" >&2; fi
        """))
        fake_ask.chmod(fake_ask.stat().st_mode | stat.S_IXUSR)
        env = os.environ.copy()
        env["LFM3_ASK_SCRIPT"] = str(fake_ask)
        reqs = "\n".join([
            json.dumps({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}),
            json.dumps({"jsonrpc":"2.0","method":"notifications/initialized","params":{}}),
            json.dumps({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
            json.dumps({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ask_lfm3","arguments":{"prompt":"hi","metrics":True}}}),
            json.dumps({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"ask_lfm3","arguments":{}}}),
        ]) + "\n"
        p = run(["python3", str(MCP)], input=reqs, env=env)
        assert_eq(p.returncode, 0, "mcp rc")
        msgs = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
        assert msgs[0]["id"] == 1 and msgs[0]["result"]["serverInfo"]["name"] == "lfm3-local"
        tools = msgs[1]["result"]["tools"]
        assert_eq(tools[0]["name"], "ask_lfm3", "tool name")
        text = msgs[2]["result"]["content"][0]["text"]
        assert "OK:hi" in text and "PREFILL_MS:9" in text
        err = msgs[3]["result"]
        assert err["isError"] is True and "prompt required" in err["content"][0]["text"]

        # clamping: threads/max_tokens/temp clamped
        fake_ask2 = td / "fake-ask2.sh"
        fake_ask2.write_text('#!/usr/bin/env bash\nfor a in "$@"; do printf "[%s]\\n" "$a"; done\n')
        fake_ask2.chmod(fake_ask2.stat().st_mode | stat.S_IXUSR)
        env2 = os.environ.copy(); env2["LFM3_ASK_SCRIPT"] = str(fake_ask2)
        reqs2 = json.dumps({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"ask_lfm3","arguments":{"prompt":"hi","max_tokens":99999,"threads":99,"temp":999}}}) + "\n"
        p = run(["python3", str(MCP)], input=reqs2, env=env2)
        assert_eq(p.returncode, 0, "clamp rc")
        msg = json.loads(p.stdout.strip())
        text = msg["result"]["content"][0]["text"]
        assert "[-n]\n[512]" in text
        assert "[-t]\n[4]" in text
        assert "[--temp]\n[200]" in text

        # malformed args should return tool error, not crash server
        bad = "\n".join([
            json.dumps({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"ask_lfm3","arguments":{"prompt":"hi","max_tokens":"nope"}}}),
            json.dumps({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"ask_lfm3","arguments":"bad"}}),
            json.dumps({"jsonrpc":"2.0","id":8,"method":"ping","params":{}}),
        ]) + "\n"
        p = run(["python3", str(MCP)], input=bad, env=env2)
        assert_eq(p.returncode, 0, "bad args rc")
        msgs = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]
        assert msgs[0]["result"]["isError"] is True
        assert "bad numeric argument" in msgs[0]["result"]["content"][0]["text"]
        assert msgs[1]["result"]["isError"] is True
        assert msgs[2]["result"] == {}

    print("ok")


if __name__ == "__main__":
    main()
