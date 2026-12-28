#!/usr/bin/env python3
import json, os, socket, subprocess, sys, tempfile, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM = os.path.join(ROOT, 'scripts/openai_compat_shim.py')


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


def http_json(method, url, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header('Content-Type', 'application/json')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode())


def wait_health(url, proc, deadline=10):
    end = time.time() + deadline
    while time.time() < end:
        if proc.poll() is not None:
            out = (proc.stdout.read() or b'') + (proc.stderr.read() or b'')
            raise SystemExit('shim exited early: ' + out.decode(errors='ignore')[-500:])
        try:
            status, obj = http_json('GET', url + '/health')
            if status == 200 and obj.get('ok'):
                return obj
        except Exception:
            time.sleep(0.1)
    raise SystemExit('health timeout')


def main():
    port = free_port()
    with tempfile.TemporaryDirectory() as td:
        fake_bin = os.path.join(td, 'asm-llm')
        fake_model = os.path.join(td, 'model.asmbin')
        with open(fake_model, 'wb') as f: f.write(b'fake')
        with open(fake_bin, 'w') as f:
            f.write(r'''#!/usr/bin/env python3
import sys, os
args = sys.argv[1:]
prompt = ''
sysmsg = ''
i = 0
while i < len(args):
    if args[i] == '-p' and i+1 < len(args): prompt = args[i+1]; i+=2; continue
    if args[i] == '--system' and i+1 < len(args): sysmsg = args[i+1]; i+=2; continue
    i += 1
# tool-call mode if prompt asks for TOOL_DEMO
if 'TOOL_DEMO' in prompt:
    print('{"name":"terminal","arguments":{"command":"echo HERMES_TOOL_OK"}}')
else:
    print('Hello from fake shim.')
print('PREFILL_MS:1 DECODE_MS:2 DECODE_TOKENS:3 PROMPT_TOKENS:4', file=sys.stderr)
''')
        os.chmod(fake_bin, 0o755)

        env = os.environ.copy()
        env.update({
            'ASM_LLM_BIN': fake_bin,
            'ASM_LLM_MODEL': fake_model,
            'ASM_LLM_PORT': str(port),
            'ASM_LLM_HOST': '127.0.0.1',
            'ASM_LLM_TIMEOUT': '30',
        })
        proc = subprocess.Popen([sys.executable, SHIM], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        base = f'http://127.0.0.1:{port}'
        try:
            wait_health(base, proc)
            print('ok health')

            status, obj = http_json('GET', base + '/v1/models')
            assert status == 200 and obj['data'], obj
            print('ok models')

            status, obj = http_json('POST', base + '/v1/chat/completions', {
                'model': fake_model,
                'messages': [{'role': 'user', 'content': 'Say hi'}],
                'max_tokens': 8,
            }, timeout=30)
            msg = obj['choices'][0]['message']
            assert msg['role'] == 'assistant'
            assert 'Hello' in (msg.get('content') or '')
            print('ok completion')

            status, obj = http_json('POST', base + '/v1/chat/completions', {
                'model': fake_model,
                'messages': [{'role': 'user', 'content': 'TOOL_DEMO'}],
                'tools': [{'type':'function','function':{'name':'terminal','description':'run','parameters':{'type':'object','properties':{'command':{'type':'string'}},'required':['command']}}}],
                'max_tokens': 64,
            }, timeout=30)
            msg = obj['choices'][0]['message']
            tcs = msg.get('tool_calls') or []
            assert tcs and tcs[0]['function']['name'] == 'terminal'
            args = json.loads(tcs[0]['function']['arguments'])
            assert 'HERMES_TOOL_OK' in args.get('command','')
            print('ok tool_call')

            # streaming plain text
            data = json.dumps({'model': fake_model, 'messages': [{'role':'user','content':'Say hi'}], 'stream': True, 'max_tokens': 8}).encode()
            req = urllib.request.Request(base + '/v1/chat/completions', data=data, method='POST')
            req.add_header('Content-Type', 'application/json')
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read().decode()
            lines = [l for l in body.splitlines() if l.startswith('data: ')]
            assert any(l == 'data: [DONE]' for l in lines), lines
            content = ''
            for l in lines:
                if l == 'data: [DONE]': continue
                obj = json.loads(l[6:])
                delta = obj['choices'][0]['delta']
                if 'content' in delta and delta['content']:
                    content += delta['content']
            assert 'Hello' in content, content
            print('ok stream')

            # streaming with tools falls back to buffered SSE (tool JSON must be parsed)
            data = json.dumps({'model': fake_model, 'messages': [{'role':'user','content':'TOOL_DEMO'}], 'stream': True, 'max_tokens': 64, 'tools': [{'type':'function','function':{'name':'terminal','description':'run','parameters':{'type':'object','properties':{'command':{'type':'string'}},'required':['command']}}}]}).encode()
            req = urllib.request.Request(base + '/v1/chat/completions', data=data, method='POST')
            req.add_header('Content-Type', 'application/json')
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read().decode()
            lines = [l for l in body.splitlines() if l.startswith('data: ')]
            assert any(l == 'data: [DONE]' for l in lines), lines
            saw_tool = False
            for l in lines:
                if l == 'data: [DONE]': continue
                obj = json.loads(l[6:])
                for tc in (obj['choices'][0]['delta'].get('tool_calls') or []):
                    if tc.get('function',{}).get('name') == 'terminal':
                        saw_tool = True
            assert saw_tool, body
            print('ok stream_tool')
            print('ok 6 cases')
        finally:
            proc.terminate()
            try: proc.wait(timeout=3)
            except Exception: proc.kill()

if __name__ == '__main__':
    main()
