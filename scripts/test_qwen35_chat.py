#!/usr/bin/env python3
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMD = sys.argv[1:] or [os.path.join(ROOT, '01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm')]
MODEL = os.environ.get('QWEN35_MODEL') or os.path.join(ROOT, '../models/qwen35-2b-q4_0-v3.max64k.asmbin')

def run(inp, extra=()):
    cmd = CMD + ['-m', MODEL, '--chat', '-p', 'Say hi.', '-n', '16', '-t', '2', '--no-think', *extra]
    p = subprocess.run(cmd, input=inp.encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    return p.returncode, p.stdout.decode(errors='ignore'), p.stderr.decode(errors='ignore')

def fail(name, msg):
    print(f'FAIL {name}: {msg}')
    sys.exit(1)

def ok(name):
    print(f'ok {name}')

def main():
    if not os.path.exists(CMD[-1]): fail('bin', CMD)
    if not os.path.exists(MODEL): fail('model', MODEL)

    rc, out, err = run('/stats\n/exit\n')
    both = out + err
    if rc != 0: fail('basic rc', (rc, err[-200:]))
    if '[stats]' not in both.lower() or 'tokens' not in both.lower():
        fail('basic stats', (out[-200:], err[-200:]))
    if 'decode_tokens:' not in both.lower():
        fail('basic no decode', (out[-200:], err[-200:]))
    ok('basic')

    rc, out, err = run('/stats\n/reset\n/stats\nhello\n/exit\n')
    both = out + err
    if rc != 0: fail('reset rc', (rc, err[-200:]))
    if '[reset]' not in both.lower():
        fail('reset marker', (out[-200:], err[-200:]))
    if both.lower().count('decode_tokens:') < 2:
        fail('reset no second decode', (out[-200:], err[-200:]))
    ok('reset')
    print('ok 2 cases')

if __name__ == '__main__':
    main()
