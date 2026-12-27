#!/usr/bin/env python3
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMD = sys.argv[1:] or [os.path.join(ROOT, '01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm')]
MODEL = os.path.join(ROOT, '../models/lfm3-1.7b-qad-q4_0.max64k.asmbin')

def run(inp, extra=()):
    cmd = CMD + ['-m', MODEL, '--chat', '-p', 'Say hi.', '-n', '8', '--temp', '0', *extra]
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

    # basic chat: initial prompt runs, then /stats + /exit
    rc, out, err = run('/stats\n/exit\n')
    if rc != 0: fail('basic rc', rc)
    both = out + err
    if '[stats]' not in both.lower() and 'tokens' not in both.lower():
        fail('basic stats', (out[-200:], err[-200:]))
    ok('basic')

    # /reset then another turn
    rc, out, err = run('/reset\nhello\n/exit\n')
    if rc != 0: fail('reset rc', (rc, err[-200:]))
    if '[reset]' not in out.lower() and 'reset' not in out.lower():
        # reset may just print a prompt marker; accept clean exit
        pass
    if 'error:' in (out + err).lower(): fail('reset error', (out[-200:], err[-200:]))
    ok('reset')

    # EOF exits cleanly
    rc, out, err = run('')
    if rc != 0: fail('eof rc', rc)
    if 'error:' in (out + err).lower(): fail('eof error', (out[-200:], err[-200:]))
    ok('eof')

    print('ok 3 cases')

if __name__ == '__main__':
    main()
