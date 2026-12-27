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
    both = out + err
    if rc != 0: fail('basic rc', rc)
    if '[stats]' not in both.lower() or 'tokens' not in both.lower():
        fail('basic stats', (out[-200:], err[-200:]))
    if 'decode_tokens:' not in both.lower():
        fail('basic no decode', (out[-200:], err[-200:]))
    ok('basic')

    # /reset then another turn (must generate before and after reset)
    rc, out, err = run('/stats\n/reset\n/stats\nhello\n/exit\n')
    both = out + err
    if rc != 0: fail('reset rc', (rc, err[-200:]))
    if '[reset]' not in both.lower():
        fail('reset marker', (out[-200:], err[-200:]))
    if both.lower().count('decode_tokens:') < 2:
        fail('reset missing post-reset decode', (out[-200:], err[-200:]))
    import re
    pts = [int(x) for x in re.findall(r'PROMPT_TOKENS:(\d+)', both)]
    if len(pts) < 2:
        fail('reset missing prompt tokens', (out[-200:], err[-200:]))
    if pts[1] > pts[0] + 40:
        fail('reset not fresh', (pts, out[-200:], err[-200:]))
    stats = re.findall(r'\[stats\]\s+tokens=(\d+)\s+pos=(\d+)', both)
    if len(stats) < 2:
        fail('reset missing pos stats', (out[-300:], err[-200:]))
    tok1, pos1 = map(int, stats[0])
    tok2, pos2 = map(int, stats[1])
    if pos1 != tok1 - 1:
        fail('pre-reset pos invariant', (stats[:2],))
    if pos2 >= pos1:
        fail('reset pos not rewound', (stats[:2],))
    if pos2 != tok2:
        fail('reset pos != tokens', (stats[:2],))
    if 'error:' in both.lower() or 'context full' in both.lower():
        fail('reset error', (out[-200:], err[-200:]))
    ok('reset')

    # EOF exits cleanly
    rc, out, err = run('')
    both = out + err
    if rc != 0: fail('eof rc', rc)
    if 'decode_tokens:' not in both.lower():
        fail('eof no decode', (out[-200:], err[-200:]))
    if 'error:' in both.lower(): fail('eof error', (out[-200:], err[-200:]))
    ok('eof')

    print('ok 3 cases')

if __name__ == '__main__':
    main()
