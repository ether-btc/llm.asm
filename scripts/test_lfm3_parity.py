#!/usr/bin/env python3
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMD = sys.argv[1:] or [os.path.join(ROOT, '01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm')]
MODEL = os.path.join(ROOT, '../models/lfm3-1.7b-qad-q4_0.max64k.asmbin')

# Bounded greedy cases. "Hello" token sequence is the llama.cpp-verified reference
# (docs/PLAN_LFM3.md: asm == llama.cpp for Hello, 8 tokens).
CASES = [
    dict(name='hello_tokens', args=['--tokens', '35808', '--print-tokens', '-n', '8'],
         expect='GEN_TOKENS:20,358,998,1171,310,1341,836,278'),
    # Baseline from the proven 2+2 prefill: four-token blocks and all tails.
    *[dict(name=f'prefill_{len(ids.split(","))}',
           args=['--tokens', ids, '--print-tokens', '-n', '8'],
           expect='GEN_TOKENS:' + expected)
      for ids, expected in [
          ('35808,20,358,998', '1171,310,1341,836,278,9999,20928,296'),
          ('35808,20,358,998,1171', '310,1341,836,278,9999,20928,296,278'),
          ('35808,20,358,998,1171,310', '1341,836,278,9999,20928,296,278,2352'),
          ('35808,20,358,998,1171,310,1341', '836,278,9999,20928,296,278,2352,302'),
          ('35808,20,358,998,1171,310,1341,836', '278,9999,20928,296,278,2352,302,6572'),
      ]],
    # Exercises sliding-window wrap (pos >= 256, cap 257 for NEAR layers).
    dict(name='sliding_window_260',
         args=['--tokens', ','.join(['20'] * 260), '--print-tokens', '-n', '4'],
         expect='GEN_TOKENS:20,37,20,37'),
    dict(name='hello_prompt', args=['-p', 'Hello', '-n', '8', '--temp', '0'],
         contains='Hello'),
    dict(name='math_prompt', args=['-p', 'What is 2+2?', '-n', '8', '--temp', '0'],
         contains='4'),
    dict(name='capital_prompt', args=['-p', 'The capital of France is', '-n', '8', '--temp', '0'],
         contains='Paris'),
]

def run(args, timeout=120):
    r = subprocess.run(CMD + ['-m', MODEL] + args, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode, r.stdout.decode('utf-8', errors='ignore')

def main():
    assert os.path.exists(CMD[-1]), CMD
    assert os.path.exists(MODEL), MODEL
    for c in CASES:
        rc, out = run(c['args'])
        assert rc == 0, (c['name'], rc, out[-200:])
        if 'expect' in c:
            assert c['expect'] in out, (c['name'], out[-200:])
        if 'contains' in c:
            assert c['contains'] in out, (c['name'], out[-200:])
        print('ok', c['name'])
    print('ok', len(CASES), 'cases')

if __name__ == '__main__':
    main()
