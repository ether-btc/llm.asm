#!/usr/bin/env python3
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMD = sys.argv[1:] or [os.path.join(ROOT, '01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm')]
MODEL = os.environ.get('QWEN35_MODEL') or os.path.join(ROOT, '../models/qwen35-2b-q4_0-v3.max64k.asmbin')
GOLDEN = os.path.join(ROOT, 'scripts/qwen35/golden_2b.json')

PROMPT_TOKENS = "248045,846,198,44240,15131,303,220,20,4105,13,248046,198,248045,74455,198,248068,271,248069,271"
EXPECTED_PREFIX = [9419, 1017, 0]

CASES = [
    dict(name='golden_prefix', args=['--tokens', PROMPT_TOKENS, '--print-tokens', '-n', '8', '-t', '2'],
         expect_prefix='GEN_TOKENS:9419,1017,0'),
    dict(name='hello_prompt', args=['-p', 'Say hello in one sentence.', '--no-think', '-n', '16', '-t', '2'],
         contains_any=['Hello', 'hello', 'Hi', 'hi']),
]


def run(args, timeout=180):
    r = subprocess.run(CMD + ['-m', MODEL] + args, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode, r.stdout.decode('utf-8', errors='ignore')


def main():
    assert os.path.exists(CMD[-1]), CMD
    assert os.path.exists(MODEL), MODEL
    if os.path.exists(GOLDEN):
        g = json.load(open(GOLDEN))
        assert g['prompt_token_ids'] == [int(x) for x in PROMPT_TOKENS.split(',')], 'golden prompt changed'
        assert g['generated_token_ids'][:3] == EXPECTED_PREFIX, 'golden expected prefix changed'
    for c in CASES:
        rc, out = run(c['args'])
        assert rc == 0, (c['name'], rc, out[-300:])
        if 'expect_prefix' in c:
            assert c['expect_prefix'] in out, (c['name'], out[-300:])
        if 'contains_any' in c:
            assert any(s in out for s in c['contains_any']), (c['name'], out[-300:])
        print('ok', c['name'])
    print('ok', len(CASES), 'cases')


if __name__ == '__main__':
    main()
