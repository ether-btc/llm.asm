#!/usr/bin/env python3
import argparse, json, os, subprocess, sys, time, statistics, math

def run_once(bin_path, model, prompt_tokens, n_gen, threads, token_offset=0):
    # prompt as comma-separated token ids: token_offset+1 .. token_offset+prompt_tokens.
    # Distinct and in-vocab for Qwen3.5 (vocab 151936). The original 1..N modulo-1000
    # sequence made the model emit EOS after 7 decode tokens at prompt_tokens=512, which
    # silently produced an invalid decode rate; --token-offset moves the window so the
    # documented command reproduces a full-length decode.
    ids = ','.join(str(token_offset + i + 1) for i in range(prompt_tokens))
    cmd = [bin_path, '-m', model, '-t', str(threads), '--tokens', ids, '--print-tokens', '-n', str(n_gen)]
    t0 = time.monotonic()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    wall = time.monotonic() - t0
    if p.returncode != 0:
        return {'ok': False, 'rc': p.returncode, 'wall_s': wall, 'stderr': p.stderr[-2000:], 'stdout': p.stdout[-500:], 'cmd': cmd[:6]}
    # parse PREFILL_MS:... DECODE_MS:... DECODE_TOKENS:... PROMPT_TOKENS:...
    m = {}
    for line in p.stderr.splitlines():
        line = line.strip()
        for key in ('PREFILL_MS', 'DECODE_MS', 'DECODE_TOKENS', 'PROMPT_TOKENS'):
            if key+':' in line:
                for part in line.replace('\n',' ').split():
                    if ':' in part:
                        k,v = part.split(':',1)
                        if k in ('PREFILL_MS','DECODE_MS','DECODE_TOKENS','PROMPT_TOKENS'):
                            try: m[k] = int(v)
                            except: pass
    prefill_ms = m.get('PREFILL_MS')
    decode_ms = m.get('DECODE_MS')
    decode_tok = m.get('DECODE_TOKENS')
    prompt_tok = m.get('PROMPT_TOKENS')
    pp_tps = (prompt_tok / (prefill_ms/1000.0)) if prefill_ms and prompt_tok else None
    tg_tps = (decode_tok / (decode_ms/1000.0)) if decode_ms and decode_tok else None
    # Fail-closed on a truncated decode: an early EOS makes the decode rate invalid even
    # though the process exited 0. Such a run is marked and excluded from the statistics.
    truncated = bool(decode_tok is not None and decode_tok < n_gen)
    return {
        'ok': True, 'wall_s': wall,
        'prompt_tokens': prompt_tok, 'prefill_ms': prefill_ms, 'pp_tok_s': pp_tps,
        'decode_tokens': decode_tok, 'decode_ms': decode_ms, 'tg_tok_s': tg_tps,
        'decode_truncated': truncated,
        'gen_tokens_line': [l for l in p.stdout.splitlines() if l.startswith('GEN_TOKENS:')][-1] if any(l.startswith('GEN_TOKENS:') for l in p.stdout.splitlines()) else None,
    }

def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals: return None
    return {
        'n': len(vals),
        'mean': statistics.mean(vals),
        'median': statistics.median(vals),
        'min': min(vals),
        'max': max(vals),
        'stdev': statistics.stdev(vals) if len(vals) > 1 else 0.0,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--prompt-tokens', type=int, nargs='+', default=[128,512,1024])
    ap.add_argument('--n-gen', type=int, default=128)
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--token-offset', type=int, default=10000,
                    help='base token id for the synthetic prompt (default 10000; the '
                         'original 1..N sequence caused an early EOS at 512 tokens)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    results = []
    # warmup
    for i in range(args.warmup):
        r = run_once(args.bin, args.model, 32, 8, args.threads, args.token_offset)
        results.append({'kind':'warmup','i':i, **r})
        print(json.dumps(results[-1]), flush=True)

    for pt in args.prompt_tokens:
        for i in range(args.repeats):
            r = run_once(args.bin, args.model, pt, args.n_gen, args.threads, args.token_offset)
            row = {'kind':'measure','prompt_tokens_target':pt,'i':i, **r}
            results.append(row)
            print(json.dumps(row), flush=True)

    # summary: only untruncated decodes count towards the decode statistics
    summary = {}
    for pt in args.prompt_tokens:
        rows = [r for r in results if r.get('kind')=='measure' and r.get('prompt_tokens_target')==pt and r.get('ok')]
        trunc = [r for r in rows if r.get('decode_truncated')]
        valid = [r for r in rows if not r.get('decode_truncated')]
        summary[str(pt)] = {
            'prompt_tokens_target': pt,
            'runs': len(rows),
            'runs_with_truncated_decode': len(trunc),
            'pp_tok_s': stats([r['pp_tok_s'] for r in valid]),
            'tg_tok_s': stats([r['tg_tok_s'] for r in valid]),
            'prefill_ms': stats([r['prefill_ms'] for r in valid]),
            'decode_ms': stats([r['decode_ms'] for r in valid]),
            'wall_s': stats([r['wall_s'] for r in valid]),
        }
    out = {'meta': vars(args), 'summary': summary, 'results': results}
    with open(args.out, 'w') as f: json.dump(out, f, indent=2)
    print('WROTE', args.out)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
