#!/usr/bin/env python3
import os, random, struct, subprocess, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, '01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm')
GOOD = os.path.join(ROOT, '../models/lfm3-1.7b-qad-q4_0.max64k.asmbin')

def run(model, timeout=20):
    r = subprocess.run([BIN, '-m', model, '--tokens', '1', '-n', '1', '--print-tokens'],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode, r.stdout

def read_hdr():
    with open(GOOD, 'rb') as f:
        return bytearray(f.read(256))

def read_prefix(n=4 * 1024 * 1024):
    with open(GOOD, 'rb') as f:
        return bytearray(f.read(n))

def tmp(name):
    return os.path.join(tempfile.gettempdir(), name)

def write_bytes(name, b):
    p = tmp(name)
    with open(p, 'wb') as f: f.write(b)
    return p

def expect_bad(name, b, timeout=20):
    p = write_bytes(name, b)
    rc, out = run(p, timeout=timeout)
    assert rc != 0, (name, rc, out[:200])
    assert b'GEN_TOKENS:' not in out, (name, out[:200])

def mutate_header_fields():
    cases = []
    def add(name, off, fmt, val):
        b = read_hdr(); struct.pack_into(fmt, b, off, val); cases.append((name, b + b'\0' * 4096))
    add('bad_magic', 0, '<I', 0)
    add('bad_version', 4, '<I', 999)
    add('bad_dim0', 8, '<I', 0)
    add('bad_hidden0', 12, '<I', 0)
    add('bad_layers0', 16, '<I', 0)
    add('bad_layers_big', 16, '<I', 9999)
    add('bad_heads0', 20, '<I', 0)
    add('bad_kv_heads0', 24, '<I', 0)
    add('bad_kv_gt_heads', 24, '<I', 99)
    add('bad_headdim0', 28, '<I', 0)
    add('bad_headdim_odd', 28, '<I', 65)
    add('bad_vocab0', 32, '<I', 0)
    add('bad_maxseq0', 36, '<I', 0)
    for name, off in [('tok',0x40),('embed',0x48),('layers',0x50),('norm',0x58),('rot',0x60)]:
        add(f'bad_{name}_off_huge', off, '<Q', 0xFFFFFFFF)
        add(f'bad_{name}_off_unaligned', off, '<Q', 3)
    add('bad_filesz_huge', 0x18, '<Q', 0xFFFFFFFFFFFFFFFF)
    add('bad_filesz_small', 0x18, '<Q', 64)
    # truncated
    cases.append(('trunc_hdr', read_hdr()))
    return cases

def mutate_prefix_bytes(prefix):
    rnd = random.Random(0xC0DE)
    cases = []
    # flip single bytes in header/early metadata
    for i in range(40):
        b = bytearray(prefix)
        off = rnd.randrange(0, min(len(b), 8192))
        b[off] ^= 1 << rnd.randrange(0, 8)
        cases.append((f'flip_{i}_{off}', b))
    # randomize a few u32/u64 fields in header
    for i in range(20):
        b = bytearray(prefix)
        off = rnd.randrange(0, 256 - 8)
        b[off:off+8] = os.urandom(8)
        cases.append((f'randhdr_{i}_{off}', b))
    # truncate at interesting boundaries
    for n in [0, 1, 64, 255, 256, 1024, 4096, 65536]:
        if n <= len(prefix): cases.append((f'trunc_{n}', bytearray(prefix[:n])))
    return cases

def main():
    assert os.path.exists(BIN), BIN
    assert os.path.exists(GOOD), GOOD
    for name, b in mutate_header_fields():
        expect_bad(name, b)
    prefix = read_prefix()
    for name, b in mutate_prefix_bytes(prefix):
        expect_bad(name, b)
    print('ok',  len(mutate_header_fields()) + len(mutate_prefix_bytes(prefix)), 'cases')

if __name__ == '__main__':
    main()
