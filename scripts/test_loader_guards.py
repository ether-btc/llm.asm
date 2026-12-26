#!/usr/bin/env python3
import os, struct, subprocess, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, '01-qwen3-inference/arm64/build/dotprod/threads/prefill/text/asm-llm')
GOOD = os.path.join(ROOT, '../models/lfm3-1.7b-qad-q4_0.max64k.asmbin')

def run(model):
    r = subprocess.run([BIN, '-m', model, '--tokens', '1', '-n', '1', '--print-tokens'],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
    return r.returncode, r.stdout

def read_hdr():
    with open(GOOD, 'rb') as f:
        return bytearray(f.read(256))

def write_bad(name, mutate, tail=4096):
    b = read_hdr()
    mutate(b)
    p = os.path.join(tempfile.gettempdir(), name)
    with open(p, 'wb') as f:
        f.write(b)
        if tail:
            f.write(b'\0' * tail)
    return p

def expect_bad(name, mutate, tail=4096):
    p = write_bad(name, mutate, tail)
    rc, out = run(p)
    assert rc != 0, (name, rc, out[:200])
    assert b'GEN_TOKENS:' not in out, (name, out[:200])

def main():
    assert os.path.exists(BIN), BIN
    assert os.path.exists(GOOD), GOOD
    # header / scalar sanity
    expect_bad('bad_magic.asmbin', lambda b: struct.pack_into('<I', b, 0, 0))
    expect_bad('bad_version.asmbin', lambda b: struct.pack_into('<I', b, 4, 999))
    expect_bad('bad_dim0.asmbin', lambda b: struct.pack_into('<I', b, 8, 0))
    expect_bad('bad_hidden0.asmbin', lambda b: struct.pack_into('<I', b, 12, 0))
    expect_bad('bad_layers0.asmbin', lambda b: struct.pack_into('<I', b, 16, 0))
    expect_bad('bad_layers_big.asmbin', lambda b: struct.pack_into('<I', b, 16, 9999))
    expect_bad('bad_heads0.asmbin', lambda b: struct.pack_into('<I', b, 20, 0))
    expect_bad('bad_kv_heads0.asmbin', lambda b: struct.pack_into('<I', b, 24, 0))
    expect_bad('bad_kv_gt_heads.asmbin', lambda b: struct.pack_into('<I', b, 24, 99))
    expect_bad('bad_headdim0.asmbin', lambda b: struct.pack_into('<I', b, 28, 0))
    expect_bad('bad_headdim_odd.asmbin', lambda b: struct.pack_into('<I', b, 28, 65))
    expect_bad('bad_vocab0.asmbin', lambda b: struct.pack_into('<I', b, 32, 0))
    expect_bad('bad_maxseq0.asmbin', lambda b: struct.pack_into('<I', b, 36, 0))
    # offsets
    expect_bad('bad_tok_off.asmbin', lambda b: struct.pack_into('<Q', b, 0x40, 0xFFFFFFFF))
    expect_bad('bad_embed_off.asmbin', lambda b: struct.pack_into('<Q', b, 0x48, 0xFFFFFFFF))
    expect_bad('bad_layers_off.asmbin', lambda b: struct.pack_into('<Q', b, 0x50, 0xFFFFFFFF))
    expect_bad('bad_norm_off.asmbin', lambda b: struct.pack_into('<Q', b, 0x58, 0xFFFFFFFF))
    expect_bad('bad_rot_off.asmbin', lambda b: struct.pack_into('<Q', b, 0x60, 0xFFFFFFFF))
    expect_bad('bad_filesz.asmbin', lambda b: struct.pack_into('<Q', b, 0x18, 0xFFFFFFFFFFFFFFFF))
    # truncated file
    p = os.path.join(tempfile.gettempdir(), 'trunc.asmbin')
    with open(p, 'wb') as f: f.write(read_hdr())
    rc, out = run(p)
    assert rc != 0 and b'GEN_TOKENS:' not in out, ('trunc', rc, out[:200])
    print('ok')

if __name__ == '__main__':
    main()
