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

def expect_no_crash(name, b, timeout=20):
    p = write_bytes(name, b)
    rc, out = run(p, timeout=timeout)
    assert rc >= 0 and rc < 128, (name, rc, out[:200])

def mutate_header_fields():
    cases = []
    def add(name, off, fmt, val, fix_size=True):
        b = read_hdr(); struct.pack_into(fmt, b, off, val)
        body = b + b'\0' * 4096
        if fix_size and off != 0x68:
            struct.pack_into('<Q', body, 0x68, len(body))  # keep file_size consistent
        cases.append((name, body))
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
    add('bad_headdim_64', 28, '<I', 64)
    add('bad_vocab0', 32, '<I', 0)
    add('bad_maxseq0', 36, '<I', 0)
    for name, off in [('tok',0x40),('embed',0x48),('layers',0x50),('norm',0x58),('rot',0x60)]:
        add(f'bad_{name}_off_huge', off, '<Q', 0xFFFFFFFF)
        add(f'bad_{name}_off_unaligned', off, '<Q', 3)
    add('bad_filesz_huge', 0x68, '<Q', 0xFFFFFFFFFFFFFFFF)
    add('bad_filesz_small', 0x68, '<Q', 64)
    # numeric/flag/shape validation
    add('bad_rms_eps_zero', 40, '<I', 0)
    add('bad_rms_eps_neg', 40, '<f', -1.0)
    add('bad_rms_eps_inf', 40, '<I', 0x7F800000)
    add('bad_rms_eps_nan', 40, '<I', 0x7FC00000)
    add('bad_rope_zero', 44, '<I', 0)
    add('bad_rope_neg', 44, '<f', -1.0)
    add('bad_rope_inf', 44, '<I', 0x7F800000)
    add('bad_rope_nan', 44, '<I', 0x7FC00000)
    add('bad_flags_0', 60, '<I', 0)
    add('bad_flags_255', 60, '<I', 255)
    add('bad_flags_95', 60, '<I', 95)
    add('bad_maxseq_big', 36, '<I', 0x100001)
    add('bad_eos1_oob', 48, '<I', 128000)
    add('bad_eos2_oob', 52, '<I', 128000)
    add('bad_ht_mask_0', 56, '<I', 0)
    add('bad_ht_mask_not_mask', 56, '<I', 524286)
    add('bad_ht_mask_pow2', 56, '<I', 524288)
    add('bad_ht_mask_small', 56, '<I', 0x1FF)
    add('bad_ht_mask_large', 56, '<I', 0xFFFFF)
    add('bad_lm_head_nonzero', 112, '<Q', 128)
    add('bad_dim_not_256', 8, '<I', 2047)
    add('bad_hidden_not_32', 12, '<I', 7681)
    add('bad_dim_q8scratch', 8, '<I', 58368)   # > 58240 (64KB Q8 scratch)
    add('bad_hidden_q8scratch', 12, '<I', 58368)
    add('bad_heads_not_divisible', 20, '<I', 6)  # 6%4!=0
    add('bad_kv_heads_5', 24, '<I', 5)             # 16%5!=0
    add('bad_head_dim_mismatch', 28, '<I', 2)      # 16*2 != 2048
    # section ordering
    add('bad_embed_off_zero', 0x48, '<Q', 0)
    add('bad_layers_off_zero', 0x50, '<Q', 0)
    add('bad_rot_off_zero', 0x60, '<Q', 0)
    add('bad_tok_eq_embed', 0x40, '<Q', 10827840)
    cases.append(('trunc_hdr', read_hdr()))
    return cases

def mutate_prefix_bytes(prefix):
    rnd = random.Random(0xC0DE)
    bad, soft = [], []
    for i in range(40):
        b = bytearray(prefix)
        off = rnd.randrange(0, min(len(b), 8192))
        b[off] ^= 1 << rnd.randrange(0, 8)
        bad.append((f'flip_{i}_{off}', b))
    for i in range(20):
        b = bytearray(prefix)
        off = rnd.randrange(0, 256 - 8)
        b[off:off+8] = os.urandom(8)
        bad.append((f'randhdr_{i}_{off}', b))
    for n in [0, 1, 64, 255, 256, 1024, 4096, 65536]:
        if n <= len(prefix): bad.append((f'trunc_{n}', bytearray(prefix[:n])))
    hdr = prefix[:256]
    tok = struct.unpack_from('<Q', hdr, 0x40)[0]
    if tok + 256 <= len(prefix):
        for i in range(20):
            b = bytearray(prefix)
            off = tok + rnd.randrange(0, 256)
            b[off] ^= 1 << rnd.randrange(0, 8)
            soft.append((f'tokflip_{i}_{off}', b))
    if tok + 64 <= len(prefix):
        for field in range(0, 48, 8):
            b = bytearray(prefix)
            struct.pack_into('<Q', b, tok + field, 0xFFFFFFFFFFFF)
            bad.append((f'tokbad_{field}', b))
        for field, name in [(0,'b2t'),(8,'offsets'),(16,'bytes'),(24,'ht'),(32,'cls'),(40,'vt')]:
            b = bytearray(prefix)
            struct.pack_into('<Q', b, tok + field, 0)
            bad.append((f'tokzero_{name}', b))
        # non-monotonic offsets table
        offsets_off = struct.unpack_from('<Q', prefix, tok + 8)[0]
        if tok + offsets_off + 16 <= len(prefix):
            b = bytearray(prefix)
            struct.pack_into('<I', b, tok + offsets_off + 4*4, 0x10000000)
            bad.append(('tok_offsets_nonmono', b))
            b = bytearray(prefix)
            struct.pack_into('<I', b, tok + offsets_off + 2*4, 0)
            bad.append(('tok_offsets_decrease', b))
        # b2t token id must be < vocab
        b2t_off = struct.unpack_from('<Q', prefix, tok + 0)[0]
        if tok + b2t_off + 1024 <= len(prefix):
            b = bytearray(prefix)
            struct.pack_into('<I', b, tok + b2t_off + 4*10, 128000)
            bad.append(('tok_b2t_oob', b))
            b = bytearray(prefix)
            struct.pack_into('<I', b, tok + b2t_off + 4*10, 0xFFFFFFFF)
            bad.append(('tok_b2t_max', b))
    return bad, soft

def read_layer_cases():
    cases = []
    with open(GOOD, 'rb') as f:
        hdr = bytearray(f.read(256))
        layers = struct.unpack_from('<Q', hdr, 0x50)[0]
        f.seek(layers)
        layer_bytes = bytearray(f.read(256 * 1024))
    def make_layer_file():
        b = bytearray(hdr)
        struct.pack_into('<Q', b, 0x50, 4096)
        b.extend(b'\0' * (4096 - len(b)))
        b.extend(layer_bytes)
        return b
    for kind in (99, 0xFFFFFFFF):
        b = make_layer_file(); struct.pack_into('<I', b, 4096, kind)
        cases.append((f'bad_layer_kind_{kind}', b, 'bad'))
    cases.append(('trunc_after_layer_hdr', make_layer_file()[:4096+64], 'bad'))
    b = make_layer_file(); b[4096+80] ^= 0xFF
    cases.append(('layer_payload_flip', b, 'soft'))
    return cases

def test_scan_end():
    p = tmp('scan_end.asmbin')
    subprocess.check_call(['cp', '--reflink=auto', GOOD, p])
    with open(p, 'r+b') as f:
        f.seek(16); f.write(struct.pack('<I', 23))  # fewer layers => cursor ends before off_final_norm
    rc, out = run(p)
    os.unlink(p)
    assert rc != 0, ('scan_end', rc, out[:200])
    assert b'GEN_TOKENS:' not in out, ('scan_end', out[:200])

def test_tok_ht_merged_oob():
    p = tmp('ht_oob.asmbin')
    subprocess.check_call(['cp', '--reflink=auto', GOOD, p])
    with open(p, 'r+b') as f:
        f.seek(0x40); tok_off = struct.unpack('<Q', f.read(8))[0]
        f.seek(tok_off + 24); ht_off = struct.unpack('<Q', f.read(8))[0]
        off = tok_off + ht_off
        f.seek(off)
        f.write(struct.pack('<Q', 12345))
        f.write(struct.pack('<I', 128000))  # merged id == vocab
        f.write(struct.pack('<i', 0))       # occupied
    rc, out = run(p)
    os.unlink(p)
    assert rc != 0, ('tok_ht_merged_oob', rc, out[:200])
    assert b'GEN_TOKENS:' not in out, ('tok_ht_merged_oob', out[:200])

def test_tok_vt_oob():
    p = tmp('vt_oob.asmbin')
    subprocess.check_call(['cp', '--reflink=auto', GOOD, p])
    with open(p, 'r+b') as f:
        f.seek(0x40); tok_off = struct.unpack('<Q', f.read(8))[0]
        f.seek(tok_off + 40); vt_off = struct.unpack('<Q', f.read(8))[0]
        f.seek(tok_off + vt_off)
        f.write(struct.pack('<I', 128000))  # oob
    rc, out = run(p)
    os.unlink(p)
    assert rc != 0, ('tok_vt_oob', rc, out[:200])
    assert b'GEN_TOKENS:' not in out, ('tok_vt_oob', out[:200])

def test_tok_ht_key_oob():
    p = tmp('ht_key_oob.asmbin')
    subprocess.check_call(['cp', '--reflink=auto', GOOD, p])
    with open(p, 'r+b') as f:
        f.seek(0x40); tok_off = struct.unpack('<Q', f.read(8))[0]
        f.seek(tok_off + 24); ht_off = struct.unpack('<Q', f.read(8))[0]
        off = tok_off + ht_off
        f.seek(off)
        f.write(struct.pack('<I', 128000))  # key low oob
        f.write(struct.pack('<I', 1))
        f.write(struct.pack('<I', 100))
        f.write(struct.pack('<i', 0))
    rc, out = run(p)
    os.unlink(p)
    assert rc != 0, ('tok_ht_key_oob', rc, out[:200])
    assert b'GEN_TOKENS:' not in out, ('tok_ht_key_oob', out[:200])

def main():
    assert os.path.exists(BIN), BIN
    assert os.path.exists(GOOD), GOOD
    bad = mutate_header_fields()
    for name, b in bad: expect_bad(name, b)
    prefix = read_prefix()
    bad2, soft = mutate_prefix_bytes(prefix)
    for name, b in bad2: expect_bad(name, b)
    for name, b in soft: expect_no_crash(name, b)
    layer_cases = read_layer_cases()
    for name, b, kind in layer_cases:
        (expect_bad if kind == 'bad' else expect_no_crash)(name, b)
    test_scan_end()
    test_tok_ht_merged_oob()
    test_tok_vt_oob()
    test_tok_ht_key_oob()
    n_bad = len(bad) + len(bad2) + sum(1 for _,_,k in layer_cases if k=='bad') + 4
    n_soft = len(soft) + sum(1 for _,_,k in layer_cases if k=='soft')
    print('ok', n_bad, 'reject', n_soft, 'no-crash')

if __name__ == '__main__':
    main()
