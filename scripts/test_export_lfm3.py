#!/usr/bin/env python3
"""M1.2: synthetic LFM3-shaped GGUF -> export_lfm3.py -> validate .asmbin v7."""
import os, struct, subprocess, sys, tempfile
import numpy as np

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
# gguf types
GGUF_U32=4; GGUF_I32=5; GGUF_F32=6; GGUF_BOOL=7; GGUF_STRING=8; GGUF_ARRAY=9
# tensor types
F32=0; Q4_0=2; Q6_K=14

def enc_str(s: bytes) -> bytes:
    return struct.pack('<Q', len(s)) + s

def enc_scalar_u32(v): return struct.pack('<II', GGUF_U32, int(v))
def enc_scalar_i32(v): return struct.pack('<Ii', GGUF_I32, int(v))
def enc_scalar_f32(v): return struct.pack('<If', GGUF_F32, float(v))
def enc_scalar_bool(v): return struct.pack('<I?', GGUF_BOOL, bool(v))
def enc_scalar_str(s): return struct.pack('<I', GGUF_STRING) + enc_str(s)
def enc_arr_u32(vals):
    return struct.pack('<IIQ', GGUF_ARRAY, GGUF_U32, len(vals)) + b''.join(struct.pack('<I', int(v)) for v in vals)
def enc_arr_i32(vals):
    return struct.pack('<IIQ', GGUF_ARRAY, GGUF_I32, len(vals)) + b''.join(struct.pack('<i', int(v)) for v in vals)
def enc_arr_bool(vals):
    return struct.pack('<IIQ', GGUF_ARRAY, GGUF_BOOL, len(vals)) + b''.join(struct.pack('<?', bool(v)) for v in vals)
def enc_arr_str(vals):
    return struct.pack('<IIQ', GGUF_ARRAY, GGUF_STRING, len(vals)) + b''.join(enc_str(v) for v in vals)

def make_q4_0(rows, k, seed=0):
    # 18 bytes per 32 values: fp16 scale + 16 bytes packed nibbles
    assert k % 32 == 0
    rng = np.random.default_rng(seed)
    blocks = rows * (k // 32)
    scales = np.ones((blocks, 1), dtype=np.float16).view(np.uint8).reshape(blocks, 2)
    qs = rng.integers(0, 256, size=(blocks, 16), dtype=np.uint8)
    return np.concatenate([scales, qs], axis=1).reshape(rows, k // 32, 18).tobytes()

def make_q6_k(rows, k, seed=0):
    # 210 bytes per 256 values
    assert k % 256 == 0
    rng = np.random.default_rng(seed)
    blocks = rows * (k // 256)
    ql = rng.integers(0, 256, size=(blocks, 128), dtype=np.uint8)
    qh = rng.integers(0, 256, size=(blocks, 64), dtype=np.uint8)
    sc = np.zeros((blocks, 16), dtype=np.int8).view(np.uint8)
    d = np.ones((blocks, 1), dtype=np.float16).view(np.uint8).reshape(blocks, 2)
    return np.concatenate([ql, qh, sc, d], axis=1).reshape(rows, k // 256, 210).tobytes()

def make_f32(arr):
    return np.asarray(arr, dtype=np.float32).tobytes()

def build_tiny_gguf(path):
    # tiny but structurally valid LFM3
    dim=256; hidden=256; layers=3; heads=2; kvh=[0,1,1]; swa=[False, False, True]
    n_kv=max(kvh); head_dim=dim//heads; vocab=320
    # tokens: must include GPT-2 byte alphabet as single-char tokens
    def byte_chars():
        keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        table, n = {}, 0
        for b in range(256):
            if b in keep: table[chr(b)] = b
            else: table[chr(256 + n)] = b; n += 1
        return table
    chars = byte_chars()
    inv = {v:k for k,v in chars.items()}  # byte value -> char
    toks = [inv[i].encode('utf-8') for i in range(256)]  # 256 byte tokens
    toktypes = [1]*256
    # add special/control tokens up to vocab
    extra = [b"<|startoftext|>", b"<|im_end|>", b"<|endoftext|>", b"<|im_start|>"]
    for e in extra:
        toks.append(e); toktypes.append(3)
    # add merged tokens referenced by merges
    for e in [b"to", b"ki"]:
        toks.append(e); toktypes.append(1)
    while len(toks) < vocab:
        toks.append(f"tok{len(toks)}".encode()); toktypes.append(1)
    # merges must reference existing token strings
    merges = [b"t o", b"k i"]

    kv = b''
    def add(k, v): nonlocal kv; kv += enc_str(k.encode()) + v
    add('general.architecture', enc_scalar_str(b'lfm3'))
    add('general.name', enc_scalar_str(b'LFM3 tiny test'))
    add('lfm3.block_count', enc_scalar_u32(layers))
    add('lfm3.embedding_length', enc_scalar_u32(dim))
    add('lfm3.feed_forward_length', enc_scalar_u32(hidden))
    add('lfm3.attention.head_count', enc_scalar_u32(heads))
    add('lfm3.attention.head_count_kv', enc_arr_i32(kvh))
    add('lfm3.attention.sliding_window', enc_scalar_u32(256))
    add('lfm3.attention.sliding_window_pattern', enc_arr_bool(swa))
    add('lfm3.attention.layer_norm_rms_epsilon', enc_scalar_f32(1e-5))
    add('lfm3.rope.freq_base', enc_scalar_f32(1000000.0))
    add('lfm3.rope.freq_base_swa', enc_scalar_f32(10000.0))
    add('lfm3.shortconv.l_cache', enc_scalar_u32(7))
    add('tokenizer.ggml.model', enc_scalar_str(b'gpt2'))
    add('tokenizer.ggml.tokens', enc_arr_str(toks))
    add('tokenizer.ggml.token_type', enc_arr_u32(toktypes))
    add('tokenizer.ggml.merges', enc_arr_str(merges))
    add('general.alignment', enc_scalar_u32(32))

    tensors = []
    def add_tensor(name, dims, ttype, data_bytes):
        tensors.append((name, dims, ttype, data_bytes))

    rng = np.random.default_rng(1)
    add_tensor('token_embd.weight', [dim, vocab], Q6_K, make_q6_k(vocab, dim, 1))
    add_tensor('output_norm.weight', [dim], F32, make_f32(rng.standard_normal(dim).astype(np.float32)))
    add_tensor('rope_freqs.weight', [64], F32, make_f32(np.linspace(0.1, 1.0, 64).astype(np.float32)))
    for l in range(layers):
        p=f'blk.{l}.'
        for n in ('attn_norm','post_attention_norm','ffn_norm','post_ffw_norm'):
            add_tensor(p+n+'.weight', [dim], F32, make_f32(np.ones(dim, dtype=np.float32)))
        if kvh[l] == 0:
            add_tensor(p+'shortconv.in_proj.weight', [dim, 3*dim], Q4_0, make_q4_0(3*dim, dim, 10+l))
            add_tensor(p+'shortconv.conv.weight', [7, dim], F32, make_f32(rng.standard_normal(7*dim).astype(np.float32)))
            add_tensor(p+'shortconv.out_proj.weight', [dim, dim], Q4_0, make_q4_0(dim, dim, 20+l))
        else:
            add_tensor(p+'attn_q_norm.weight', [head_dim], F32, make_f32(np.ones(head_dim, dtype=np.float32)))
            add_tensor(p+'attn_k_norm.weight', [head_dim], F32, make_f32(np.ones(head_dim, dtype=np.float32)))
            add_tensor(p+'attn_q.weight', [dim, dim], Q4_0, make_q4_0(dim, dim, 30+l))
            add_tensor(p+'attn_k.weight', [dim, n_kv*head_dim], Q4_0, make_q4_0(n_kv*head_dim, dim, 40+l))
            add_tensor(p+'attn_v.weight', [dim, n_kv*head_dim], Q4_0, make_q4_0(n_kv*head_dim, dim, 50+l))
            add_tensor(p+'attn_gate.weight', [dim, heads], Q4_0, make_q4_0(heads, dim, 55+l))
            add_tensor(p+'attn_output.weight', [dim, dim], Q4_0, make_q4_0(dim, dim, 60+l))
        add_tensor(p+'ffn_gate.weight', [dim, hidden], Q4_0, make_q4_0(hidden, dim, 70+l))
        add_tensor(p+'ffn_up.weight', [dim, hidden], Q4_0, make_q4_0(hidden, dim, 80+l))
        add_tensor(p+'ffn_down.weight', [hidden, dim], Q4_0, make_q4_0(dim, hidden, 90+l))

    # tensor info
    tinfo = b''
    for name, dims, ttype, _ in tensors:
        tinfo += enc_str(name.encode())
        tinfo += struct.pack('<I', len(dims))
        for d in dims: tinfo += struct.pack('<Q', int(d))
        tinfo += struct.pack('<I', int(ttype))
        tinfo += struct.pack('<Q', 0) # placeholder offset

    header = struct.pack('<IIQQ', GGUF_MAGIC, GGUF_VERSION, len(tensors), 1) # n_kv placeholder wrong, fix below
    # rebuild with correct n_kv
    # count kv pairs by counting adds we did (18)
    n_kv_pairs = 18
    header = struct.pack('<IIQQ', GGUF_MAGIC, GGUF_VERSION, len(tensors), n_kv_pairs)
    # we need tensor offsets relative to data start
    # compute data start
    pre = header + kv + tinfo
    # but tinfo currently has offset 0; fix by recomputing
    align = 32
    # compute offsets
    offsets = []
    cur = 0
    for _,_,_,data in tensors:
        pad = (-cur) % align
        cur += pad
        offsets.append(cur)
        cur += len(data)
    tinfo = b''
    for (name, dims, ttype, _), off in zip(tensors, offsets):
        tinfo += enc_str(name.encode())
        tinfo += struct.pack('<I', len(dims))
        for d in dims: tinfo += struct.pack('<Q', int(d))
        tinfo += struct.pack('<I', int(ttype))
        tinfo += struct.pack('<Q', int(off))
    pre = header + kv + tinfo
    data_start = (len(pre) + align - 1) // align * align
    blob = bytearray(b'\0' * data_start)
    blob[:len(pre)] = pre
    for (name, dims, ttype, data), off in zip(tensors, offsets):
        pos = data_start + off
        if pos + len(data) > len(blob):
            blob.extend(b'\0' * (pos + len(data) - len(blob)))
        blob[pos:pos+len(data)] = data
    with open(path, 'wb') as f: f.write(blob)
    return dict(dim=dim, hidden=hidden, layers=layers, heads=heads, n_kv=n_kv, head_dim=head_dim, vocab=vocab)

if __name__ == '__main__':
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exporter = os.path.join(root, 'scripts', 'export_lfm3.py')
    with tempfile.TemporaryDirectory() as td:
        gguf = os.path.join(td, 'tiny.gguf')
        out = os.path.join(td, 'tiny.asmbin')
        cfg = build_tiny_gguf(gguf)
        print('built gguf', os.path.getsize(gguf))
        r = subprocess.run([sys.executable, exporter, '--gguf', gguf, '--out', out, '--max-seq', '128'], text=True, capture_output=True)
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr)
            sys.exit(r.returncode)
        data = open(out,'rb').read()
        # parse header
        magic,version,dim,hidden,layers,heads,n_kv,head_dim,vocab,max_seq = struct.unpack('<II8I', data[:40])
        rms,rope,e1,e2,ht_mask,flags = struct.unpack('<ff4I', data[40:64])
        off_tok,off_emb,off_layers,off_rot,off_norm,file_size,off_lm,off_head = struct.unpack('<8Q', data[64:128])
        print('header:', dict(magic=hex(magic), version=version, dim=dim, hidden=hidden, layers=layers, heads=heads, n_kv=n_kv, head_dim=head_dim, vocab=vocab, max_seq=max_seq, flags=flags))
        print('offsets:', off_tok, off_emb, off_layers, off_rot, off_norm, file_size)
        assert magic == 0x4C4D5341
        assert version == 7
        assert dim==cfg['dim'] and hidden==cfg['hidden'] and layers==cfg['layers']
        assert heads==cfg['heads'] and n_kv==cfg['n_kv'] and head_dim==cfg['head_dim']
        assert vocab==cfg['vocab'] and max_seq==128
        assert flags==79
        assert off_tok < off_emb < off_layers < off_norm < off_rot < file_size
        assert file_size == len(data)
        for off in (off_tok,off_emb,off_layers,off_rot,off_norm):
            assert off % 64 == 0, off
        # check layer kinds
        p = off_layers
        kinds = []
        for i in range(layers):
            p = (p + 63)//64*64
            kind = struct.unpack('<I', data[p:p+4])[0]
            kinds.append(kind)
            p += 64 + 4*dim*4 # kind+pad + 4 norms
            if kind == 0:
                p = (p+63)//64*64; p += (3*dim*dim//2 + 3*dim*dim//16) # in_proj q4
                p = (p+63)//64*64; p += 7*dim*4 # taps
                p = (p+63)//64*64; p += (dim*dim//2 + dim*dim//16) # out_proj
            else:
                p += 2*head_dim*4 # q/k norms
                p = (p+63)//64*64
                # q,k,v,gate
                rows_list = [dim, n_kv*head_dim, n_kv*head_dim, heads]
                for rr in rows_list: p += (rr*dim//2 + rr*dim//16)
                p = (p+63)//64*64; p += (dim*dim//2 + dim*dim//16) # out
            p = (p+63)//64*64; p += (hidden*dim//2 + hidden*dim//16) # gate
            p += (hidden*dim//2 + hidden*dim//16) # up
            p = (p+63)//64*64; p += (dim*hidden//2 + dim*hidden//16) # down
        print('layer kinds:', kinds)
        assert kinds == [0,1,2]
        print('OK')
