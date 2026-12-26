#!/usr/bin/env python3
"""Export LFM3 (LiquidAI LFM3-1.7B class) GGUF -> .asmbin v7 for the
llm.asm ARM64 Phase 1 Linux LFM3 variant.

Primary input is a GGUF that already contains quantized tensors (target:
LFM3-1.7B-QAD-Q4_0.gguf: Q4_0 projections + Q6_K embedding + F32 norms/conv).

This is a Linux-port adaptation of FyrbyAdditive/llm.asm-pi5 tools/lfm3_export.py
(pinned ref: d11cc7e4e3f307f309889d1ec121cb6ad7b386fe, MIT license in that repo).
Core format/packing/rotation logic is ported from that exporter; MTP/head export
and bare-metal-specific concerns are omitted for bring-up.

Usage:
  python3 scripts/export_lfm3.py --gguf LFM3-1.7B-QAD-Q4_0.gguf --out lfm3-1.7b-qad-q4_0.asmbin
  python3 scripts/export_lfm3.py --gguf model.gguf --out out.asmbin --max-seq 65536

Notes:
- Emits plain .asmbin v7 (no MTP head).
- Validates magic/version/arch/tensor types/shapes/offset alignment.
- QAD-Q4_0 GGUF expected tensor types: Q4_0 (projections), Q6_K (token_embd), F32 (norms/conv/rope_freqs).
"""
import argparse
import hashlib
import struct
import sys
import unicodedata

import numpy as np

MAGIC = 0x4C4D5341
VERSION = 7
FLAGS = 79  # pi5 v7 plain LFM3 (tied+qk_norm+fp16_scales+q4_layers+q4_k bits as reference)
HT_BITS = 19
HT_MULT = 0x9E3779B97F4A7C15
VT_BITS = 18
GGUF_F32, GGUF_F16, GGUF_Q4_0, GGUF_Q6_K = 0, 1, 2, 14

# Rotation constants from pi5 reference (llama.cpp/glibc-compatible).
SCALE_FULL = float.fromhex("0x1.9c9758p-1")     # powf(1e6, -2 / 128)
SCALE_NEAR = float.fromhex("0x1.bb5faep-1")     # powf(1e4, -2 / 128)
ROTATIONS_SHA = "ab1d7b3fd1872cc33a0cc53a121e21f16aec70c6c08c27cdd7e69f1b984cea14"
H = float.fromhex
HPI_INV, HPI = H("0x1.45f306dc9c883p-1"), H("0x1.921fb54442d18p+0")
C = [H("0x1p+0"), H("-0x1.ffffffd0c621cp-2"), H("0x1.55553e1068f19p-5"), H("-0x1.6c087e89a359dp-10"), H("0x1.99343027bf8c3p-16")]
S = [H("-0x1.555545995a603p-3"), H("0x1.1107605230bc4p-7"), H("-0x1.994eb3774cf24p-13")]
PI63 = H("0x1.921fb54442d18p-62")
INV_PIO4 = np.array([0xa2, 0xa2f9, 0xa2f983, 0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415, 0x4e441529, 0x441529fc, 0x1529fc27,
                     0x29fc2757, 0xfc2757d1, 0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0, 0x34ddc0db, 0xddc0db62, 0xc0db6295,
                     0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041], np.uint64)
SIGN = np.array([1.0, -1.0, -1.0, 1.0])


class Gguf:
    SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path):
        self.m = np.memmap(path, dtype=np.uint8, mode="r")
        self.p = 0
        magic, version, n_tensors, n_kv = self.take("<IIQQ")
        if magic != 0x46554747 or version != 3:
            sys.exit(f"not a GGUF version 3 file (magic={hex(magic)} version={version})")
        self.kv = {}
        for _ in range(n_kv):
            key = self.string().decode()
            self.kv[key] = self.value(self.take("<I")[0])
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.string().decode()
            dims = self.take("<%dQ" % self.take("<I")[0])
            kind, offset = self.take("<IQ")
            self.tensors[name] = (dims, kind, offset)
        align = self.kv.get("general.alignment", 32)
        self.data = (self.p + align - 1) // align * align

    def take(self, fmt):
        n = struct.calcsize(fmt)
        v = struct.unpack(fmt, self.m[self.p:self.p + n].tobytes())
        self.p += n
        return v

    def string(self):
        n = self.take("<Q")[0]
        s = self.m[self.p:self.p + n].tobytes()
        self.p += n
        return s

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.take("<IQ")
            if et in self.SCALAR:
                fmt = self.SCALAR[et]
                size = struct.calcsize(fmt)
                a = np.frombuffer(self.m[self.p:self.p + n * size].tobytes(), dtype=np.dtype(fmt))
                self.p += n * size
                return a
            return [self.value(et) for _ in range(n)]
        return self.take(self.SCALAR[t])[0]

    def raw(self, name, kind, size):
        dims, k, offset = self.tensors[name]
        if k != kind:
            sys.exit(f"{name}: tensor type {k}, expected {kind}")
        return dims, self.m[self.data + offset:self.data + offset + size]

    def f32(self, name):
        dims, k, offset = self.tensors[name]
        n = int(np.prod(dims))
        if k == GGUF_F16:
            return self.m[self.data + offset:self.data + offset + 2 * n].view(np.float16).astype(np.float32)
        return self.raw(name, GGUF_F32, 4 * n)[1].view(np.float32)

    def q4_0(self, name, rows, k):
        """Matrix as (codes [rows, k] 0..15, scales [rows, k/32] fp16)."""
        dims, b = self.raw(name, GGUF_Q4_0, rows * k // 32 * 18)
        assert tuple(dims) == (k, rows), (name, dims)
        b = b.reshape(rows, k // 32, 18)
        scales = b[:, :, :2].copy().view(np.float16).reshape(rows, k // 32)
        qs = b[:, :, 2:]
        codes = np.concatenate([qs & 15, qs >> 4], axis=2).reshape(rows, k)
        return codes, scales

    def q6_k(self, name, rows, k, r0, r1):
        """Rows r0:r1 of Q6_K matrix as (values [n,k] 0..63, scales [n,k/16] int8, d [n,k/256] fp16)."""
        dims, b = self.raw(name, GGUF_Q6_K, rows * k // 256 * 210)
        assert tuple(dims) == (k, rows), (name, dims)
        r1 = min(r1, rows)
        blk = b[r0 * (k // 256) * 210:r1 * (k // 256) * 210].reshape(-1, 210)
        ql = blk[:, :128].reshape(-1, 2, 64)
        qh = blk[:, 128:192].reshape(-1, 2, 32)
        lo = ql & 15
        hi = ql >> 4
        q = np.stack([lo[:, :, :32] | ((qh >> 0) & 3) << 4,
                      lo[:, :, 32:] | ((qh >> 2) & 3) << 4,
                      hi[:, :, :32] | ((qh >> 4) & 3) << 4,
                      hi[:, :, 32:] | ((qh >> 6) & 3) << 4], axis=2)
        return (q.reshape(r1 - r0, k),
                blk[:, 192:208].copy().view(np.int8).reshape(r1 - r0, k // 16),
                blk[:, 208:210].copy().view(np.float16).reshape(r1 - r0, k // 256))


def rows_q6(q, sc, d):
    """Q6_K parts ([rows,k] 0..63, [rows,k/16] int8, [rows,k/256] fp16) -> file rows.

    Stored in linear original order: q bytes [k] (value-32), scales [k/16] int8, d [k/256] fp16.
    (No pi5 interleave/permute; runtime dequants linearly.)
    """
    rows, k = q.shape
    v = (q.astype(np.int8) - 32).reshape(rows, k)
    return np.concatenate([v.view(np.uint8), sc.view(np.uint8), d.view(np.uint8).reshape(rows, k // 128)], axis=1)


def rows_q4(codes, scales):
    """Codes [rows,k] 0..15 and fp16 scales [rows,k/32] -> v4 split Q4_0 rows.

    v4 layout (matches llm.asm matmul_q4_0 / Qwen3 exporter split_q4_rows):
    for each pair of 32-value blocks (A,B): 32 code bytes then 4 scale bytes.
    codes bytes 0-15:  (A[j] & 0xF) | ((B[j] & 0xF) << 4)       j=0..15
    codes bytes 16-31: (A[j+16] & 0xF) | ((B[j+16] & 0xF) << 4)  j=0..15
    scales: fp16 A, fp16 B.
    """
    rows, k = codes.shape
    assert k % 64 == 0
    # reshape to (rows, pairs, 2 blocks, 32 values)
    c = codes.reshape(rows, k // 64, 2, 32)
    a = c[:, :, 0, :]  # block A
    b = c[:, :, 1, :]  # block B
    packed = np.empty((rows, k // 64, 32), dtype=np.uint8)
    packed[:, :, :16] = (a[:, :, :16] & 0xF) | ((b[:, :, :16] & 0xF) << 4)
    packed[:, :, 16:] = (a[:, :, 16:] & 0xF) | ((b[:, :, 16:] & 0xF) << 4)
    packed = packed.reshape(rows, k // 2)
    # scales: (rows, k/32) fp16 -> keep in block order (A,B per pair)
    sc = scales.view(np.uint8).reshape(rows, k // 16)
    return np.concatenate([packed, sc], axis=1)


# --- tokenizer (ported from pi5 reference) ---

def byte_chars():
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, n = {}, 0
    for b in range(256):
        if b in keep:
            table[chr(b)] = b
        else:
            table[chr(256 + n)] = b
            n += 1
    return table


WHITE = [0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000] + list(range(9, 14)) + [0x20] + list(range(0x2000, 0x200B))


def classes(marks=False):
    c = np.zeros(0x110000, np.uint8)
    for cp in range(0x110000):
        cat = unicodedata.category(chr(cp))
        if cat[0] == "L" or (marks and cat[0] == "M"):
            c[cp] = 1
        elif cat[0] == "N":
            c[cp] = 2
    c[0x2EBF0:0x2EE5E] = 1
    c[WHITE] = 3
    c[[10, 13]] = 4
    pages, index, seen = [], np.zeros(0x1100, np.uint16), {}
    for i in range(0x1100):
        page = c[i * 256:(i + 1) * 256].tobytes()
        if page not in seen:
            seen[page] = len(pages)
            pages.append(page)
        index[i] = seen[page]
    return index.tobytes() + b"".join(pages)


def fnv(b):
    h = 0x811C9DC5
    for x in b:
        h = ((h ^ x) * 0x01000193) & 0xFFFFFFFF
    return h


def tokenizer(g, vocab, marks=False, whole=True, ranks=1 << 18):
    chars = byte_chars()
    kinds = g.kv["tokenizer.ggml.token_type"]
    tokens = g.kv["tokenizer.ggml.tokens"]
    by_text, raw = {}, []
    for i, t in enumerate(tokens):
        s = t.decode()
        by_text[s] = i
        if kinds[i] == 1 and all(ch in chars for ch in s):
            raw.append(bytes(chars[ch] for ch in s))
        else:
            raw.append(t)
    raw += [b""] * (vocab - len(raw))
    inverse = {v: k for k, v in chars.items()}
    b2t = np.array([by_text[inverse[b]] for b in range(256)], np.uint32)
    offsets = np.zeros(vocab + 1, np.uint32)
    offsets[1:] = np.cumsum([len(r) for r in raw])
    data = b"".join(raw)

    ht = np.zeros(1 << HT_BITS, np.dtype([("key", "<u8"), ("merged", "<u4"), ("rank", "<u4")]))
    ht["rank"] = 0xFFFFFFFF
    mask = (1 << HT_BITS) - 1
    merges = g.kv.get("tokenizer.ggml.merges", [])
    assert len(merges) <= ranks
    for rank, m in enumerate(merges):
        left, right = m.decode().split(" ")
        key = by_text[left] << 32 | by_text[right]
        slot = ((key * HT_MULT) & (2 ** 64 - 1)) >> (64 - HT_BITS)
        while ht["rank"][slot] != 0xFFFFFFFF:
            if ht["key"][slot] == key:
                break
            slot = (slot + 1) & mask
        else:
            ht[slot] = (key, by_text[left + right], rank)

    vt = np.full(1 << VT_BITS, 0xFFFFFFFF, np.uint32)
    vmask = (1 << VT_BITS) - 1
    seen = set()
    for i, r in enumerate(raw):
        if i >= len(tokens) or kinds[i] != 1 or not r or r in seen:
            continue
        seen.add(r)
        h = fnv(r)
        slot = (h ^ h >> 16) & vmask
        while vt[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & vmask
        vt[slot] = i

    parts = [b2t.tobytes(), offsets.tobytes(), data, ht.tobytes(), classes(marks)] + ([vt.tobytes()] if whole else [])
    head, at = [], 6 * 8
    for p in parts:
        at = (at + 63) // 64 * 64
        head.append(at)
        at += len(p)
    out = bytearray(struct.pack("<6Q", *(head + [0] * (6 - len(head)))))
    for o, p in zip(head, parts):
        out += b"\0" * (o - len(out)) + p
    return bytes(out)


# --- rotations (ported from pi5 reference) ---

def _reduce(x):
    xi = x.view(np.uint32).astype(np.uint64)
    top = (xi >> np.uint64(20)) & np.uint64(0x7ff)
    xd = x.astype(np.float64)
    z = xd * HPI_INV
    kd = np.floor(z); kd = kd + (z - kd >= 0.5)
    r1 = xd - kd * HPI
    j = ((xi >> np.uint64(26)) & np.uint64(15)).astype(np.int64)
    m = ((xi & np.uint64(0x7fffff)) | np.uint64(0x800000)) << ((xi >> np.uint64(23)) & np.uint64(7))
    m &= np.uint64(0xffffffff)
    res0 = (m * INV_PIO4[j]) & np.uint64(0xffffffff)
    res2 = m * INV_PIO4[j + 8]
    with np.errstate(over="ignore"):
        res0 = ((res0 << np.uint64(32)) | (res2 >> np.uint64(32))) + m * INV_PIO4[j + 4]
        n2 = (res0 + (np.uint64(1) << np.uint64(61))) >> np.uint64(62)
        res0 = res0 - (n2 << np.uint64(62))
    r2 = res0.view(np.int64).astype(np.float64) * PI63
    small, big = top <= 0x3f3, top > 0x42e
    n = np.where(small, 0, np.where(big, n2.astype(np.int64), kd.astype(np.int64)))
    r = np.where(small, xd, np.where(big, r2, r1))
    return n, r, top


def _cpoly(x2, neg):
    c = [np.where(neg, -v, v) for v in C]
    x4 = x2 * x2
    return (c[0] + x2 * c[1] + x4 * c[2]) + (c[3] + x2 * c[4]) * (x2 * x4)


def _spoly(x, x2):
    x3 = x * x2
    return (x + x3 * S[0]) + (S[1] + x2 * S[2]) * (x2 * x3)


def cosf(x):
    x = np.asarray(x, np.float32)
    n, r, top = _reduce(x)
    x2 = r * r
    y = np.where(n & 1, _spoly(r * SIGN[n & 3], x2), _cpoly(x2, (n & 2) != 0))
    return np.where(top <= 0x397, np.float32(1), y.astype(np.float32))


def sinf(x):
    x = np.asarray(x, np.float32)
    n, r, top = _reduce(x)
    x2 = r * r
    y = np.where(n & 1, _cpoly(x2, (n & 2) != 0), _spoly(r * SIGN[n & 3], x2))
    return np.where(top <= 0x397, x, y.astype(np.float32))


def rotations(n_pos, scale, ff):
    theta = np.arange(n_pos, dtype=np.float32)
    th = np.empty((n_pos, 64), np.float32)
    for i in range(64):
        th[:, i] = theta / np.float32(ff[i])
        theta = (theta * np.float32(scale)).astype(np.float32)
    return np.stack([cosf(th), sinf(th)], axis=1)


def pad64(out):
    out.write(b"\0" * (-out.tell() % 64))


def main():
    ap = argparse.ArgumentParser(description="Export LFM3 GGUF to .asmbin v7 (llm.asm ARM64 Phase 1)")
    ap.add_argument("--gguf", required=True, help="Input LFM3 GGUF (target: LFM3-1.7B-QAD-Q4_0.gguf)")
    ap.add_argument("--out", required=True, help="Output .asmbin path")
    ap.add_argument("--max-seq", type=int, default=8192, help="Positions/rotations table size (default 8192; 64k+ may not fit 8GB)")
    args = ap.parse_args()

    g = Gguf(args.gguf)
    kv = g.kv
    arch = kv.get("general.architecture")
    if isinstance(arch, bytes):
        arch = arch.decode()
    if arch != "lfm3":
        sys.exit(f"not an LFM3 model (general.architecture={arch!r})")

    dim = int(kv["lfm3.embedding_length"])
    hidden = int(kv["lfm3.feed_forward_length"])
    layers = int(kv["lfm3.block_count"])
    heads = int(kv["lfm3.attention.head_count"])
    kvh = [int(x) for x in kv["lfm3.attention.head_count_kv"]]
    swa = [bool(x) for x in kv["lfm3.attention.sliding_window_pattern"]]
    tokens = kv["tokenizer.ggml.tokens"]
    vocab = len(tokens)
    head_dim = dim // heads
    n_kv = max(kvh)
    sliding_window = int(kv["lfm3.attention.sliding_window"])
    rope_base_full = float(kv["lfm3.rope.freq_base"])
    rope_base_near = float(kv["lfm3.rope.freq_base_swa"])
    conv_L = int(kv["lfm3.shortconv.l_cache"])
    fixed = (sliding_window, rope_base_near, conv_L)
    if fixed != (256, 10000.0, 7):
        sys.exit(f"window/rope_base_swa/conv_L mismatch: {fixed} != (256,10000.0,7)")
    if head_dim != 128 or rope_base_full != 1e6:
        sys.exit(f"head_dim/rope.freq_base mismatch: head_dim={head_dim} rope_base={rope_base_full}")
    freqs = g.f32("rope_freqs.weight")
    if freqs.shape[0] != 64:
        sys.exit(f"rope_freqs.weight expected 64 values, got {freqs.shape}")

    positions = args.max_seq
    if positions <= 0 or positions > 262144:
        sys.exit(f"--max-seq out of range: {positions}")
    if positions < 65536:
        print(f"WARNING: max_seq={positions} (< 65536 Hermes floor); export is valid but Hermes-min context may not be met", file=sys.stderr)

    # Validate expected tensor types (QAD-Q4_0 profile)
    emb_dims, emb_k, _ = g.tensors["token_embd.weight"]
    if emb_k != GGUF_Q6_K:
        print(f"WARNING: token_embd.weight type {emb_k} != Q6_K ({GGUF_Q6_K}); exporter expects Q6_K", file=sys.stderr)
    # spot-check one projection
    p0 = "blk.0.ffn_down.weight"
    _, p0k, _ = g.tensors[p0]
    if p0k != GGUF_Q4_0:
        print(f"WARNING: {p0} type {p0k} != Q4_0 ({GGUF_Q4_0}); exporter expects Q4_0", file=sys.stderr)

    names = [t.decode() for t in tokens]
    eos = (names.index("<|im_end|>"), names.index("<|endoftext|>"))
    print(f"model: dim={dim} hidden={hidden} layers={layers} heads={heads} kv={n_kv} head_dim={head_dim} vocab={vocab}")
    print(f"  eos={eos} max_seq={positions} conv_L={conv_L} sliding_window={sliding_window}")
    print(f"  rope: full_base={rope_base_full} near_base={rope_base_near} partial_rotary=0.5(freqs)")

    out = open(args.out, "wb")

    out.write(b"\0" * 128)  # header placeholder
    off_tok = out.tell()
    out.write(tokenizer(g, vocab, ranks=(1 << 19) - 1))
    pad64(out)
    off_emb = out.tell()
    for r0 in range(0, vocab, 8000):
        out.write(rows_q6(*g.q6_k("token_embd.weight", vocab, dim, r0, r0 + 8000)).tobytes())
    pad64(out)
    off_layers = out.tell()

    def q4(name, rows, k):
        return rows_q4(*g.q4_0(name, rows, k))

    for l in range(layers):
        p = f"blk.{l}."
        pad64(out)
        kind = 0 if kvh[l] == 0 else (2 if swa[l] else 1)
        out.write(struct.pack("<I", kind) + b"\0" * 60)
        for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            out.write(g.f32(p + n + ".weight").tobytes())
        if kind == 0:
            pad64(out)
            out.write(q4(p + "shortconv.in_proj.weight", 3 * dim, dim).tobytes())
            pad64(out)
            taps = g.f32(p + "shortconv.conv.weight").reshape(dim, 7)
            out.write(np.ascontiguousarray(taps.T).tobytes())
            pad64(out)
            out.write(q4(p + "shortconv.out_proj.weight", dim, dim).tobytes())
        else:
            assert kvh[l] == n_kv
            out.write(g.f32(p + "attn_q_norm.weight").tobytes())
            out.write(g.f32(p + "attn_k_norm.weight").tobytes())
            pad64(out)
            for n, rows in (("attn_q", dim), ("attn_k", n_kv * head_dim), ("attn_v", n_kv * head_dim), ("attn_gate", heads)):
                out.write(q4(p + n + ".weight", rows, dim).tobytes())
            pad64(out)
            out.write(q4(p + "attn_output.weight", dim, dim).tobytes())
        pad64(out)
        out.write(q4(p + "ffn_gate.weight", hidden, dim).tobytes())
        out.write(q4(p + "ffn_up.weight", hidden, dim).tobytes())
        pad64(out)
        out.write(q4(p + "ffn_down.weight", dim, hidden).tobytes())

    pad64(out)
    off_norm = out.tell()
    out.write(g.f32("output_norm.weight").tobytes())
    pad64(out)
    off_rot = out.tell()
    rot = np.concatenate([rotations(positions, SCALE_FULL, freqs), rotations(positions, SCALE_NEAR, np.ones(64, np.float32))])
    if positions == 8192:
        rh = hashlib.sha256(rot.tobytes()).hexdigest()
        if rh != ROTATIONS_SHA:
            sys.exit(f"rotation SHA mismatch for 8192 positions: {rh} != {ROTATIONS_SHA}")
        print("  rotations: SHA256 OK (8192 positions, matches pi5 reference)")
    else:
        print(f"  rotations: generated for {positions} positions (no reference SHA256)")
    out.write(rot.tobytes())
    pad64(out)
    size = out.tell()

    out.seek(0)
    out.write(struct.pack("<II8I2f4I7QI",
                          MAGIC, VERSION,
                          dim, hidden, layers, heads, n_kv, head_dim, vocab, positions,
                          float(kv["lfm3.attention.layer_norm_rms_epsilon"]),
                          rope_base_full,
                          eos[0], eos[1],
                          (1 << HT_BITS) - 1,
                          FLAGS,
                          off_tok, off_emb, off_layers, off_rot, off_norm, size,
                          0,  # off_lm_head (tied)
                          0)) # reserved/off_head
    out.close()
    print(f"wrote {args.out}: {size} bytes ({size/1024/1024:.2f} MiB)")
    print(f"  off_tokenizer={off_tok} off_embed={off_emb} off_layers={off_layers}")
    print(f"  off_final_norm={off_norm} off_rot={off_rot} file_size={size}")


if __name__ == "__main__":
    main()
