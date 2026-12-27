/* LFM3 v7 forward pass for Linux AArch64 Phase 1 (llm.asm port).
 * Port/adaptation reference: FyrbyAdditive/llm.asm-pi5 engine/lfm3.s @ d11cc7e (MIT).
 * Implements embed -> conv/attn/ffn layers (Q4_0 + Q6_K embed/lm_head) -> final norm -> logits.
 */
    .include "constants.inc"
    .include "lfm3.inc"
    .text

.macro adrl reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
.endm

    .globl lfm3_model_init
    .globl lfm3_forward
    .extern sys_mmap_anon
    .extern g_model_err

lfm3_model_init:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x3
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
    ldr     w9, [x20, #LFM3_HDR_MAGIC]
    ldr     w10, =ASMBIN_MAGIC
    cmp     w9, w10
    b.ne    .lmi_bad
    ldr     w9, [x20, #LFM3_HDR_VERSION]
    cmp     w9, #ASMBIN_VERSION_V7
    b.ne    .lmi_bad
    ldr     x9, [x20, #LFM3_HDR_FILE_SIZE]
    cmp     x9, x21
    b.ne    .lmi_bad
    /* basic dim/offset sanity */
    ldr     w9, [x20, #LFM3_HDR_DIM]
    cbz     w9, .lmi_bad
    tst     w9, #255
    b.ne    .lmi_bad
    ldr     w10, [x20, #LFM3_HDR_HIDDEN_DIM]
    cbz     w10, .lmi_bad
    tst     w10, #31
    b.ne    .lmi_bad
    /* dim/hidden must fit fixed 64KB Q8 scratch (K + K/8 bytes) */
    mov     w11, #0xE380          /* 58240 */
    cmp     w9, w11
    b.hi    .lmi_bad
    cmp     w10, w11
    b.hi    .lmi_bad
    ldr     w10, [x20, #LFM3_HDR_N_LAYERS]
    cbz     w10, .lmi_bad
    cmp     w10, #256
    b.hi    .lmi_bad
    ldr     w10, [x20, #LFM3_HDR_N_HEADS]
    cbz     w10, .lmi_bad
    ldr     w10, [x20, #LFM3_HDR_N_KV_HEADS]
    cbz     w10, .lmi_bad
    ldr     w11, [x20, #LFM3_HDR_N_HEADS]
    cmp     w10, w11
    b.hi    .lmi_bad
    udiv    w12, w11, w10
    msub    w12, w12, w10, w11
    cbnz    w12, .lmi_bad
    ldr     w10, [x20, #LFM3_HDR_HEAD_DIM]
    cmp     w10, #128
    b.ne    .lmi_bad
    /* n_heads * head_dim must equal dim */
    ldr     w11, [x20, #LFM3_HDR_N_HEADS]
    ldr     w12, [x20, #LFM3_HDR_DIM]
    umulh   x9, x11, x10
    cbnz    x9, .lmi_bad
    mul     w11, w11, w10
    cmp     w11, w12
    b.ne    .lmi_bad
    ldr     w10, [x20, #LFM3_HDR_VOCAB_SIZE]
    cbz     w10, .lmi_bad
    ldr     w10, [x20, #LFM3_HDR_MAX_SEQ]
    cbz     w10, .lmi_bad
    mov     w11, #0x100000
    cmp     w10, w11
    b.hi    .lmi_bad
    /* eos ids must be in vocab */
    ldr     w11, [x20, #LFM3_HDR_VOCAB_SIZE]
    ldr     w10, [x20, #LFM3_HDR_EOS_1]
    cmp     w10, w11
    b.hs    .lmi_bad
    ldr     w10, [x20, #LFM3_HDR_EOS_2]
    cmp     w10, w11
    b.hs    .lmi_bad
    /* ht_mask must match fixed merge-table size (2^19 slots) */
    ldr     w10, [x20, #LFM3_HDR_HT_MASK]
    mov     w11, #0xFFFF
    movk    w11, #0x7, lsl #16       /* 0x0007FFFF */
    cmp     w10, w11
    b.ne    .lmi_bad
    /* rms_eps: positive finite */
    ldr     w10, [x20, #LFM3_HDR_RMS_EPS]
    cbz     w10, .lmi_bad
    tbnz    w10, #31, .lmi_bad
    mov     w12, #0x7F800000
    and     w11, w10, w12
    cmp     w11, w12
    b.eq    .lmi_bad
    /* rope_theta: positive finite */
    ldr     w10, [x20, #LFM3_HDR_ROPE_THETA]
    cbz     w10, .lmi_bad
    tbnz    w10, #31, .lmi_bad
    and     w11, w10, w12
    cmp     w11, w12
    b.eq    .lmi_bad
    /* flags: exact supported v7 set */
    ldr     w10, [x20, #LFM3_HDR_FLAGS]
    mov     w11, #79
    cmp     w10, w11
    b.ne    .lmi_bad
    ldr     x10, [x20, #LFM3_HDR_OFF_EMBED]
    cmp     x10, #128
    b.lo    .lmi_bad
    tst     x10, #63
    b.ne    .lmi_bad
    cmp     x10, x21
    b.hs    .lmi_bad
    ldr     x10, [x20, #LFM3_HDR_OFF_LAYERS]
    cmp     x10, #128
    b.lo    .lmi_bad
    tst     x10, #63
    b.ne    .lmi_bad
    cmp     x10, x21
    b.hs    .lmi_bad
    ldr     x10, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    cmp     x10, #128
    b.lo    .lmi_bad
    tst     x10, #63
    b.ne    .lmi_bad
    cmp     x10, x21
    b.hs    .lmi_bad
    ldr     x10, [x20, #LFM3_HDR_OFF_ROT]
    cmp     x10, #128
    b.lo    .lmi_bad
    tst     x10, #63
    b.ne    .lmi_bad
    cmp     x10, x21
    b.hs    .lmi_bad
    ldr     x10, [x20, #LFM3_HDR_OFF_TOKENIZER]
    cmp     x10, #128
    b.lo    .lmi_bad
    tst     x10, #63
    b.ne    .lmi_bad
    cmp     x10, x21
    b.hs    .lmi_bad
    ldr     x10, [x20, #LFM3_HDR_OFF_LM_HEAD]
    cbnz    x10, .lmi_bad
    stp     x20, x21, [x19, #CTX_MMAP_BASE]
    str     x20, [x19, #LFM3_CTX_MODEL_BASE]
    str     x21, [x19, #LFM3_CTX_MODEL_BYTES]
    mov     w9, #ARCH_LFM3
    str     w9, [x19, #LFM3_CTX_ARCH]
    ldr     w9, [x20, #LFM3_HDR_DIM]
    str     x9, [x19, #CTX_DIM]
    ldr     w9, [x20, #LFM3_HDR_HIDDEN_DIM]
    str     x9, [x19, #CTX_HIDDEN_DIM]
    ldr     w9, [x20, #LFM3_HDR_N_LAYERS]
    str     x9, [x19, #CTX_N_LAYERS]
    ldr     w9, [x20, #LFM3_HDR_N_HEADS]
    str     x9, [x19, #CTX_N_HEADS]
    ldr     w9, [x20, #LFM3_HDR_N_KV_HEADS]
    str     x9, [x19, #CTX_N_KV_HEADS]
    ldr     w9, [x20, #LFM3_HDR_HEAD_DIM]
    str     x9, [x19, #CTX_HEAD_DIM]
    ldr     w9, [x20, #LFM3_HDR_VOCAB_SIZE]
    str     x9, [x19, #CTX_VOCAB_SIZE]
    ldr     w9, [x20, #LFM3_HDR_MAX_SEQ]
    cbz     x22, 2f
    cmp     x22, x9
    b.hi    2f
    mov     x9, x22
2:
    str     x9, [x19, #CTX_MAX_SEQ]
    ldr     w9, [x20, #LFM3_HDR_EOS_1]
    str     x9, [x19, #CTX_EOS_1]
    ldr     w9, [x20, #LFM3_HDR_EOS_2]
    str     x9, [x19, #CTX_EOS_2]
    ldr     w9, [x20, #LFM3_HDR_RMS_EPS]
    str     w9, [x19, #CTX_RMS_EPS]
    ldr     w9, [x20, #LFM3_HDR_ROPE_THETA]
    str     w9, [x19, #CTX_ROPE_THETA]
    ldr     x9, [x19, #CTX_N_HEADS]
    ldr     x10, [x19, #CTX_HEAD_DIM]
    mul     x11, x9, x10
    umulh   x28, x9, x10
    cbnz    x28, .lmi_bad
    str     x11, [x19, #CTX_Q_DIM]
    ldr     x9, [x19, #CTX_N_KV_HEADS]
    mul     x11, x9, x10
    umulh   x28, x9, x10
    cbnz    x28, .lmi_bad
    str     x11, [x19, #CTX_KV_DIM]
    ldr     x9, [x20, #LFM3_HDR_OFF_EMBED]
    cmp     x9, x21
    b.hs    .lmi_bad
    /* embed end: vocab * q6k_row_bytes(dim) (linear Q6_K: dim + dim/16 + dim/128) */
    ldr     x10, [x19, #CTX_DIM]
    add     x11, x10, x10, lsr #4
    add     x11, x11, x10, lsr #7    /* row bytes */
    /* overflow impossible for validated dims, but keep guard shape */
    cbz     x11, .lmi_bad
    ldr     x12, [x19, #CTX_VOCAB_SIZE]
    umulh   x28, x11, x12
    cbnz    x28, .lmi_bad
    mul     x11, x11, x12            /* vocab * row bytes */
    adds    x11, x11, x9
    b.cs    .lmi_bad
    ldr     x12, [x20, #LFM3_HDR_OFF_LAYERS]
    cmp     x11, x12
    b.hi    .lmi_bad
    add     x9, x20, x9
    str     x9, [x19, #CTX_EMB_PTR]
    mov     x9, x12
    add     x9, x20, x9
    str     x9, [x19, #CTX_LAYERS_PTR]
    ldr     x9, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    cmp     x9, x12
    b.lo    .lmi_bad
    add     x9, x20, x9
    str     x9, [x19, #CTX_FINAL_NORM_PTR]
    /* final_norm end (dim*4) */
    ldr     x10, [x19, #CTX_DIM]
    lsl     x10, x10, #2
    add     x11, x9, x10
    sub     x11, x11, x20
    ldr     x12, [x20, #LFM3_HDR_OFF_ROT]
    cmp     x11, x12
    b.hi    .lmi_bad
    mov     x9, x12
    add     x9, x20, x9
    str     x9, [x19, #LFM3_CTX_OFF_ROT]
    ldr     w10, [x20, #LFM3_HDR_MAX_SEQ]
    ldr     x11, [x19, #CTX_HEAD_DIM]
    umulh   x28, x10, x11
    cbnz    x28, .lmi_bad
    mul     x10, x10, x11
    lsr     x28, x10, #62
    cbnz    x28, .lmi_bad
    lsl     x10, x10, #2              /* bytes per table */
    adds    x11, x9, x10
    b.cs    .lmi_bad
    add     x28, x11, x10             /* end of near table */
    sub     x28, x28, x20
    cmp     x28, x21
    b.hi    .lmi_bad
    str     x9, [x19, #LFM3_CTX_COS_FULL]
    str     x11, [x19, #LFM3_CTX_COS_NEAR]
    ldr     x9, [x20, #LFM3_HDR_OFF_TOKENIZER]
    ldr     x11, [x20, #LFM3_HDR_OFF_EMBED]
    cmp     x11, x9
    b.ls    .lmi_bad
    add     x23, x20, x9
    /* tokenizer table ranges (relative to tok header, bounded by embed) */
    sub     x28, x11, x9             /* max tok-relative end */
    ldr     x10, [x23, #LFM3_TOKH_B2T]
    cmp     x10, #64
    b.lo    .lmi_bad
    adds    x11, x10, #1024
    b.cs    .lmi_bad
    cmp     x11, x28
    b.hi    .lmi_bad
    /* b2t ids must be < vocab */
    add     x11, x23, x10
    ldr     w12, [x19, #CTX_VOCAB_SIZE]
    mov     x14, #256
.lmi_b2t_chk:
    ldr     w15, [x11], #4
    cmp     w15, w12
    b.hs    .lmi_bad
    subs    x14, x14, #1
    b.ne    .lmi_b2t_chk
    ldr     x10, [x23, #LFM3_TOKH_OFFSETS]
    cmp     x10, #64
    b.lo    .lmi_bad
    ldr     x12, [x19, #CTX_VOCAB_SIZE]
    add     x12, x12, #1
    lsl     x12, x12, #2
    adds    x11, x10, x12
    b.cs    .lmi_bad
    cmp     x11, x28
    b.hi    .lmi_bad
    /* string pool end: bytes_off + offsets[vocab] */
    ldr     x12, [x23, #LFM3_TOKH_BYTES]
    cmp     x12, #64
    b.lo    .lmi_bad
    ldr     x14, [x19, #CTX_VOCAB_SIZE]
    add     x13, x23, x10
    ldr     w14, [x13, x14, lsl #2]
    adds    x11, x12, x14
    b.cs    .lmi_bad
    cmp     x11, x28
    b.hi    .lmi_bad
    /* offsets must be monotonic; last <= bytes room */
    sub     x15, x28, x12            /* bytes room (tok-rel max - bytes_off) */
    ldr     w14, [x13]               /* prev = offsets[0] */
    mov     x11, #0
    ldr     x16, [x19, #CTX_VOCAB_SIZE]
.lmi_tok_offs:
    add     x11, x11, #1
    ldr     w17, [x13, x11, lsl #2]
    cmp     w17, w14
    b.lo    .lmi_bad
    mov     w14, w17
    cmp     x11, x16
    b.lo    .lmi_tok_offs
    cmp     x14, x15
    b.hi    .lmi_bad
    ldr     x13, [x19, #CTX_N_LAYERS]
    ldr     x14, [x19, #CTX_N_HEADS]
    ldr     x10, [x23, #LFM3_TOKH_HT]
    cmp     x10, #64
    b.lo    .lmi_bad
    mov     x12, #1
    lsl     x12, x12, #23            /* 2^19 * 16 bytes */
    adds    x11, x10, x12
    b.cs    .lmi_bad
    cmp     x11, x28
    b.hi    .lmi_bad
    /* HT merged ids must be < vocab for occupied slots */
    add     x11, x23, x10
    ldr     w12, [x19, #CTX_VOCAB_SIZE]
    mov     x14, #1
    lsl     x14, x14, #19            /* 524288 slots */
.lmi_ht_chk:
    ldr     w15, [x11, #12]          /* rank */
    cmn     w15, #1
    b.eq    .lmi_ht_next
    ldr     w15, [x11, #8]           /* merged id */
    cmp     w15, w12
    b.hs    .lmi_bad
    ldr     w15, [x11]               /* key low (right token) */
    cmp     w15, w12
    b.hs    .lmi_bad
    ldr     w15, [x11, #4]           /* key high (left token) */
    cmp     w15, w12
    b.hs    .lmi_bad
.lmi_ht_next:
    add     x11, x11, #16
    subs    x14, x14, #1
    b.ne    .lmi_ht_chk
    ldr     x10, [x23, #LFM3_TOKH_CLS]
    cmp     x10, #64
    b.lo    .lmi_bad
    adds    x11, x10, #32768
    b.cs    .lmi_bad
    cmp     x11, x28
    b.hi    .lmi_bad
    add     x10, x23, x10
    str     x10, [x19, #LFM3_CTX_TOK_CLS]
    ldr     x10, [x23, #LFM3_TOKH_VT]
    cmp     x10, #64
    b.lo    .lmi_bad
    mov     x12, #1
    lsl     x12, x12, #20            /* 2^18 * 4 bytes */
    adds    x11, x10, x12
    b.cs    .lmi_bad
    cmp     x11, x28
    b.hi    .lmi_bad
    add     x10, x23, x10
    str     x10, [x19, #LFM3_CTX_TOK_VT]
    /* VT ids must be < vocab or 0xFFFFFFFF (empty) */
    mov     x11, x10
    ldr     w12, [x19, #CTX_VOCAB_SIZE]
    mov     x14, #1
    lsl     x14, x14, #18            /* 262144 entries */
.lmi_vt_chk:
    ldr     w15, [x11], #4
    cmn     w15, #1
    b.eq    .lmi_vt_next
    cmp     w15, w12
    b.hs    .lmi_bad
.lmi_vt_next:
    subs    x14, x14, #1
    b.ne    .lmi_vt_chk
    /* arena: fixed buffers + per-layer KV/conv/meta (scan layer kinds) */
    ldr     x9, [x19, #CTX_DIM]
    ldr     x10, [x19, #CTX_HIDDEN_DIM]
    ldr     x11, [x19, #CTX_VOCAB_SIZE]
    ldr     x12, [x19, #CTX_MAX_SEQ]
    ldr     x13, [x19, #CTX_N_LAYERS]
    ldr     x14, [x19, #CTX_N_HEADS]
    ldr     x15, [x19, #CTX_N_KV_HEADS]
    ldr     x24, [x19, #CTX_HEAD_DIM]
    lsl     x25, x9, #2
    mov     x26, x25
    adds    x26, x26, x25
    b.cs    .lmi_bad
    adds    x26, x26, x25
    b.cs    .lmi_bad
    adds    x26, x26, x25
    b.cs    .lmi_bad
    lsl     x27, x10, #2
    adds    x26, x26, x27
    b.cs    .lmi_bad
    adds    x26, x26, x27
    b.cs    .lmi_bad
    lsl     x27, x11, #2
    adds    x26, x26, x27
    b.cs    .lmi_bad
    umulh   x28, x14, x12
    cbnz    x28, .lmi_bad
    mul     x27, x14, x12
    lsr     x28, x27, #62
    cbnz    x28, .lmi_bad
    lsl     x27, x27, #2
    adds    x26, x26, x27
    b.cs    .lmi_bad
    adds    x26, x26, x25
    b.cs    .lmi_bad
    umulh   x28, x15, x24
    cbnz    x28, .lmi_bad
    mul     x27, x15, x24
    lsr     x28, x27, #61
    cbnz    x28, .lmi_bad
    lsl     x27, x27, #3
    adds    x26, x26, x27
    b.cs    .lmi_bad
    /* scan layers for KV/conv sizes */
    ldr     x5, [x19, #CTX_LAYERS_PTR]
    mov     x6, x13                  /* layers remaining */
    /* x17 = q4 row bytes for dim */
    mov     x17, x9, lsr #1
    add     x17, x17, x9, lsr #4
    /* x21 = q4 row bytes for hidden */
    mov     x21, x10, lsr #1
    add     x21, x21, x10, lsr #4
    /* kv bytes per position per layer (K+V): n_kv*head_dim*2*2 */
    umulh   x28, x15, x24
    cbnz    x28, .lmi_bad
    mul     x22, x15, x24
    lsr     x28, x22, #62
    cbnz    x28, .lmi_bad
    lsl     x22, x22, #2             /* n_kv*head_dim*4 (K+V fp16) */
.lmi_scan:
    cbz     x6, .lmi_scan_done
    adds    x5, x5, #63
    b.cs    .lmi_bad
    and     x5, x5, #-64
    ldr     x28, [x19, #CTX_MMAP_BASE]
    ldr     x3, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    add     x28, x28, x3
    cmp     x5, x28
    b.hs    .lmi_bad
    add     x3, x5, #64
    cmp     x3, x28
    b.hi    .lmi_bad
    ldr     w8, [x5]
    cmp     w8, #KIND_CONV
    b.eq    .lmi_kind_ok
    cmp     w8, #KIND_FULL
    b.eq    .lmi_kind_ok
    cmp     w8, #KIND_NEAR
    b.ne    .lmi_bad
.lmi_kind_ok:
    add     x5, x5, #64              /* skip kind+pad */
    lsr     x28, x9, #62
    cbnz    x28, .lmi_bad
    lsl     x27, x9, #2              /* dim*4 */
    adds    x5, x5, x27               /* norm0 */
    b.cs    .lmi_bad
    adds    x5, x5, x27               /* norm1 */
    b.cs    .lmi_bad
    adds    x5, x5, x27               /* norm2 */
    b.cs    .lmi_bad
    adds    x5, x5, x27               /* norm3 */
    b.cs    .lmi_bad
    ldr     x28, [x19, #CTX_MMAP_BASE]
    ldr     x3, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    add     x28, x28, x3
    cmp     x5, x28
    b.hi    .lmi_bad
    cmp     w8, #KIND_CONV
    b.eq    .lmi_scan_conv
    /* attn: q_norm + k_norm */
    lsr     x28, x24, #62
    cbnz    x28, .lmi_bad
    lsl     x27, x24, #2             /* head_dim*4 */
    adds    x5, x5, x27
    b.cs    .lmi_bad
    adds    x5, x5, x27
    b.cs    .lmi_bad
    adds    x5, x5, #63
    b.cs    .lmi_bad
    and     x5, x5, #-64
    /* q proj [dim,dim] */
    umulh   x28, x9, x17
    cbnz    x28, .lmi_bad
    mul     x27, x9, x17
    adds    x5, x5, x27
    b.cs    .lmi_bad
    /* k proj [kv_dim,dim] */
    umulh   x28, x15, x24
    cbnz    x28, .lmi_bad
    mul     x27, x15, x24
    umulh   x28, x27, x17
    cbnz    x28, .lmi_bad
    mul     x27, x27, x17
    adds    x5, x5, x27
    b.cs    .lmi_bad
    /* v proj [kv_dim,dim] */
    umulh   x28, x15, x24
    cbnz    x28, .lmi_bad
    mul     x27, x15, x24
    umulh   x28, x27, x17
    cbnz    x28, .lmi_bad
    mul     x27, x27, x17
    adds    x5, x5, x27
    b.cs    .lmi_bad
    /* gate proj [n_heads,dim] */
    umulh   x28, x14, x17
    cbnz    x28, .lmi_bad
    mul     x27, x14, x17
    adds    x5, x5, x27
    b.cs    .lmi_bad
    ldr     x28, [x19, #CTX_MMAP_BASE]
    ldr     x3, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    add     x28, x28, x3
    cmp     x5, x28
    b.hi    .lmi_bad
    adds    x5, x5, #63
    b.cs    .lmi_bad
    and     x5, x5, #-64
    ldr     x28, [x19, #CTX_MMAP_BASE]
    ldr     x3, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    add     x28, x28, x3
    cmp     x5, x28
    b.hi    .lmi_bad
    /* out proj [dim,dim] */
    umulh   x28, x9, x17
    cbnz    x28, .lmi_bad
    mul     x27, x9, x17
    adds    x5, x5, x27
    b.cs    .lmi_bad
    /* kv size */
    mov     x27, x12                 /* cap = max_seq */
    cmp     w8, #KIND_NEAR
    b.ne    .lmi_scan_kv
    mov     x27, #LFM3_WINDOW
    add     x27, x27, #1
    cmp     x27, x12
    b.ls    .lmi_scan_kv
    mov     x27, x12
.lmi_scan_kv:
    umulh   x28, x27, x22
    cbnz    x28, .lmi_bad
    mul     x27, x27, x22            /* cap * n_kv*head_dim*4 */
    adds    x26, x26, x27
    b.cs    .lmi_bad
    b       .lmi_scan_ffn
.lmi_scan_conv:
    adds    x5, x5, #63
    b.cs    .lmi_bad
    and     x5, x5, #-64
    /* in_proj [3*dim,dim] */
    mov     x27, #3
    mul     x27, x27, x9
    umulh   x28, x27, x17
    cbnz    x28, .lmi_bad
    mul     x27, x27, x17
    adds    x5, x5, x27
    b.cs    .lmi_bad
    adds    x5, x5, #63
    b.cs    .lmi_bad
    and     x5, x5, #-64
    /* taps [TAPS,dim] f32 */
    mov     x27, #LFM3_TAPS
    umulh   x28, x27, x9
    cbnz    x28, .lmi_bad
    mul     x27, x27, x9
    lsr     x28, x27, #62
    cbnz    x28, .lmi_bad
    lsl     x27, x27, #2
    adds    x5, x5, x27
    b.cs    .lmi_bad
    adds    x5, x5, #63
    b.cs    .lmi_bad
    and     x5, x5, #-64
    /* out_proj [dim,dim] */
    umulh   x28, x9, x17
    cbnz    x28, .lmi_bad
    mul     x27, x9, x17
    adds    x5, x5, x27
    b.cs    .lmi_bad
    ldr     x28, [x19, #CTX_MMAP_BASE]
    ldr     x3, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    add     x28, x28, x3
    cmp     x5, x28
    b.hi    .lmi_bad
    /* conv state */
    mov     x27, #LFM3_TAPS
    add     x27, x27, #4
    umulh   x28, x27, x9
    cbnz    x28, .lmi_bad
    mul     x27, x27, x9
    lsr     x28, x27, #62
    cbnz    x28, .lmi_bad
    lsl     x27, x27, #2
    adds    x26, x26, x27
    b.cs    .lmi_bad
.lmi_scan_ffn:
    adds    x5, x5, #63
    b.cs    .lmi_bad
    and     x5, x5, #-64
    /* ffn_gate [hidden,dim] */
    umulh   x28, x10, x17
    cbnz    x28, .lmi_bad
    mul     x27, x10, x17
    adds    x5, x5, x27
    b.cs    .lmi_bad
    /* ffn_up [hidden,dim] */
    adds    x5, x5, x27
    b.cs    .lmi_bad
    adds    x5, x5, #63
    b.cs    .lmi_bad
    and     x5, x5, #-64
    ldr     x28, [x19, #CTX_MMAP_BASE]
    ldr     x3, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    add     x28, x28, x3
    cmp     x5, x28
    b.hi    .lmi_bad
    /* ffn_down [dim,hidden] */
    umulh   x28, x9, x21
    cbnz    x28, .lmi_bad
    mul     x27, x9, x21
    adds    x5, x5, x27
    b.cs    .lmi_bad
    ldr     x28, [x19, #CTX_MMAP_BASE]
    ldr     x3, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    add     x28, x28, x3
    cmp     x5, x28
    b.hi    .lmi_bad
    sub     x6, x6, #1
    b       .lmi_scan
.lmi_scan_done:
    /* layers must end exactly at final_norm */
    ldr     x28, [x19, #CTX_MMAP_BASE]
    ldr     x3, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    add     x28, x28, x3
    cmp     x5, x28
    b.ne    .lmi_bad
    /* layer meta */
    mov     x27, #LFM3_LM_SIZE
    mul     x27, x27, x13
    adds    x26, x26, x27
    b.cs    .lmi_bad
    /* alignment slack (per-layer alignment, up to 256 layers) */
    add     x26, x26, #16384
    /* Q8 scratch for matmul_q4_0 input (hidden_dim + hidden_dim/8) */
    add     x26, x26, #65536
    /* 2nd token buffers for 2-tok prefill: x,xb,q,att_out (4*dim*4) + gate,up (2*hidden*4) + k1,v1 (2*kv_dim*4) + xq (65536) */
    ldr     x27, [x19, #CTX_DIM]
    lsl     x27, x27, #4            /* 4*dim*4 */
    adds    x26, x26, x27
    b.cs    .lmi_bad
    ldr     x27, [x19, #CTX_HIDDEN_DIM]
    lsl     x27, x27, #3            /* 2*hidden*4 */
    adds    x26, x26, x27
    b.cs    .lmi_bad
    ldr     x27, [x19, #CTX_N_KV_HEADS]
    ldr     x28, [x19, #CTX_HEAD_DIM]
    mul     x27, x27, x28
    lsl     x27, x27, #3            /* 2*kv_dim*4 */
    adds    x26, x26, x27
    b.cs    .lmi_bad
    ldr     x27, [x19, #CTX_DIM]
    add     x27, x27, x27, lsl #1
    lsl     x27, x27, #2            /* 3*dim*4 conv1 */
    adds    x26, x26, x27
    b.cs    .lmi_bad
    add     x26, x26, #65536
    /* Four independent X, XB, output, gate, up and quantization buffers. */
    ldr     x27, [x19, #CTX_DIM]
    add     x27, x27, x27, lsl #1
    adds    x26, x26, x27, lsl #4
    b.cs    .lmi_bad
    ldr     x27, [x19, #CTX_HIDDEN_DIM]
    adds    x26, x26, x27, lsl #5
    b.cs    .lmi_bad
    add     x26, x26, #262144
    /* Four convolution projections and attention K/V lane buffers. */
    ldr     x27, [x19, #CTX_DIM]
    add     x27, x27, x27, lsl #1
    adds    x26, x26, x27, lsl #4
    b.cs    .lmi_bad
    ldr     x27, [x19, #CTX_N_KV_HEADS]
    ldr     x28, [x19, #CTX_HEAD_DIM]
    mul     x27, x27, x28
    ldr     x28, [x19, #CTX_N_HEADS]
    cmp     x27, x28
    csel    x28, x27, x28, hs
    adds    x27, x27, x28
    b.cs    .lmi_bad
    adds    x26, x26, x27, lsl #4
    b.cs    .lmi_bad
    add     x26, x26, #63
    and     x26, x26, #-64
    /* sanity: reject obviously overflowed/too-small arena */
    cbz     x26, .lmi_bad
    lsr     x27, x26, #40
    cbnz    x27, .lmi_bad
    str     x26, [x19, #CTX_ARENA_SIZE]
    mov     x0, x26
    bl      sys_mmap_anon
    cmp     x0, #0
    b.le    .lmi_oom
    str     x0, [x19, #CTX_ARENA_BASE]
    mov     x28, x0
    ldr     x9, [x19, #CTX_DIM]
    lsl     x25, x9, #2
    str     x28, [x19, #CTX_BUF_X]
    add     x28, x28, x25
    str     x28, [x19, #CTX_BUF_XB]
    add     x28, x28, x25
    str     x28, [x19, #CTX_BUF_Q]
    add     x28, x28, x25
    str     x28, [x19, #CTX_BUF_ATT_OUT]
    add     x28, x28, x25
    ldr     x10, [x19, #CTX_HIDDEN_DIM]
    lsl     x27, x10, #2
    str     x28, [x19, #CTX_BUF_GATE]
    add     x28, x28, x27
    str     x28, [x19, #CTX_BUF_UP]
    add     x28, x28, x27
    /* BUF_XQ: Q8_0 scratch (sized for hidden_dim) */
    str     x28, [x19, #CTX_BUF_XQ]
    add     x28, x28, #65536
    ldr     x11, [x19, #CTX_VOCAB_SIZE]
    lsl     x27, x11, #2
    str     x28, [x19, #CTX_BUF_LOGITS]
    add     x28, x28, x27
    ldr     x14, [x19, #CTX_N_HEADS]
    ldr     x12, [x19, #CTX_MAX_SEQ]
    mul     x27, x14, x12
    lsl     x27, x27, #2
    str     x28, [x19, #CTX_BUF_ATT_SCR]
    add     x28, x28, x27
    str     x28, [x19, #CTX_BUF_K]
    add     x28, x28, x25
    ldr     x15, [x19, #CTX_N_KV_HEADS]
    ldr     x24, [x19, #CTX_HEAD_DIM]
    mul     x27, x15, x24
    lsl     x27, x27, #2
    str     x28, [x19, #LFM3_CTX_WORK_A]
    add     x28, x28, x27
    str     x28, [x19, #LFM3_CTX_WORK_B]
    add     x28, x28, x27
    /* 2nd token buffers (prefill batching) */
    ldr     x9, [x19, #CTX_DIM]
    lsl     x25, x9, #2
    adrp    x27, lfm3_buf_x1
    add     x27, x27, :lo12:lfm3_buf_x1
    str     x28, [x27]
    add     x28, x28, x25
    adrp    x27, lfm3_buf_xb1
    add     x27, x27, :lo12:lfm3_buf_xb1
    str     x28, [x27]
    add     x28, x28, x25
    adrp    x27, lfm3_buf_q1
    add     x27, x27, :lo12:lfm3_buf_q1
    str     x28, [x27]
    add     x28, x28, x25
    adrp    x27, lfm3_buf_att1
    add     x27, x27, :lo12:lfm3_buf_att1
    str     x28, [x27]
    add     x28, x28, x25
    /* k1/v1 (kv_dim) */
    ldr     x9, [x19, #CTX_N_KV_HEADS]
    ldr     x10, [x19, #CTX_HEAD_DIM]
    mul     x9, x9, x10
    lsl     x9, x9, #2
    adrp    x27, lfm3_buf_k1
    add     x27, x27, :lo12:lfm3_buf_k1
    str     x28, [x27]
    add     x28, x28, x9
    adrp    x27, lfm3_buf_v1
    add     x27, x27, :lo12:lfm3_buf_v1
    str     x28, [x27]
    add     x28, x28, x9
    /* conv1 (3*dim) */
    ldr     x9, [x19, #CTX_DIM]
    add     x9, x9, x9, lsl #1
    lsl     x9, x9, #2
    adrp    x27, lfm3_buf_conv1
    add     x27, x27, :lo12:lfm3_buf_conv1
    str     x28, [x27]
    add     x28, x28, x9
    ldr     x10, [x19, #CTX_HIDDEN_DIM]
    lsl     x27, x10, #2
    adrp    x10, lfm3_buf_gate1
    add     x10, x10, :lo12:lfm3_buf_gate1
    str     x28, [x10]
    add     x28, x28, x27
    adrp    x10, lfm3_buf_up1
    add     x10, x10, :lo12:lfm3_buf_up1
    str     x28, [x10]
    add     x28, x28, x27
    adrp    x10, lfm3_buf_xq1
    add     x10, x10, :lo12:lfm3_buf_xq1
    str     x28, [x10]
    add     x28, x28, #65536
    /* Each pointer table has four independent lane buffers. */
    adrl    x11, lfm3_4_x
    adrl    x12, lfm3_4_xb
    adrl    x13, lfm3_4_out
    adrl    x14, lfm3_4_gate
    adrl    x15, lfm3_4_up
    adrl    x16, lfm3_4_xq
    ldr     x9, [x19, #CTX_DIM]
    lsl     x9, x9, #2
    ldr     x10, [x19, #CTX_HIDDEN_DIM]
    lsl     x10, x10, #2
    mov     x17, #0
.lmi_4_buffers:
    str     x28, [x11, x17, lsl #3]
    add     x28, x28, x9
    str     x28, [x12, x17, lsl #3]
    add     x28, x28, x9
    str     x28, [x13, x17, lsl #3]
    add     x28, x28, x9
    str     x28, [x14, x17, lsl #3]
    add     x28, x28, x10
    str     x28, [x15, x17, lsl #3]
    add     x28, x28, x10
    str     x28, [x16, x17, lsl #3]
    add     x28, x28, #65536
    add     x17, x17, #1
    cmp     x17, #4
    b.lo    .lmi_4_buffers
    adrl    x11, lfm3_4_conv
    adrl    x12, lfm3_4_att_k
    adrl    x13, lfm3_4_att_v
    ldr     x9, [x19, #CTX_DIM]
    add     x9, x9, x9, lsl #1
    lsl     x9, x9, #2
    ldr     x10, [x19, #CTX_N_KV_HEADS]
    ldr     x14, [x19, #CTX_HEAD_DIM]
    mul     x10, x10, x14
    ldr     x14, [x19, #CTX_N_HEADS]
    cmp     x10, x14
    csel    x14, x10, x14, hs
    lsl     x10, x10, #2
    lsl     x14, x14, #2
    mov     x17, #0
.lmi_4_operator_buffers:
    str     x28, [x11, x17, lsl #3]
    add     x28, x28, x9
    str     x28, [x12, x17, lsl #3]
    add     x28, x28, x14
    str     x28, [x13, x17, lsl #3]
    add     x28, x28, x10
    add     x17, x17, #1
    cmp     x17, #4
    b.lo    .lmi_4_operator_buffers
    ldr     x13, [x19, #CTX_N_LAYERS]
    /* layer meta block */
    mov     x27, #LFM3_LM_SIZE
    mul     x27, x27, x13
    str     x28, [x19, #LFM3_CTX_LAYER_META]
    adds    x28, x28, x27
    b.cs    .lmi_bad
    /* dynamic cursor for per-layer conv/KV allocations */
    str     x28, [x19, #LFM3_CTX_CONV_STATE]   /* reuse field as alloc cursor */
    /* fixed+meta layout must fit arena */
    ldr     x27, [x19, #CTX_ARENA_BASE]
    ldr     x11, [x19, #CTX_ARENA_SIZE]
    add     x27, x27, x11
    cmp     x28, x27
    b.hi    .lmi_bad
    /* --- walk layers to fill metadata --- */
    ldr     x5, [x19, #CTX_LAYERS_PTR]   /* cursor */
    ldr     x6, [x19, #LFM3_CTX_LAYER_META]
    ldr     x7, [x19, #CTX_N_LAYERS]
    ldr     x12, [x19, #CTX_DIM]
    ldr     x13, [x19, #CTX_HIDDEN_DIM]
    ldr     x14, [x19, #CTX_N_HEADS]
    ldr     x15, [x19, #CTX_N_KV_HEADS]
    ldr     x16, [x19, #CTX_HEAD_DIM]
    /* x17 = q4 row bytes for dim = dim/2 + dim/16 */
    mov     x17, x12, lsr #1
    add     x17, x17, x12, lsr #4
    /* x21 = q4 row bytes for hidden = hidden/2 + hidden/16 */
    mov     x21, x13, lsr #1
    add     x21, x21, x13, lsr #4
    ldr     x3, [x19, #LFM3_CTX_CONV_STATE]  /* conv state cursor */
    mov     x4, #0                       /* layer index */
.lmi_layer:
    cmp     x4, x7
    b.hs    .lmi_layers_done
    /* align cursor to 64 */
    adds    x5, x5, #63
    b.cs    .lmi_bad
    and     x5, x5, #-64
    mov     x8, x6                       /* meta record */
    ldr     w9, [x5]                     /* kind */
    str     w9, [x8, #LFM3_LM_KIND]
    str     wzr, [x8, #LFM3_LM_FLAGS]
    add     x10, x5, #64                 /* norms base */
    str     x10, [x8, #LFM3_LM_NORM0]
    lsl     x11, x12, #2                 /* dim*4 */
    adds    x10, x10, x11
    b.cs    .lmi_bad
    str     x10, [x8, #LFM3_LM_NORM1]
    adds    x10, x10, x11
    b.cs    .lmi_bad
    str     x10, [x8, #LFM3_LM_NORM2]
    adds    x10, x10, x11
    b.cs    .lmi_bad
    str     x10, [x8, #LFM3_LM_NORM3]
    adds    x10, x10, x11
    b.cs    .lmi_bad                /* end of norms */
    cmp     w9, #KIND_CONV
    b.eq    .lmi_conv
    /* attention: q_norm, k_norm */
    str     x10, [x8, #LFM3_LM_W0]       /* q_norm ptr */
    lsl     x11, x16, #2                 /* head_dim*4 */
    adds    x10, x10, x11
    b.cs    .lmi_bad
    str     x10, [x8, #LFM3_LM_W1]       /* k_norm ptr */
    adds    x10, x10, x11
    b.cs    .lmi_bad
    adds    x10, x10, #63
    b.cs    .lmi_bad
    and     x10, x10, #-64
    /* q proj [dim, dim] */
    str     x10, [x8, #LFM3_LM_W2]
    mul     x11, x12, x17
    adds    x10, x10, x11
    b.cs    .lmi_bad
    /* k proj [kv_dim, dim] */
    str     x10, [x8, #LFM3_LM_W3]
    mul     x11, x15, x16
    mul     x11, x11, x17
    adds    x10, x10, x11
    b.cs    .lmi_bad
    /* v proj [kv_dim, dim] */
    str     x10, [x8, #LFM3_LM_W4]
    mul     x11, x15, x16
    mul     x11, x11, x17
    adds    x10, x10, x11
    b.cs    .lmi_bad
    /* gate proj [n_heads, dim] */
    str     x10, [x8, #LFM3_LM_CONV_STATE] /* temp store gate ptr */
    mul     x11, x14, x17
    adds    x10, x10, x11
    b.cs    .lmi_bad
    adds    x10, x10, #63
    b.cs    .lmi_bad
    and     x10, x10, #-64
    /* out proj [dim, dim] */
    str     x10, [x8, #LFM3_LM_OUT_PROJ] /* temp store out ptr */
    mul     x11, x12, x17
    adds    x10, x10, x11
    b.cs    .lmi_bad
    /* per-layer KV cache */
    ldr     x11, [x19, #CTX_MAX_SEQ]
    cmp     w9, #KIND_NEAR
    b.ne    .lmi_attn_kv_cap
    mov     x11, #LFM3_WINDOW
    add     x11, x11, #1
    ldr     x27, [x19, #CTX_MAX_SEQ]
    cmp     x11, x27
    b.ls    .lmi_attn_kv_cap
    mov     x11, x27
.lmi_attn_kv_cap:
    str     x11, [x8, #LFM3_LM_KV_CAP]
    /* K cache */
    str     x3, [x8, #LFM3_LM_K_CACHE]
    mul     x27, x15, x16            /* n_kv * head_dim */
    mul     x27, x27, x11            /* * cap */
    lsl     x27, x27, #1             /* fp16 bytes */
    adds    x3, x3, x27
    b.cs    .lmi_bad
    /* V cache */
    str     x3, [x8, #LFM3_LM_V_CACHE]
    adds    x3, x3, x27
    b.cs    .lmi_bad
    adds    x3, x3, #63
    b.cs    .lmi_bad
    and     x3, x3, #-64
    b       .lmi_ffn
.lmi_conv:
    adds    x10, x10, #63
    b.cs    .lmi_bad
    and     x10, x10, #-64
    /* in_proj [3*dim, dim] */
    str     x10, [x8, #LFM3_LM_W0]
    mov     x11, #3
    mul     x11, x11, x12
    mul     x11, x11, x17
    adds    x10, x10, x11
    b.cs    .lmi_bad
    adds    x10, x10, #63
    b.cs    .lmi_bad
    and     x10, x10, #-64
    /* taps [TAPS, dim] f32 */
    str     x10, [x8, #LFM3_LM_W1]
    mov     x11, #LFM3_TAPS
    mul     x11, x11, x12
    lsl     x11, x11, #2
    adds    x10, x10, x11
    b.cs    .lmi_bad
    adds    x10, x10, #63
    b.cs    .lmi_bad
    and     x10, x10, #-64
    /* out_proj [dim, dim] */
    str     x10, [x8, #LFM3_LM_W2]
    mul     x11, x12, x17
    adds    x10, x10, x11
    b.cs    .lmi_bad
    /* conv runtime state */
    str     x3, [x8, #LFM3_LM_CONV_STATE]
    mov     x11, #LFM3_TAPS
    add     x11, x11, #4
    mul     x11, x11, x12
    lsl     x11, x11, #2
    adds    x3, x3, x11
    b.cs    .lmi_bad
    adds    x3, x3, #63
    b.cs    .lmi_bad
    and     x3, x3, #-64
.lmi_ffn:
    adds    x10, x10, #63
    b.cs    .lmi_bad
    and     x10, x10, #-64
    /* ffn_gate [hidden, dim] */
    str     x10, [x8, #LFM3_LM_FFN_GATE]
    mul     x11, x13, x17
    adds    x10, x10, x11
    b.cs    .lmi_bad
    /* ffn_up [hidden, dim] */
    str     x10, [x8, #LFM3_LM_FFN_UP]
    mul     x11, x13, x17
    adds    x10, x10, x11
    b.cs    .lmi_bad
    adds    x10, x10, #63
    b.cs    .lmi_bad
    and     x10, x10, #-64
    /* ffn_down [dim, hidden] */
    str     x10, [x8, #LFM3_LM_FFN_DOWN]
    mul     x11, x12, x21
    adds    x10, x10, x11
    b.cs    .lmi_bad
    str     x10, [x8, #LFM3_LM_NEXT]     /* next layer start (unaligned; loop aligns) */
    add     x6, x6, #LFM3_LM_SIZE
    mov     x5, x10
    add     x4, x4, #1
    b       .lmi_layer
.lmi_layers_done:
    /* arena cursor must be within allocation */
    ldr     x28, [x19, #CTX_ARENA_BASE]
    ldr     x27, [x19, #CTX_ARENA_SIZE]
    add     x28, x28, x27
    cmp     x3, x28
    b.hi    .lmi_bad
    /* file cursor must match scanned end */
    ldr     x28, [x19, #CTX_MMAP_BASE]
    ldr     x27, [x20, #LFM3_HDR_OFF_FINAL_NORM]
    add     x28, x28, x27
    cmp     x5, x28
    b.ne    .lmi_bad
    mov     x0, #0
.lmi_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret
.lmi_bad:
    adrl    x1, lfm3_bad_hdr
    adrl    x2, g_model_err
    str     x1, [x2]
    mov     x0, #-22
    b       .lmi_ret
.lmi_oom:
    adrl    x1, lfm3_oom
    adrl    x2, g_model_err
    str     x1, [x2]
    mov     x0, #-12
    b       .lmi_ret

/* W, four input pointers, four output pointers, rows, cols in x0..x4. */
lfm3_q4_matmul_4:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    adrl    x24, lfm3_4_xq
    mov     x25, #0
.l4_quantize:
    ldr     x0, [x20, x25, lsl #3]
    mov     x1, x23
    ldr     x2, [x24, x25, lsl #3]
    bl      quantize_x_q8_0
    add     x25, x25, #1
    cmp     x25, #4
    b.lo    .l4_quantize
    sub     sp, sp, #32
    stp     x22, x23, [sp]
    mov     x9, #1
    str     x9, [sp, #16]
    ldr     x9, [x21, #24]
    str     x9, [sp, #24]
    mov     x0, x19
    ldp     x1, x2, [x24]
    ldp     x3, x4, [x24, #16]
    ldp     x5, x6, [x21]
    ldr     x7, [x21, #16]
    bl      matmul_q4_0_4tok
    add     sp, sp, #32
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret

/* lfm3_q4_matmul_2(W=x0, x0_f32=x1, x1_f32=x2, out0=x3, out1=x4, rows=x5, cols=x6)
 * Quantizes both activations and calls matmul_q4_0_2tok (weight-stationary).
 */
lfm3_q4_matmul_2:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x0                 /* W */
    mov     x20, x1                 /* x0 */
    mov     x21, x2                 /* x1 */
    mov     x22, x3                 /* out0 */
    mov     x23, x4                 /* out1 */
    mov     x24, x5                 /* rows */
    mov     x25, x6                 /* cols */
    adrl    x26, g_ctx
    /* quantize x0 -> BUF_XQ */
    mov     x0, x20
    mov     x1, x25
    ldr     x2, [x26, #CTX_BUF_XQ]
    bl      quantize_x_q8_0
    /* quantize x1 -> lfm3_buf_xq1 */
    mov     x0, x21
    mov     x1, x25
    adrp    x2, lfm3_buf_xq1
    add     x2, x2, :lo12:lfm3_buf_xq1
    ldr     x2, [x2]
    bl      quantize_x_q8_0
    /* matmul_2tok */
    mov     x0, x19
    ldr     x1, [x26, #CTX_BUF_XQ]
    adrp    x2, lfm3_buf_xq1
    add     x2, x2, :lo12:lfm3_buf_xq1
    ldr     x2, [x2]
    mov     x3, x22
    mov     x4, x23
    mov     x5, x24
    mov     x6, x25
    mov     x7, #1                  /* fp16_scales */
    bl      matmul_q4_0_2tok
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

/* lfm3_q4_matmul(W=x0, x_f32=x1, out=x2, rows=x3, cols=x4)
 * Quantizes x_f32 to Q8_0 scratch then calls matmul_q4_0.
 */
lfm3_q4_matmul:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    adrl    x24, g_ctx
    mov     x0, x20
    mov     x1, x23
    ldr     x2, [x24, #CTX_BUF_XQ]
    bl      quantize_x_q8_0
    mov     x0, x19
    ldr     x1, [x24, #CTX_BUF_XQ]
    mov     x2, x21
    mov     x3, x22
    mov     x4, x23
    bl      matmul_q4_0
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret



/* ---- lfm3_forward_2tok(ctx=x0, tok0=x1, pos=x2, compute_logits=x3, tok1=x4) ----
 * Prefill 2 tokens: ops sequential (stateful), FFN matmuls batched (weight-stationary).
 */
    .globl lfm3_forward_2tok
lfm3_forward_2tok:
    stp     x29, x30, [sp, #-160]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    str     x4, [sp, #96]               /* tok1 */
    str     x3, [sp, #104]              /* compute_logits */
    mov     x22, x0                     /* ctx */
    mov     x19, x1                     /* tok0 */
    mov     x20, x2                     /* pos */

    /* embed tok0 -> X */
    ldr     x23, [x22, #CTX_EMB_PTR]
    ldr     x24, [x22, #CTX_DIM]
    add     x9, x24, x24, lsr #4
    add     x9, x9, x24, lsr #7
    mul     x10, x9, x19
    add     x0, x23, x10
    ldr     x1, [x22, #CTX_BUF_X]
    mov     x2, x24
    bl      emb_row_q6k
    /* embed tok1 -> X1 */
    ldr     x23, [x22, #CTX_EMB_PTR]
    ldr     x24, [x22, #CTX_DIM]
    add     x9, x24, x24, lsr #4
    add     x9, x9, x24, lsr #7
    ldr     x4, [sp, #96]
    mul     x10, x9, x4
    add     x0, x23, x10
    adrp    x1, lfm3_buf_x1
    add     x1, x1, :lo12:lfm3_buf_x1
    ldr     x1, [x1]
    mov     x2, x24
    bl      emb_row_q6k

    /* layer loop */
    mov     x25, #0
.l2_layer:
    ldr     x24, [x22, #CTX_N_LAYERS]
    cmp     x25, x24
    b.hs    .l2_layers_done
    ldr     x23, [x22, #LFM3_CTX_LAYER_META]
    mov     x9, #LFM3_LM_SIZE
    mul     x9, x25, x9
    add     x26, x23, x9

    /* --- operator --- */
    ldr     w9, [x26, #LFM3_LM_KIND]
    cmp     w9, #KIND_CONV
    b.eq    .l2_conv
    /* ---- attention batched projections ---- */
    /* norm0 tok0 */
    ldr     x0, [x22, #CTX_BUF_XB]
    ldr     x1, [x22, #CTX_BUF_X]
    ldr     x2, [x26, #LFM3_LM_NORM0]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    /* norm0 tok1 */
    adrp    x0, lfm3_buf_xb1
    add     x0, x0, :lo12:lfm3_buf_xb1
    ldr     x0, [x0]
    adrp    x1, lfm3_buf_x1
    add     x1, x1, :lo12:lfm3_buf_x1
    ldr     x1, [x1]
    ldr     x2, [x26, #LFM3_LM_NORM0]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    /* Q batched: q0->BUF_Q, q1->buf_q1 */
    ldr     x0, [x26, #LFM3_LM_W2]
    ldr     x1, [x22, #CTX_BUF_XB]
    adrp    x2, lfm3_buf_xb1
    add     x2, x2, :lo12:lfm3_buf_xb1
    ldr     x2, [x2]
    ldr     x3, [x22, #CTX_BUF_Q]
    adrp    x4, lfm3_buf_q1
    add     x4, x4, :lo12:lfm3_buf_q1
    ldr     x4, [x4]
    ldr     x5, [x22, #CTX_DIM]
    ldr     x6, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul_2
    /* K batched: k0->WORK_A, k1->buf_k1 */
    ldr     x0, [x26, #LFM3_LM_W3]
    ldr     x1, [x22, #CTX_BUF_XB]
    adrp    x2, lfm3_buf_xb1
    add     x2, x2, :lo12:lfm3_buf_xb1
    ldr     x2, [x2]
    ldr     x3, [x22, #LFM3_CTX_WORK_A]
    adrp    x4, lfm3_buf_k1
    add     x4, x4, :lo12:lfm3_buf_k1
    ldr     x4, [x4]
    ldr     x5, [x22, #CTX_KV_DIM]
    ldr     x6, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul_2
    /* V batched: v0->WORK_B, v1->buf_v1 */
    ldr     x0, [x26, #LFM3_LM_W4]
    ldr     x1, [x22, #CTX_BUF_XB]
    adrp    x2, lfm3_buf_xb1
    add     x2, x2, :lo12:lfm3_buf_xb1
    ldr     x2, [x2]
    ldr     x3, [x22, #LFM3_CTX_WORK_B]
    adrp    x4, lfm3_buf_v1
    add     x4, x4, :lo12:lfm3_buf_v1
    ldr     x4, [x4]
    ldr     x5, [x22, #CTX_KV_DIM]
    ldr     x6, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul_2

    /* --- tok0: qk norm / rope / kv_store / attn_core --- */
    /* QK norm q0 */
    ldr     x23, [x22, #CTX_BUF_Q]
    ldr     x24, [x22, #CTX_N_HEADS]
    ldr     x27, [x22, #CTX_HEAD_DIM]
    lsl     x28, x27, #2
.l2_qn0:
    mov     x0, x23
    mov     x1, x23
    ldr     x2, [x26, #LFM3_LM_W0]
    mov     x3, x27
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x23, x23, x28
    subs    x24, x24, #1
    b.ne    .l2_qn0
    /* K norm k0 */
    ldr     x23, [x22, #LFM3_CTX_WORK_A]
    ldr     x24, [x22, #CTX_N_KV_HEADS]
    ldr     x27, [x22, #CTX_HEAD_DIM]
    lsl     x28, x27, #2
.l2_kn0:
    mov     x0, x23
    mov     x1, x23
    ldr     x2, [x26, #LFM3_LM_W1]
    mov     x3, x27
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x23, x23, x28
    subs    x24, x24, #1
    b.ne    .l2_kn0
    /* RoPE q0,k0 */
    mov     x0, x22
    ldr     x1, [x22, #CTX_BUF_Q]
    ldr     x2, [x22, #CTX_N_HEADS]
    mov     x3, x20
    ldr     w4, [x26, #LFM3_LM_KIND]
    bl      lfm3_rope
    mov     x0, x22
    ldr     x1, [x22, #LFM3_CTX_WORK_A]
    ldr     x2, [x22, #CTX_N_KV_HEADS]
    mov     x3, x20
    ldr     w4, [x26, #LFM3_LM_KIND]
    bl      lfm3_rope
    /* KV store tok0 (K=WORK_A, V=WORK_B) */
    mov     x0, x22
    mov     x1, x26
    mov     x2, x20
    bl      lfm3_kv_store
    /* attn core tok0: Q=BUF_Q -> ATT_OUT */
    mov     x0, x22
    mov     x1, x26
    mov     x2, x20
    ldr     w3, [x26, #LFM3_LM_KIND]
    bl      lfm3_attn_core

    /* --- tok1: qk norm / rope / kv_store / attn_core --- */
    /* QK norm q1 */
    adrp    x23, lfm3_buf_q1
    add     x23, x23, :lo12:lfm3_buf_q1
    ldr     x23, [x23]
    ldr     x24, [x22, #CTX_N_HEADS]
    ldr     x27, [x22, #CTX_HEAD_DIM]
    lsl     x28, x27, #2
.l2_qn1:
    mov     x0, x23
    mov     x1, x23
    ldr     x2, [x26, #LFM3_LM_W0]
    mov     x3, x27
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x23, x23, x28
    subs    x24, x24, #1
    b.ne    .l2_qn1
    /* K norm k1 */
    adrp    x23, lfm3_buf_k1
    add     x23, x23, :lo12:lfm3_buf_k1
    ldr     x23, [x23]
    ldr     x24, [x22, #CTX_N_KV_HEADS]
    ldr     x27, [x22, #CTX_HEAD_DIM]
    lsl     x28, x27, #2
.l2_kn1:
    mov     x0, x23
    mov     x1, x23
    ldr     x2, [x26, #LFM3_LM_W1]
    mov     x3, x27
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x23, x23, x28
    subs    x24, x24, #1
    b.ne    .l2_kn1
    /* RoPE q1,k1 (pos+1) */
    mov     x0, x22
    adrp    x1, lfm3_buf_q1
    add     x1, x1, :lo12:lfm3_buf_q1
    ldr     x1, [x1]
    ldr     x2, [x22, #CTX_N_HEADS]
    add     x3, x20, #1
    ldr     w4, [x26, #LFM3_LM_KIND]
    bl      lfm3_rope
    mov     x0, x22
    adrp    x1, lfm3_buf_k1
    add     x1, x1, :lo12:lfm3_buf_k1
    ldr     x1, [x1]
    ldr     x2, [x22, #CTX_N_KV_HEADS]
    add     x3, x20, #1
    ldr     w4, [x26, #LFM3_LM_KIND]
    bl      lfm3_rope
    /* KV store tok1: swap K/V pointers to k1/v1 */
    ldr     x9, [x22, #LFM3_CTX_WORK_A]   /* save k0 */
    ldr     x10, [x22, #LFM3_CTX_WORK_B]  /* save v0 */
    str     x9, [sp, #112]
    str     x10, [sp, #120]
    adrp    x11, lfm3_buf_k1
    add     x11, x11, :lo12:lfm3_buf_k1
    ldr     x11, [x11]
    adrp    x12, lfm3_buf_v1
    add     x12, x12, :lo12:lfm3_buf_v1
    ldr     x12, [x12]
    str     x11, [x22, #LFM3_CTX_WORK_A]
    str     x12, [x22, #LFM3_CTX_WORK_B]
    mov     x0, x22
    mov     x1, x26
    add     x2, x20, #1
    bl      lfm3_kv_store
    /* restore K/V pointers */
    ldr     x9, [sp, #112]
    ldr     x10, [sp, #120]
    str     x9, [x22, #LFM3_CTX_WORK_A]
    str     x10, [x22, #LFM3_CTX_WORK_B]
    /* attn core tok1: swap Q to q1, output to att1 */
    ldr     x9, [x22, #CTX_BUF_Q]
    ldr     x10, [x22, #CTX_BUF_ATT_OUT]
    str     x9, [sp, #112]
    str     x10, [sp, #120]
    adrp    x11, lfm3_buf_q1
    add     x11, x11, :lo12:lfm3_buf_q1
    ldr     x11, [x11]
    adrp    x12, lfm3_buf_att1
    add     x12, x12, :lo12:lfm3_buf_att1
    ldr     x12, [x12]
    str     x11, [x22, #CTX_BUF_Q]
    str     x12, [x22, #CTX_BUF_ATT_OUT]
    mov     x0, x22
    mov     x1, x26
    add     x2, x20, #1
    ldr     w3, [x26, #LFM3_LM_KIND]
    bl      lfm3_attn_core

    /* gate proj tok0 (small: n_heads rows) */
    ldr     x0, [x26, #LFM3_LM_CONV_STATE] /* gate_proj weight */
    ldr     x1, [x22, #CTX_BUF_XB]
    ldr     x2, [x22, #LFM3_CTX_WORK_A]
    ldr     x3, [x22, #CTX_N_HEADS]
    ldr     x4, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul
    /* apply gate0 to tok0 attn output (original ATT_OUT, saved at [sp,#120]) */
    ldr     x9, [sp, #120]                 /* tok0 att_out ptr */
    mov     x0, x9
    ldr     x1, [x22, #LFM3_CTX_WORK_A]    /* gate0 */
    ldr     x2, [x22, #CTX_N_HEADS]
    ldr     x3, [x22, #CTX_HEAD_DIM]
    bl      lfm3_apply_gate
    /* gate proj tok1 */
    ldr     x0, [x26, #LFM3_LM_CONV_STATE]
    adrp    x1, lfm3_buf_xb1
    add     x1, x1, :lo12:lfm3_buf_xb1
    ldr     x1, [x1]
    ldr     x2, [x22, #LFM3_CTX_WORK_A]
    ldr     x3, [x22, #CTX_N_HEADS]
    ldr     x4, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul
    /* apply gate1 to tok1 attn output (current ATT_OUT = att1) */
    ldr     x0, [x22, #CTX_BUF_ATT_OUT]    /* att1 */
    ldr     x1, [x22, #LFM3_CTX_WORK_A]    /* gate1 */
    ldr     x2, [x22, #CTX_N_HEADS]
    ldr     x3, [x22, #CTX_HEAD_DIM]
    bl      lfm3_apply_gate

    /* batched o_proj: tok0 att_out->XB, tok1 att1->XB1 */
    ldr     x0, [x26, #LFM3_LM_OUT_PROJ]
    ldr     x1, [sp, #120]                 /* tok0 att_out */
    ldr     x2, [x22, #CTX_BUF_ATT_OUT]    /* tok1 att1 */
    ldr     x3, [x22, #CTX_BUF_XB]
    adrp    x4, lfm3_buf_xb1
    add     x4, x4, :lo12:lfm3_buf_xb1
    ldr     x4, [x4]
    ldr     x5, [x22, #CTX_DIM]
    ldr     x6, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul_2

    /* restore Q/ATT_OUT pointers */
    ldr     x9, [sp, #112]
    ldr     x10, [sp, #120]
    str     x9, [x22, #CTX_BUF_Q]
    str     x10, [x22, #CTX_BUF_ATT_OUT]

    /* post-attn norm + residual tok0 */
    ldr     x0, [x22, #CTX_BUF_XB]
    ldr     x1, [x22, #CTX_BUF_XB]
    ldr     x2, [x26, #LFM3_LM_NORM1]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    ldr     x0, [x22, #CTX_BUF_X]
    ldr     x1, [x22, #CTX_BUF_XB]
    ldr     x2, [x22, #CTX_DIM]
    bl      vec_add_f32
    /* post-attn norm + residual tok1 */
    adrp    x0, lfm3_buf_xb1
    add     x0, x0, :lo12:lfm3_buf_xb1
    ldr     x0, [x0]
    mov     x1, x0
    ldr     x2, [x26, #LFM3_LM_NORM1]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    adrp    x0, lfm3_buf_x1
    add     x0, x0, :lo12:lfm3_buf_x1
    ldr     x0, [x0]
    adrp    x1, lfm3_buf_xb1
    add     x1, x1, :lo12:lfm3_buf_xb1
    ldr     x1, [x1]
    ldr     x2, [x22, #CTX_DIM]
    bl      vec_add_f32
    b       .l2_ffn

.l2_conv:
    /* conv: batch in_proj/out_proj, sequential state */
    /* norm0 tok0 */
    ldr     x0, [x22, #CTX_BUF_XB]
    ldr     x1, [x22, #CTX_BUF_X]
    ldr     x2, [x26, #LFM3_LM_NORM0]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    /* norm0 tok1 */
    adrp    x0, lfm3_buf_xb1
    add     x0, x0, :lo12:lfm3_buf_xb1
    ldr     x0, [x0]
    adrp    x1, lfm3_buf_x1
    add     x1, x1, :lo12:lfm3_buf_x1
    ldr     x1, [x1]
    ldr     x2, [x26, #LFM3_LM_NORM0]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    /* in_proj batched: out -> BUF_GATE (tok0), conv1 (tok1), rows=3*dim */
    ldr     x0, [x26, #LFM3_LM_W0]
    ldr     x1, [x22, #CTX_BUF_XB]
    adrp    x2, lfm3_buf_xb1
    add     x2, x2, :lo12:lfm3_buf_xb1
    ldr     x2, [x2]
    ldr     x3, [x22, #CTX_BUF_GATE]
    adrp    x4, lfm3_buf_conv1
    add     x4, x4, :lo12:lfm3_buf_conv1
    ldr     x4, [x4]
    ldr     x5, [x22, #CTX_DIM]
    add     x5, x5, x5, lsl #1      /* 3*dim */
    ldr     x6, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul_2

    /* conv tok0 (stateful) using BUF_GATE -> ATT_OUT */
    mov     x0, x22
    mov     x1, x26
    mov     x2, x20
    ldr     x3, [x22, #CTX_BUF_GATE]
    ldr     x4, [x22, #CTX_BUF_ATT_OUT]
    bl      lfm3_conv_core
    /* conv tok1 using conv1 -> att1 */
    mov     x0, x22
    mov     x1, x26
    add     x2, x20, #1
    adrp    x3, lfm3_buf_conv1
    add     x3, x3, :lo12:lfm3_buf_conv1
    ldr     x3, [x3]
    adrp    x4, lfm3_buf_att1
    add     x4, x4, :lo12:lfm3_buf_att1
    ldr     x4, [x4]
    bl      lfm3_conv_core

    /* out_proj batched: ATT_OUT/att1 -> XB/XB1 */
    ldr     x0, [x26, #LFM3_LM_W2]
    ldr     x1, [x22, #CTX_BUF_ATT_OUT]
    adrp    x2, lfm3_buf_att1
    add     x2, x2, :lo12:lfm3_buf_att1
    ldr     x2, [x2]
    ldr     x3, [x22, #CTX_BUF_XB]
    adrp    x4, lfm3_buf_xb1
    add     x4, x4, :lo12:lfm3_buf_xb1
    ldr     x4, [x4]
    ldr     x5, [x22, #CTX_DIM]
    ldr     x6, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul_2

    /* post-norm + residual tok0 */
    ldr     x0, [x22, #CTX_BUF_XB]
    ldr     x1, [x22, #CTX_BUF_XB]
    ldr     x2, [x26, #LFM3_LM_NORM1]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    ldr     x0, [x22, #CTX_BUF_X]
    ldr     x1, [x22, #CTX_BUF_XB]
    ldr     x2, [x22, #CTX_DIM]
    bl      vec_add_f32
    /* post-norm + residual tok1 */
    adrp    x0, lfm3_buf_xb1
    add     x0, x0, :lo12:lfm3_buf_xb1
    ldr     x0, [x0]
    mov     x1, x0
    ldr     x2, [x26, #LFM3_LM_NORM1]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    adrp    x0, lfm3_buf_x1
    add     x0, x0, :lo12:lfm3_buf_x1
    ldr     x0, [x0]
    adrp    x1, lfm3_buf_xb1
    add     x1, x1, :lo12:lfm3_buf_xb1
    ldr     x1, [x1]
    ldr     x2, [x22, #CTX_DIM]
    bl      vec_add_f32
    b       .l2_ffn

.l2_ffn:
    /* --- FFN batched --- */
    /* norm2 tok0 */
    ldr     x0, [x22, #CTX_BUF_XB]
    ldr     x1, [x22, #CTX_BUF_X]
    ldr     x2, [x26, #LFM3_LM_NORM2]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    /* norm2 tok1 */
    adrp    x0, lfm3_buf_xb1
    add     x0, x0, :lo12:lfm3_buf_xb1
    ldr     x0, [x0]
    adrp    x1, lfm3_buf_x1
    add     x1, x1, :lo12:lfm3_buf_x1
    ldr     x1, [x1]
    ldr     x2, [x26, #LFM3_LM_NORM2]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm

    /* batched gate */
    ldr     x0, [x26, #LFM3_LM_FFN_GATE]
    ldr     x1, [x22, #CTX_BUF_XB]
    adrp    x2, lfm3_buf_xb1
    add     x2, x2, :lo12:lfm3_buf_xb1
    ldr     x2, [x2]
    ldr     x3, [x22, #CTX_BUF_GATE]
    adrp    x4, lfm3_buf_gate1
    add     x4, x4, :lo12:lfm3_buf_gate1
    ldr     x4, [x4]
    ldr     x5, [x22, #CTX_HIDDEN_DIM]
    ldr     x6, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul_2
    /* batched up */
    ldr     x0, [x26, #LFM3_LM_FFN_UP]
    ldr     x1, [x22, #CTX_BUF_XB]
    adrp    x2, lfm3_buf_xb1
    add     x2, x2, :lo12:lfm3_buf_xb1
    ldr     x2, [x2]
    ldr     x3, [x22, #CTX_BUF_UP]
    adrp    x4, lfm3_buf_up1
    add     x4, x4, :lo12:lfm3_buf_up1
    ldr     x4, [x4]
    ldr     x5, [x22, #CTX_HIDDEN_DIM]
    ldr     x6, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul_2
    /* silu tok0 */
    ldr     x0, [x22, #CTX_BUF_GATE]
    ldr     x1, [x22, #CTX_BUF_UP]
    ldr     x2, [x22, #CTX_HIDDEN_DIM]
    bl      silu_mul
    /* silu tok1 */
    adrp    x0, lfm3_buf_gate1
    add     x0, x0, :lo12:lfm3_buf_gate1
    ldr     x0, [x0]
    adrp    x1, lfm3_buf_up1
    add     x1, x1, :lo12:lfm3_buf_up1
    ldr     x1, [x1]
    ldr     x2, [x22, #CTX_HIDDEN_DIM]
    bl      silu_mul
    /* batched down */
    ldr     x0, [x26, #LFM3_LM_FFN_DOWN]
    ldr     x1, [x22, #CTX_BUF_GATE]
    adrp    x2, lfm3_buf_gate1
    add     x2, x2, :lo12:lfm3_buf_gate1
    ldr     x2, [x2]
    ldr     x3, [x22, #CTX_BUF_ATT_OUT]
    adrp    x4, lfm3_buf_att1
    add     x4, x4, :lo12:lfm3_buf_att1
    ldr     x4, [x4]
    ldr     x5, [x22, #CTX_DIM]
    ldr     x6, [x22, #CTX_HIDDEN_DIM]
    bl      lfm3_q4_matmul_2
    /* norm3+residual tok0 */
    ldr     x0, [x22, #CTX_BUF_ATT_OUT]
    ldr     x1, [x22, #CTX_BUF_ATT_OUT]
    ldr     x2, [x26, #LFM3_LM_NORM3]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    ldr     x0, [x22, #CTX_BUF_X]
    ldr     x1, [x22, #CTX_BUF_ATT_OUT]
    ldr     x2, [x22, #CTX_DIM]
    bl      vec_add_f32
    /* norm3+residual tok1 */
    adrp    x0, lfm3_buf_att1
    add     x0, x0, :lo12:lfm3_buf_att1
    ldr     x0, [x0]
    mov     x1, x0
    ldr     x2, [x26, #LFM3_LM_NORM3]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    adrp    x0, lfm3_buf_x1
    add     x0, x0, :lo12:lfm3_buf_x1
    ldr     x0, [x0]
    adrp    x1, lfm3_buf_att1
    add     x1, x1, :lo12:lfm3_buf_att1
    ldr     x1, [x1]
    ldr     x2, [x22, #CTX_DIM]
    bl      vec_add_f32

    add     x25, x25, #1
    b       .l2_layer

.l2_layers_done:
    /* final norm + logits for tok1 only */
    ldr     x21, [sp, #104]             /* compute_logits */
    cbz     x21, .l2_skip_logits
    adrp    x0, lfm3_buf_xb1
    add     x0, x0, :lo12:lfm3_buf_xb1
    ldr     x0, [x0]
    adrp    x1, lfm3_buf_x1
    add     x1, x1, :lo12:lfm3_buf_x1
    ldr     x1, [x1]
    ldr     x2, [x22, #CTX_FINAL_NORM_PTR]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    /* lm_head on xb1 */
    ldr     x23, [x22, #CTX_EMB_PTR]
    ldr     x24, [x22, #CTX_DIM]
    ldr     x25, [x22, #CTX_VOCAB_SIZE]
    ldr     x26, [x22, #CTX_BUF_LOGITS]
    adrp    x27, lfm3_buf_xb1
    add     x27, x27, :lo12:lfm3_buf_xb1
    ldr     x27, [x27]
    mov     x0, x27
    ldr     x1, [x22, #CTX_BUF_XQ]
    add     x2, x1, x24
    mov     x3, x24
    bl      quantize_f32_q8k256
    ldr     x21, [x22, #CTX_BUF_XQ]
    add     x28, x24, x24, lsr #4
    add     x28, x28, x24, lsr #7
    adrp    x9, lfm3_lm_row_bytes
    add     x9, x9, :lo12:lfm3_lm_row_bytes
    str     x28, [x9]
    mov     x0, x23
    mov     x1, x21
    mov     x2, x26
    mov     x3, x24
    mov     x4, x25
    add     x5, x21, x24
    bl      lfm3_lm_head_parallel
    b       .l2_skip_logits
.l2_bad:
    adrl    x1, lfm3_bad_tok
    adrl    x2, g_model_err
    str     x1, [x2]
    mov     x0, #0
.l2_skip_logits:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #160
    ret

/* Four lanes: ctx, token pointer, first position, compute_logits. Projections
 * share weights across lanes; stateful operators run in position order. */
    .globl lfm3_forward_4tok
lfm3_forward_4tok:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    ldr     x9, [x19, #CTX_BUF_X]
    str     x9, [sp, #96]
    mov     x23, #0
.l4_embed:
    ldr     w9, [x20, x23, lsl #2]
    ldr     x10, [x19, #CTX_VOCAB_SIZE]
    cmp     x9, x10
    b.hs    .l4_bad
    ldr     x2, [x19, #CTX_DIM]
    add     x10, x2, x2, lsr #4
    add     x10, x10, x2, lsr #7
    mul     x10, x10, x9
    ldr     x0, [x19, #CTX_EMB_PTR]
    add     x0, x0, x10
    adrl    x9, lfm3_4_x
    ldr     x1, [x9, x23, lsl #3]
    bl      emb_row_q6k
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .l4_embed
    mov     x24, #0
.l4_layer:
    ldr     x9, [x19, #CTX_N_LAYERS]
    cmp     x24, x9
    b.hs    .l4_done_layers
    ldr     x25, [x19, #LFM3_CTX_LAYER_META]
    mov     x9, #LFM3_LM_SIZE
    madd    x25, x24, x9, x25
    ldr     w3, [x25, #LFM3_LM_KIND]
    mov     x0, x19
    mov     x1, x25
    mov     x2, x21
    cmp     w3, #KIND_CONV
    b.eq    .l4_conv
    bl      lfm3_attn_4tok
    b       .l4_operator_done
.l4_conv:
    adrl    x3, lfm3_4_conv
    bl      lfm3_conv_4tok
.l4_operator_done:
    mov     x23, #0
.l4_norm2:
    adrl    x9, lfm3_4_xb
    ldr     x0, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_x
    ldr     x1, [x9, x23, lsl #3]
    ldr     x2, [x25, #LFM3_LM_NORM2]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .l4_norm2
    ldr     x0, [x25, #LFM3_LM_FFN_GATE]
    adrl    x1, lfm3_4_xb
    adrl    x2, lfm3_4_gate
    ldr     x3, [x19, #CTX_HIDDEN_DIM]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul_4
    ldr     x0, [x25, #LFM3_LM_FFN_UP]
    adrl    x1, lfm3_4_xb
    adrl    x2, lfm3_4_up
    ldr     x3, [x19, #CTX_HIDDEN_DIM]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul_4
    mov     x23, #0
.l4_silu:
    adrl    x9, lfm3_4_gate
    ldr     x0, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_up
    ldr     x1, [x9, x23, lsl #3]
    ldr     x2, [x19, #CTX_HIDDEN_DIM]
    bl      silu_mul
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .l4_silu
    ldr     x0, [x25, #LFM3_LM_FFN_DOWN]
    adrl    x1, lfm3_4_gate
    adrl    x2, lfm3_4_out
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_HIDDEN_DIM]
    bl      lfm3_q4_matmul_4
    mov     x23, #0
.l4_residual:
    adrl    x9, lfm3_4_out
    ldr     x0, [x9, x23, lsl #3]
    mov     x1, x0
    ldr     x2, [x25, #LFM3_LM_NORM3]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    adrl    x9, lfm3_4_x
    ldr     x0, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_out
    ldr     x1, [x9, x23, lsl #3]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_f32
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .l4_residual
    add     x24, x24, #1
    b       .l4_layer
.l4_done_layers:
    cbz     x22, .l4_return
    ldr     x0, [x19, #CTX_BUF_XB]
    adrl    x9, lfm3_4_x
    ldr     x1, [x9, #24]
    ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    ldr     x24, [x19, #CTX_DIM]
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_XQ]
    add     x2, x1, x24
    mov     x3, x24
    bl      quantize_f32_q8k256
    add     x9, x24, x24, lsr #4
    add     x9, x9, x24, lsr #7
    adrl    x10, lfm3_lm_row_bytes
    str     x9, [x10]
    ldr     x0, [x19, #CTX_EMB_PTR]
    ldr     x1, [x19, #CTX_BUF_XQ]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    mov     x3, x24
    ldr     x4, [x19, #CTX_VOCAB_SIZE]
    add     x5, x1, x24
    bl      lfm3_lm_head_parallel
    b       .l4_return
.l4_bad:
    adrl    x9, lfm3_bad_tok
    adrl    x10, g_model_err
    str     x9, [x10]
.l4_return:
    ldr     x9, [sp, #96]
    str     x9, [x19, #CTX_BUF_X]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret

/* ---- lfm3_forward(ctx=x0, token=x1, pos=x2, compute_logits=x3) ---- */
lfm3_forward:
    stp     x29, x30, [sp, #-112]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x22, x0                 /* ctx */
    mov     x19, x1                 /* token */
    mov     x20, x2                 /* pos */
    mov     x21, x3                 /* compute_logits */
    ldr     x9, [x22, #CTX_VOCAB_SIZE]
    cmp     x19, x9
    b.hs    .lf_bad

    /* embed row -> CTX_BUF_X */
    ldr     x23, [x22, #CTX_EMB_PTR]
    ldr     x24, [x22, #CTX_DIM]
    /* row size for Q6_K linear: dim + dim/16 + dim/128 bytes */
    add     x9, x24, x24, lsr #4
    add     x9, x9, x24, lsr #7
    mul     x9, x9, x19
    add     x0, x23, x9             /* row ptr */
    ldr     x1, [x22, #CTX_BUF_X]
    mov     x2, x24
    bl      emb_row_q6k

    /* ---- layer loop ---- */
    ldr     x23, [x22, #LFM3_CTX_LAYER_META]
    ldr     x24, [x22, #CTX_N_LAYERS]
    mov     x25, #0
.lf_layer:
    cmp     x25, x24
    b.hs    .lf_layers_done
    /* meta = base + i*LFM3_LM_SIZE */
    mov     x9, #LFM3_LM_SIZE
    mul     x9, x25, x9
    add     x26, x23, x9                /* x26 = layer meta */

    /* operator dispatch */
    ldr     w9, [x26, #LFM3_LM_KIND]
    cmp     w9, #KIND_CONV
    b.eq    .lf_op_conv
    cmp     w9, #KIND_FULL
    b.eq    .lf_op_full
    cmp     w9, #KIND_NEAR
    b.eq    .lf_op_near
    b       .lf_op_done
.lf_op_conv:
    mov     x0, x22
    mov     x1, x26
    mov     x2, x20
    bl      lfm3_conv_op
    b       .lf_op_done
.lf_op_full:
    mov     x0, x22
    mov     x1, x26
    mov     x2, x20
    mov     w3, #KIND_FULL
    mov     x4, x25
    bl      lfm3_attn_op
    b       .lf_op_done
.lf_op_near:
    mov     x0, x22
    mov     x1, x26
    mov     x2, x20
    mov     w3, #KIND_NEAR
    mov     x4, x25
    bl      lfm3_attn_op
    b       .lf_op_done
.lf_op_done:

    /* FFN: xb = rmsnorm(xb, x, norm2, dim, eps) */
    ldr     x0, [x22, #CTX_BUF_XB]
    ldr     x1, [x22, #CTX_BUF_X]
    ldr     x2, [x26, #LFM3_LM_NORM2]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    /* gate = W_gate * xb */
    ldr     x0, [x26, #LFM3_LM_FFN_GATE]
    ldr     x1, [x22, #CTX_BUF_XB]
    ldr     x2, [x22, #CTX_BUF_GATE]
    ldr     x3, [x22, #CTX_HIDDEN_DIM]
    ldr     x4, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul
    /* up = W_up * xb */
    ldr     x0, [x26, #LFM3_LM_FFN_UP]
    ldr     x1, [x22, #CTX_BUF_XB]
    ldr     x2, [x22, #CTX_BUF_UP]
    ldr     x3, [x22, #CTX_HIDDEN_DIM]
    ldr     x4, [x22, #CTX_DIM]
    bl      lfm3_q4_matmul
    /* silu_mul(gate, up, hidden) */
    ldr     x0, [x22, #CTX_BUF_GATE]
    ldr     x1, [x22, #CTX_BUF_UP]
    ldr     x2, [x22, #CTX_HIDDEN_DIM]
    bl      silu_mul
    /* down = W_down * gate -> att_out as temp */
    ldr     x0, [x26, #LFM3_LM_FFN_DOWN]
    ldr     x1, [x22, #CTX_BUF_GATE]
    ldr     x2, [x22, #CTX_BUF_ATT_OUT]
    ldr     x3, [x22, #CTX_DIM]
    ldr     x4, [x22, #CTX_HIDDEN_DIM]
    bl      lfm3_q4_matmul
    /* post-ffn norm: att_out = rmsnorm(att_out, att_out, norm3, dim, eps) */
    ldr     x0, [x22, #CTX_BUF_ATT_OUT]
    ldr     x1, [x22, #CTX_BUF_ATT_OUT]
    ldr     x2, [x26, #LFM3_LM_NORM3]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm
    /* residual: x += att_out */
    ldr     x0, [x22, #CTX_BUF_X]
    ldr     x1, [x22, #CTX_BUF_ATT_OUT]
    ldr     x2, [x22, #CTX_DIM]
    bl      vec_add_f32

    add     x25, x25, #1
    b       .lf_layer
.lf_layers_done:

    /* final norm: rmsnorm(out=xb, x=x, w=final_norm, n=dim, eps) */
    cbz     x21, .lf_skip_logits
    ldr     x0, [x22, #CTX_BUF_XB]
    ldr     x1, [x22, #CTX_BUF_X]
    ldr     x2, [x22, #CTX_FINAL_NORM_PTR]
    ldr     x3, [x22, #CTX_DIM]
    ldr     s0, [x22, #CTX_RMS_EPS]
    bl      rmsnorm

    /* tied lm_head logits: Q6_K row dot Q8K256(xb_normed) */
    ldr     x23, [x22, #CTX_EMB_PTR]
    ldr     x24, [x22, #CTX_DIM]
    ldr     x25, [x22, #CTX_VOCAB_SIZE]
    ldr     x26, [x22, #CTX_BUF_LOGITS]
    ldr     x27, [x22, #CTX_BUF_XB]
    /* quantize xb -> q8 values + scales in BUF_XQ */
    ldr     x0, [x22, #CTX_BUF_XB]
    ldr     x1, [x22, #CTX_BUF_XQ]      /* q8 values */
    add     x2, x1, x24                  /* q8 scales */
    mov     x3, x24
    bl      quantize_f32_q8k256
    ldr     x21, [x22, #CTX_BUF_XQ]      /* q8 values */
    /* row bytes: dim + dim/16 + dim/128 */
    add     x28, x24, x24, lsr #4
    add     x28, x28, x24, lsr #7
    adrp    x9, lfm3_lm_row_bytes
    add     x9, x9, :lo12:lfm3_lm_row_bytes
    str     x28, [x9]
    /* parallel lm_head */
    mov     x0, x23                 /* emb_ptr */
    mov     x1, x21                 /* q8_ptr */
    mov     x2, x26                 /* logits_ptr */
    mov     x3, x24                 /* dim */
    mov     x4, x25                 /* vocab_size */
    add     x5, x21, x24            /* q8_scales */
    bl      lfm3_lm_head_parallel
    b       .lf_skip_logits

.lf_bad:
    adrl    x1, lfm3_bad_tok
    adrl    x2, g_model_err
    str     x1, [x2]
    mov     x0, #0
.lf_skip_logits:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret


/* lfm3_attn_4tok(ctx=x0, meta=x1, first_pos=x2, kind=w3)
 * Operates on lfm3_4_x[0..3], preserving their residuals. Q/K/V, gate,
 * and output projections are four-wide; cache updates and attention are
 * performed in position order. Temporarily replaces ctx Q/K/V/output
 * pointers and restores them before returning.
 * Scratch: lfm3_4_att_k[4] has max(kv_dim,n_heads) floats per lane;
 * lfm3_4_att_v[4] has kv_dim floats per lane.
 */
lfm3_attn_4tok:
    stp     x29, x30, [sp, #-160]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     w22, w3
    ldr     x9, [x19, #CTX_BUF_Q]
    ldr     x10, [x19, #CTX_BUF_ATT_OUT]
    stp     x9, x10, [sp, #96]
    ldr     x9, [x19, #LFM3_CTX_WORK_A]
    ldr     x10, [x19, #LFM3_CTX_WORK_B]
    stp     x9, x10, [sp, #112]

    mov     x23, #0
.la4_norm0:
    adrl    x9, lfm3_4_xb
    ldr     x0, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_x
    ldr     x1, [x9, x23, lsl #3]
    ldr     x2, [x20, #LFM3_LM_NORM0]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .la4_norm0

    ldr     x0, [x20, #LFM3_LM_W2]
    adrl    x1, lfm3_4_xb
    adrl    x2, lfm3_4_out
    ldr     x3, [x19, #CTX_DIM]
    mov     x4, x3
    bl      lfm3_q4_matmul_4
    ldr     x0, [x20, #LFM3_LM_W3]
    adrl    x1, lfm3_4_xb
    adrl    x2, lfm3_4_att_k
    ldr     x3, [x19, #CTX_KV_DIM]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul_4
    ldr     x0, [x20, #LFM3_LM_W4]
    adrl    x1, lfm3_4_xb
    adrl    x2, lfm3_4_att_v
    ldr     x3, [x19, #CTX_KV_DIM]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul_4

    mov     x23, #0
.la4_token:
    adrl    x9, lfm3_4_out
    ldr     x24, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_att_k
    ldr     x25, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_att_v
    ldr     x9, [x9, x23, lsl #3]
    str     x24, [x19, #CTX_BUF_Q]
    str     x24, [x19, #CTX_BUF_ATT_OUT]
    str     x25, [x19, #LFM3_CTX_WORK_A]
    str     x9, [x19, #LFM3_CTX_WORK_B]

    mov     x26, x24
    ldr     x27, [x19, #CTX_N_HEADS]
    ldr     x28, [x19, #CTX_HEAD_DIM]
.la4_qnorm:
    mov     x0, x26
    mov     x1, x26
    ldr     x2, [x20, #LFM3_LM_W0]
    mov     x3, x28
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x26, x26, x28, lsl #2
    subs    x27, x27, #1
    b.ne    .la4_qnorm
    mov     x26, x25
    ldr     x27, [x19, #CTX_N_KV_HEADS]
.la4_knorm:
    mov     x0, x26
    mov     x1, x26
    ldr     x2, [x20, #LFM3_LM_W1]
    mov     x3, x28
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x26, x26, x28, lsl #2
    subs    x27, x27, #1
    b.ne    .la4_knorm

    mov     x0, x19
    mov     x1, x24
    ldr     x2, [x19, #CTX_N_HEADS]
    add     x3, x21, x23
    mov     w4, w22
    bl      lfm3_rope
    mov     x0, x19
    mov     x1, x25
    ldr     x2, [x19, #CTX_N_KV_HEADS]
    add     x3, x21, x23
    mov     w4, w22
    bl      lfm3_rope
    mov     x0, x19
    mov     x1, x20
    add     x2, x21, x23
    bl      lfm3_kv_store
    /* The core finishes scoring each head before overwriting that Q head. */
    mov     x0, x19
    mov     x1, x20
    add     x2, x21, x23
    mov     w3, w22
    bl      lfm3_attn_core
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .la4_token

    /* K is dead after the last cache update and can hold the per-head gates. */
    ldr     x0, [x20, #LFM3_LM_CONV_STATE]
    adrl    x1, lfm3_4_xb
    adrl    x2, lfm3_4_att_k
    ldr     x3, [x19, #CTX_N_HEADS]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul_4
    mov     x23, #0
.la4_gate:
    adrl    x9, lfm3_4_out
    ldr     x0, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_att_k
    ldr     x1, [x9, x23, lsl #3]
    ldr     x2, [x19, #CTX_N_HEADS]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    bl      lfm3_apply_gate
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .la4_gate

    ldr     x0, [x20, #LFM3_LM_OUT_PROJ]
    adrl    x1, lfm3_4_out
    adrl    x2, lfm3_4_xb
    ldr     x3, [x19, #CTX_DIM]
    mov     x4, x3
    bl      lfm3_q4_matmul_4
    mov     x23, #0
.la4_residual:
    adrl    x9, lfm3_4_xb
    ldr     x0, [x9, x23, lsl #3]
    mov     x1, x0
    ldr     x2, [x20, #LFM3_LM_NORM1]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    adrl    x9, lfm3_4_x
    ldr     x0, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_xb
    ldr     x1, [x9, x23, lsl #3]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_f32
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .la4_residual

    ldp     x9, x10, [sp, #96]
    str     x9, [x19, #CTX_BUF_Q]
    str     x10, [x19, #CTX_BUF_ATT_OUT]
    ldp     x9, x10, [sp, #112]
    str     x9, [x19, #LFM3_CTX_WORK_A]
    str     x10, [x19, #LFM3_CTX_WORK_B]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #160
    ret

/* lfm3_attn_op(ctx=x0, meta=x1, pos=x2, kind=w3, layer_idx=x4)
 * Full/sliding attention (single token). Uses fp16 KV cache.
 * meta ptr layout used:
 *  W0=q_norm, W1=k_norm, W2=q_proj, W3=k_proj, W4=v_proj
 *  CONV_STATE=gate_proj, KV_CACHE=out_proj
 */
lfm3_attn_op:
    stp     x29, x30, [sp, #-160]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    str     x0, [sp, #96]        /* ctx */
    str     x1, [sp, #104]       /* meta */
    str     x2, [sp, #112]       /* pos */
    str     w3, [sp, #120]       /* kind */
    str     x4, [sp, #128]       /* layer_idx */

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2

    /* xb = rmsnorm(xb, x, norm0, dim, eps) */
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x20, #LFM3_LM_NORM0]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm

    /* Q = q_proj * xb -> BUF_Q [dim] */
    ldr     x0, [x20, #LFM3_LM_W2]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_Q]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul

    /* K = k_proj * xb -> WORK_A [kv_dim] */
    ldr     x0, [x20, #LFM3_LM_W3]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #LFM3_CTX_WORK_A]
    ldr     x3, [x19, #CTX_KV_DIM]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul

    /* V = v_proj * xb -> WORK_B [kv_dim] */
    ldr     x0, [x20, #LFM3_LM_W4]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #LFM3_CTX_WORK_B]
    ldr     x3, [x19, #CTX_KV_DIM]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul

    /* QK norm per head */
    ldr     x22, [x19, #CTX_BUF_Q]
    ldr     x23, [x19, #CTX_N_HEADS]
    ldr     x24, [x19, #CTX_HEAD_DIM]
    lsl     x25, x24, #2
.qn_loop:
    mov     x0, x22
    mov     x1, x22
    ldr     x2, [x20, #LFM3_LM_W0]
    mov     x3, x24
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x22, x22, x25
    subs    x23, x23, #1
    b.ne    .qn_loop

    ldr     x22, [x19, #LFM3_CTX_WORK_A]
    ldr     x23, [x19, #CTX_N_KV_HEADS]
.kn_loop:
    mov     x0, x22
    mov     x1, x22
    ldr     x2, [x20, #LFM3_LM_W1]
    mov     x3, x24
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x22, x22, x25
    subs    x23, x23, #1
    b.ne    .kn_loop

    /* RoPE on Q and K (partial rotary 0.5) */
    mov     x0, x19
    ldr     x1, [x19, #CTX_BUF_Q]
    ldr     x2, [x19, #CTX_N_HEADS]
    ldr     x3, [sp, #112]       /* pos */
    ldr     w4, [sp, #120]       /* kind */
    bl      lfm3_rope

    mov     x0, x19
    ldr     x1, [x19, #LFM3_CTX_WORK_A]
    ldr     x2, [x19, #CTX_N_KV_HEADS]
    ldr     x3, [sp, #112]
    ldr     w4, [sp, #120]
    bl      lfm3_rope

    /* store K,V to fp16 cache for this layer/pos */
    mov     x0, x19
    ldr     x1, [sp, #104]       /* meta */
    ldr     x2, [sp, #112]       /* pos */
    bl      lfm3_kv_store

    /* attention: q * K^T -> softmax -> *V -> BUF_ATT_OUT */
    mov     x0, x19
    ldr     x1, [sp, #104]       /* meta */
    ldr     x2, [sp, #112]
    ldr     w3, [sp, #120]
    bl      lfm3_attn_core

    /* gate: gate_proj(xb) -> WORK_A [n_heads], then att_out heads *= sigmoid(gate[h]) */
    ldr     x0, [x20, #LFM3_LM_CONV_STATE] /* gate proj */
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #LFM3_CTX_WORK_A]
    ldr     x3, [x19, #CTX_N_HEADS]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul
    /* apply sigmoid gate per head */
    ldr     x0, [x19, #CTX_BUF_ATT_OUT]
    ldr     x1, [x19, #LFM3_CTX_WORK_A]
    ldr     x2, [x19, #CTX_N_HEADS]
    ldr     x3, [x19, #CTX_HEAD_DIM]
    bl      lfm3_apply_gate

    /* output projection: out = W_out * att_out -> BUF_XB */
    ldr     x0, [x20, #LFM3_LM_OUT_PROJ] /* out proj */
    ldr     x1, [x19, #CTX_BUF_ATT_OUT]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul

    /* post-attn norm: xb = rmsnorm(xb, xb, norm1, dim, eps) */
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x20, #LFM3_LM_NORM1]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm

    /* residual: x += xb */
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_f32

    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #160
    ret

/* lfm3_rope(ctx=x0, buf=x1, n_heads=x2, pos=x3, kind=w4) */
lfm3_rope:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x1                 /* buf */
    mov     x20, x2                 /* n_heads */
    ldr     x5, [x0, #CTX_HEAD_DIM]
    lsl     x6, x5, #2              /* bytes per pos-block = head_dim*4 */
    mul     x6, x6, x3              /* pos * 512 */
    cmp     w4, #KIND_NEAR
    b.eq    .lr_near
    ldr     x7, [x0, #LFM3_CTX_COS_FULL]
    b       .lr_go
.lr_near:
    ldr     x7, [x0, #LFM3_CTX_COS_NEAR]
.lr_go:
    add     x7, x7, x6              /* cos ptr for pos */
    lsr     x9, x5, #1
    lsl     x9, x9, #2              /* half bytes = 256 */
    add     x2, x7, x9              /* sin ptr */
    mov     x0, x19
    mov     x1, x7
    mov     x3, x20
    mov     x4, x5
    bl      rope_apply
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

/* lfm3_kv_store(ctx=x0, meta=x1, pos=x2)
 * Stores K from WORK_A and V from WORK_B into fp16 cache.
 * Per-layer cache: K_CACHE/V_CACHE base, KV_CAP positions (ring for sliding).
 * Layout: base + kv_head*cap*head_dim*2 + (pos%cap)*head_dim*2
 */
lfm3_kv_store:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x5, [x0, #CTX_N_KV_HEADS]
    ldr     x6, [x0, #CTX_HEAD_DIM]
    ldr     x7, [x1, #LFM3_LM_KV_CAP]
    /* pos_mod = pos % cap */
    udiv    x9, x2, x7
    msub    x11, x9, x7, x2          /* pos % cap */
    /* per-head stride = cap * head_dim * 2 */
    mul     x9, x7, x6
    lsl     x9, x9, #1               /* bytes per kv_head */
    /* pos offset = pos_mod * head_dim * 2 */
    mul     x11, x11, x6
    lsl     x11, x11, #1

    ldr     x12, [x1, #LFM3_LM_K_CACHE]
    add     x12, x12, x11
    ldr     x13, [x1, #LFM3_LM_V_CACHE]
    add     x13, x13, x11
    ldr     x14, [x0, #LFM3_CTX_WORK_A]  /* K src (f32) */
    ldr     x15, [x0, #LFM3_CTX_WORK_B]  /* V src (f32) */
    lsl     x16, x6, #2             /* head bytes in f32 */
    /* for each kv head */
.kvs_head:
    cbz     x5, .kvs_done
    mov     x17, x6                 /* count = head_dim */
    mov     x3, x14
    mov     x4, x12
.kvs_k:
    cmp     x17, #4
    b.lo    .kvs_k_tail
    ld1     {v0.4s}, [x3], #16
    fcvtn   v0.4h, v0.4s
    st1     {v0.4h}, [x4], #8
    sub     x17, x17, #4
    b       .kvs_k
.kvs_k_tail:
    cbz     x17, .kvs_k_done
    ldr     s0, [x3], #4
    fcvt    h0, s0
    str     h0, [x4], #2
    subs    x17, x17, #1
    b.ne    .kvs_k_tail
.kvs_k_done:
    mov     x17, x6
    mov     x3, x15
    mov     x4, x13
.kvs_v:
    cmp     x17, #4
    b.lo    .kvs_v_tail
    ld1     {v0.4s}, [x3], #16
    fcvtn   v0.4h, v0.4s
    st1     {v0.4h}, [x4], #8
    sub     x17, x17, #4
    b       .kvs_v
.kvs_v_tail:
    cbz     x17, .kvs_v_done
    ldr     s0, [x3], #4
    fcvt    h0, s0
    str     h0, [x4], #2
    subs    x17, x17, #1
    b.ne    .kvs_v_tail
.kvs_v_done:
    add     x14, x14, x16
    add     x15, x15, x16
    add     x12, x12, x9            /* next kv head block */
    add     x13, x13, x9
    subs    x5, x5, #1
    b.ne    .kvs_head
.kvs_done:
    ldp     x29, x30, [sp], #16
    ret

/* lfm3_apply_gate(att_out=x0, gate=x1, n_heads=x2, head_dim=x3)
 * att_out[h*hd + i] *= sigmoid(gate[h])
 */
lfm3_apply_gate:
    stp     x29, x30, [sp, #-64]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
.ag_head:
    cbz     x21, .ag_done
    ldr     s0, [x20], #4
    fneg    s0, s0
    bl      fast_expf
    fmov    s1, #1.0
    fadd    s0, s0, s1
    fdiv    s0, s1, s0          /* sigmoid */
    mov     x23, x22
    dup     v0.4s, v0.s[0]
.ag_mul:
    cmp     x23, #4
    b.lo    .ag_mul_tail
    ld1     {v1.4s}, [x19]
    fmul    v1.4s, v1.4s, v0.4s
    st1     {v1.4s}, [x19], #16
    sub     x23, x23, #4
    b       .ag_mul
.ag_mul_tail:
    cbz     x23, .ag_next
    ldr     s1, [x19]
    fmul    s1, s1, s0
    str     s1, [x19], #4
    subs    x23, x23, #1
    b.ne    .ag_mul_tail
.ag_next:
    subs    x21, x21, #1
    b.ne    .ag_head
.ag_done:
    ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

/* lfm3_attn_core(ctx=x0, meta=x1, pos=x2, kind=w3)
 * Computes attention output into CTX_BUF_ATT_OUT.
 * Simple scalar dot-product attention (fp16 cache -> f32).
 * Callee-saved: x19-x28. All caller-saved live values spilled to stack across bl.
 */
lfm3_attn_core:
    stp     x29, x30, [sp, #-192]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    str     x0, [sp, #96]
    str     x1, [sp, #104]           /* meta */
    str     x2, [sp, #112]
    str     w3, [sp, #120]

    mov     x19, x0                  /* ctx */
    ldr     x20, [x19, #CTX_N_HEADS]
    ldr     x21, [x19, #CTX_N_KV_HEADS]
    ldr     x22, [x19, #CTX_HEAD_DIM]
    ldr     x24, [sp, #112]          /* pos */
    ldr     x11, [sp, #104]          /* meta */
    ldr     x23, [x11, #LFM3_LM_KV_CAP]  /* per-layer kv cap */
    /* scale = 1/sqrt(head_dim) */
    scvtf   s0, x22
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    str     s0, [sp, #136]           /* scale */

    /* kv ratio */
    udiv    x25, x20, x21            /* ratio */

    /* per-layer cache bases */
    ldr     x12, [x11, #LFM3_LM_K_CACHE]
    ldr     x13, [x11, #LFM3_LM_V_CACHE]
    str     x12, [sp, #152]          /* K layer base */
    str     x13, [sp, #168]          /* V layer base */

    /* start position for attention window */
    mov     x26, #0
    ldr     w3, [sp, #120]
    cmp     w3, #KIND_NEAR
    b.ne    .ac_start_ok
    mov     x26, x24
    subs    x26, x26, #255           /* window 256 */
    b.pl    .ac_start_ok
    mov     x26, #0
.ac_start_ok:
    str     x26, [sp, #128]          /* start_pos */

    /* for each head */
    mov     x27, #0                  /* head index */
.ac_head:
    cmp     x27, x20
    b.hs    .ac_done

    /* q ptr = BUF_Q + head*head_dim*4 */
    ldr     x0, [x19, #CTX_BUF_Q]
    mul     x1, x27, x22
    lsl     x1, x1, #2
    add     x28, x0, x1              /* q ptr */

    /* kv head index */
    udiv    x2, x27, x25             /* kv_head */

    /* kv_head base */
    mul     x9, x23, x22
    lsl     x9, x9, #1               /* head stride bytes */
    mul     x3, x2, x9
    ldr     x12, [sp, #152]          /* K layer base */
    add     x12, x12, x3             /* K head base */
    ldr     x13, [sp, #168]          /* V layer base */
    add     x13, x13, x3             /* V head base */
    str     x12, [sp, #144]          /* K head base (this head) */
    str     x13, [sp, #160]          /* V head base (this head) */

    /* pass 1: scores into BUF_ATT_SCR, find max */
    ldr     x5, [sp, #128]           /* t = start_pos */
    /* s16 = -inf */
    mov     w7, #0
    movk    w7, #0xFF80, lsl #16
    fmov    s16, w7
    str     s16, [sp, #140]
.ac_score:
    cmp     x5, x24
    b.hi    .ac_softmax
    str     x5, [sp, #96]            /* save t */
    /* dot(q, K[t % cap]) -> s0 */
    mov     x0, x28
    mov     x1, x5
    cmp     x5, x23
    b.lo    .ac_score_mod_ok
    udiv    x1, x5, x23
    msub    x1, x1, x23, x5          /* t % cap */
.ac_score_mod_ok:
    mul     x1, x1, x22
    lsl     x1, x1, #1
    ldr     x12, [sp, #144]
    add     x1, x12, x1
    mov     x2, x22
    bl      dot_f32_f16
    ldr     x5, [sp, #96]            /* reload t */
    ldr     s1, [sp, #136]
    fmul    s0, s0, s1
    ldr     x4, [x19, #CTX_BUF_ATT_SCR]
    ldr     x6, [sp, #128]           /* start_pos */
    sub     x8, x5, x6               /* score index */
    str     s0, [x4, x8, lsl #2]
    ldr     s16, [sp, #140]
    fmax    s16, s16, s0
    str     s16, [sp, #140]
    add     x5, x5, #1
    b       .ac_score

.ac_softmax:
    /* softmax over [start_pos..pos] */
    ldr     x6, [sp, #128]           /* start_pos */
    sub     x8, x24, x6
    add     x8, x8, #1               /* count */
    ldr     x4, [x19, #CTX_BUF_ATT_SCR]
    ldr     s16, [sp, #140]
    dup     v16.4s, v16.s[0]
    movi    v17.4s, #0
    str     x8, [sp, #176]           /* save count */
.ac_sm1:
    cmp     x8, #4
    b.lo    .ac_sm1_reduce
    ld1     {v0.4s}, [x4]
    fsub    v0.4s, v0.4s, v16.4s
    str     x4, [sp, #96]
    str     x8, [sp, #104]
    bl      fast_expf
    ldr     x4, [sp, #96]
    ldr     x8, [sp, #104]
    st1     {v0.4s}, [x4], #16
    fadd    v17.4s, v17.4s, v0.4s
    sub     x8, x8, #4
    b       .ac_sm1
.ac_sm1_reduce:
    faddp   v17.4s, v17.4s, v17.4s
    faddp   s17, v17.2s
    cbz     x8, .ac_sm2
.ac_sm1_tail:
    ldr     s0, [x4]
    fsub    s0, s0, s16
    str     x4, [sp, #96]
    str     x8, [sp, #104]
    bl      fast_expf
    ldr     x4, [sp, #96]
    ldr     x8, [sp, #104]
    str     s0, [x4], #4
    fadd    s17, s17, s0
    subs    x8, x8, #1
    b.ne    .ac_sm1_tail
.ac_sm2:
    str     s17, [sp, #144]
    /* normalize */
    ldr     s17, [sp, #144]
    fmov    s1, #1.0
    fdiv    s17, s1, s17
    str     s17, [sp, #144]
    ldr     x4, [x19, #CTX_BUF_ATT_SCR]
    ldr     x8, [sp, #176]
    dup     v17.4s, v17.s[0]
.ac_sm3:
    cmp     x8, #4
    b.lo    .ac_sm3_tail
    ld1     {v0.4s}, [x4]
    fmul    v0.4s, v0.4s, v17.4s
    st1     {v0.4s}, [x4], #16
    sub     x8, x8, #4
    b       .ac_sm3
.ac_sm3_tail:
    cbz     x8, .ac_wsum
    ldr     s0, [x4]
    fmul    s0, s0, s17
    str     s0, [x4], #4
    subs    x8, x8, #1
    b.ne    .ac_sm3_tail

.ac_wsum:
    /* out_head = sum(score[t] * V[t]) -> BUF_ATT_OUT + head*head_dim*4 */
    ldr     x0, [x19, #CTX_BUF_ATT_OUT]
    mul     x1, x27, x22
    lsl     x1, x1, #2
    add     x0, x0, x1               /* out ptr */
    str     x0, [sp, #96]            /* save out ptr */
    /* zero out */
    mov     x1, x22
    mov     x2, x0
    movi    v0.4s, #0
.ac_zero:
    cmp     x1, #4
    b.lo    .ac_zero_tail
    st1     {v0.4s}, [x2], #16
    sub     x1, x1, #4
    b       .ac_zero
.ac_zero_tail:
    cbz     x1, .ac_acc
    str     wzr, [x2], #4
    subs    x1, x1, #1
    b.ne    .ac_zero_tail
.ac_acc:
    ldr     x5, [sp, #128]           /* t = start_pos */
.ac_acc_t:
    cmp     x5, x24
    b.hi    .ac_next_head
    ldr     x6, [sp, #128]           /* start_pos */
    sub     x8, x5, x6
    ldr     x4, [x19, #CTX_BUF_ATT_SCR]
    ldr     s2, [x4, x8, lsl #2]     /* score */
    /* v ptr (t % cap) */
    mov     x1, x5
    cmp     x5, x23
    b.lo    .ac_acc_mod_ok
    udiv    x1, x5, x23
    msub    x1, x1, x23, x5          /* t % cap */
.ac_acc_mod_ok:
    mul     x1, x1, x22
    lsl     x1, x1, #1
    ldr     x13, [sp, #160]          /* V head base */
    add     x1, x13, x1              /* V[t%cap] fp16 */
    ldr     x0, [sp, #96]            /* out ptr */
    dup     v2.4s, v2.s[0]
    mov     x2, x22
.ac_acc_d:
    cmp     x2, #4
    b.lo    .ac_acc_d1
    ld1     {v1.4h}, [x1], #8
    fcvtl   v1.4s, v1.4h
    ld1     {v3.4s}, [x0]
    fmla    v3.4s, v1.4s, v2.4s
    st1     {v3.4s}, [x0], #16
    sub     x2, x2, #4
    b       .ac_acc_d
.ac_acc_d1:
    cbz     x2, .ac_acc_t_next
    ldr     h0, [x1], #2
    fcvt    s0, h0
    ldr     s1, [x0]
    fmadd   s1, s0, s2, s1
    str     s1, [x0], #4
    subs    x2, x2, #1
    b.ne    .ac_acc_d1
.ac_acc_t_next:
    add     x5, x5, #1
    b       .ac_acc_t

.ac_next_head:
    add     x27, x27, #1
    b       .ac_head

.ac_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #192
    ret

/* dot_f32_f16(a_f32=x0, b_f16=x1, n=x2) -> s0 */
dot_f32_f16:
    movi    v0.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    cbz     x2, .dff_done
    lsr     x3, x2, #4
    cbz     x3, .dff4_setup
.dff16:
    ld1     {v1.4s, v2.4s, v3.4s, v4.4s}, [x0], #64
    ld1     {v5.4h, v6.4h, v7.4h, v8.4h}, [x1], #32
    fcvtl   v5.4s, v5.4h
    fcvtl   v6.4s, v6.4h
    fcvtl   v7.4s, v7.4h
    fcvtl   v8.4s, v8.4h
    fmla    v0.4s, v1.4s, v5.4s
    fmla    v16.4s, v2.4s, v6.4s
    fmla    v17.4s, v3.4s, v7.4s
    fmla    v18.4s, v4.4s, v8.4s
    subs    x3, x3, #1
    b.ne    .dff16
    fadd    v0.4s, v0.4s, v16.4s
    fadd    v17.4s, v17.4s, v18.4s
    fadd    v0.4s, v0.4s, v17.4s
.dff4_setup:
    and     x3, x2, #12
    lsr     x3, x3, #2
    cbz     x3, .dff_reduce
.dff4:
    ld1     {v1.4s}, [x0], #16
    ld1     {v2.4h}, [x1], #8
    fcvtl   v2.4s, v2.4h
    fmla    v0.4s, v1.4s, v2.4s
    subs    x3, x3, #1
    b.ne    .dff4
.dff_reduce:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    and     x2, x2, #3
    cbz     x2, .dff_done
.dff_tail:
    ldr     s1, [x0], #4
    ldr     h2, [x1], #2
    fcvt    s2, h2
    fmadd   s0, s1, s2, s0
    subs    x2, x2, #1
    b.ne    .dff_tail
.dff_done:
    ret

/* lfm3_conv_4tok(ctx=x0, meta=x1, first_pos=x2, projection_ptrs=x3)
 * projection_ptrs points to four independent 3*dim-float scratch buffers.
 * Uses the existing four-lane X, XB and OUT buffers; updates X in place.
 * Conv state is advanced in lane order, from first_pos through first_pos+3.
 */
lfm3_conv_4tok:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, #0
.lc4_norm0:
    adrl    x9, lfm3_4_xb
    ldr     x0, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_x
    ldr     x1, [x9, x23, lsl #3]
    ldr     x2, [x20, #LFM3_LM_NORM0]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .lc4_norm0

    ldr     x0, [x20, #LFM3_LM_W0]
    adrl    x1, lfm3_4_xb
    mov     x2, x22
    ldr     x4, [x19, #CTX_DIM]
    add     x3, x4, x4, lsl #1
    bl      lfm3_q4_matmul_4

    mov     x23, #0
.lc4_core:
    mov     x0, x19
    mov     x1, x20
    add     x2, x21, x23
    ldr     x3, [x22, x23, lsl #3]
    adrl    x9, lfm3_4_out
    ldr     x4, [x9, x23, lsl #3]
    bl      lfm3_conv_core
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .lc4_core

    ldr     x0, [x20, #LFM3_LM_W2]
    adrl    x1, lfm3_4_out
    adrl    x2, lfm3_4_xb
    ldr     x3, [x19, #CTX_DIM]
    mov     x4, x3
    bl      lfm3_q4_matmul_4

    mov     x23, #0
.lc4_residual:
    adrl    x9, lfm3_4_xb
    ldr     x0, [x9, x23, lsl #3]
    mov     x1, x0
    ldr     x2, [x20, #LFM3_LM_NORM1]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm
    adrl    x9, lfm3_4_x
    ldr     x0, [x9, x23, lsl #3]
    adrl    x9, lfm3_4_xb
    ldr     x1, [x9, x23, lsl #3]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_f32
    add     x23, x23, #1
    cmp     x23, #4
    b.lo    .lc4_residual
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

/* lfm3_conv_core(ctx=x0, meta=x1, pos=x2, in_ptr=x3, out_ptr=x4)
 * Runs conv state update using in_ptr (3*dim: seg0,seg1,seg2) and writes out_ptr.
 */
lfm3_conv_core:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x23, x3                  /* seg0 base (in_ptr) */
    mov     x28, x4                  /* out_ptr */

    ldr     x22, [x19, #CTX_DIM]         /* dim */
    lsl     x9, x22, #2
    add     x24, x23, x9                 /* seg1 */
    add     x25, x24, x9                 /* seg2 */
    ldr     x26, [x20, #LFM3_LM_CONV_STATE] /* state base [TAPS][dim] */
    ldr     x27, [x20, #LFM3_LM_W1]      /* taps [TAPS][dim] */

    /* store u for current pos: state[(pos % TAPS)*dim + i] = seg0[i]*seg2[i] */
    mov     x10, #LFM3_TAPS
    udiv    x11, x21, x10
    msub    x11, x11, x10, x21           /* pos % TAPS */
    mul     x11, x11, x22
    lsl     x11, x11, #2                 /* slot offset bytes */
    add     x11, x26, x11                /* slot ptr */
    mov     x12, x22
    mov     x9, x23
    mov     x14, x25
    mov     x15, x11
.cv_store:
    cmp     x12, #4
    b.lo    .cv_store_tail
    ld1     {v0.4s}, [x9], #16
    ld1     {v1.4s}, [x14], #16
    fmul    v0.4s, v0.4s, v1.4s
    st1     {v0.4s}, [x15], #16
    sub     x12, x12, #4
    b       .cv_store
.cv_store_tail:
    cbz     x12, .cv_store_done
    ldr     s0, [x9], #4
    ldr     s1, [x14], #4
    fmul    s0, s0, s1
    str     s0, [x15], #4
    subs    x12, x12, #1
    b.ne    .cv_store_tail
.cv_store_done:

    /* zero output */
    mov     x12, x22
    mov     x9, x28
    movi    v0.4s, #0
.cv_zero:
    cmp     x12, #4
    b.lo    .cv_zero_tail
    st1     {v0.4s}, [x9], #16
    sub     x12, x12, #4
    b       .cv_zero
.cv_zero_tail:
    cbz     x12, .cv_taps
    str     wzr, [x9], #4
    subs    x12, x12, #1
    b.ne    .cv_zero_tail

.cv_taps:
    mov     x13, #0                      /* tap t */
.cv_tap_loop:
    cmp     x13, #LFM3_TAPS
    b.hs    .cv_gate
    /* p = pos + t - (TAPS-1) */
    add     x14, x21, x13
    subs    x14, x14, #(LFM3_TAPS - 1)
    b.mi    .cv_tap_next
    /* slot for p */
    mov     x10, #LFM3_TAPS
    udiv    x15, x14, x10
    msub    x15, x15, x10, x14           /* p % TAPS */
    mul     x15, x15, x22
    lsl     x15, x15, #2
    add     x15, x26, x15                /* u[p] ptr */
    /* tap weight ptr = taps + t*dim */
    mul     x16, x13, x22
    lsl     x16, x16, #2
    add     x16, x27, x16
    /* out[i] += tap[t][i] * u[p][i] */
    mov     x12, x22
    mov     x9, x28
    mov     x10, x15
    mov     x17, x16
.cv_acc:
    cmp     x12, #4
    b.lo    .cv_acc_tail
    ld1     {v0.4s}, [x9]
    ld1     {v1.4s}, [x10], #16
    ld1     {v2.4s}, [x17], #16
    fmla    v0.4s, v1.4s, v2.4s
    st1     {v0.4s}, [x9], #16
    sub     x12, x12, #4
    b       .cv_acc
.cv_acc_tail:
    cbz     x12, .cv_tap_next
    ldr     s0, [x9]
    ldr     s1, [x10], #4
    ldr     s2, [x17], #4
    fmadd   s0, s1, s2, s0
    str     s0, [x9], #4
    subs    x12, x12, #1
    b.ne    .cv_acc_tail
.cv_tap_next:
    add     x13, x13, #1
    b       .cv_tap_loop

.cv_gate:
    /* out[i] *= seg1[i] (C gate) */
    mov     x12, x22
    mov     x9, x28
    mov     x10, x24
.cv_gate_loop:
    cmp     x12, #4
    b.lo    .cv_gate_tail
    ld1     {v0.4s}, [x9]
    ld1     {v1.4s}, [x10], #16
    fmul    v0.4s, v0.4s, v1.4s
    st1     {v0.4s}, [x9], #16
    sub     x12, x12, #4
    b       .cv_gate_loop
.cv_gate_tail:
    cbz     x12, .cv_core_done
    ldr     s0, [x9]
    ldr     s1, [x10], #4
    fmul    s0, s0, s1
    str     s0, [x9], #4
    subs    x12, x12, #1
    b.ne    .cv_gate_tail
.cv_core_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

lfm3_conv_op:
    stp     x29, x30, [sp, #-128]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2              /* pos */

    /* pre-norm: xb = rmsnorm(xb, x, norm0) */
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_X]
    ldr     x2, [x20, #LFM3_LM_NORM0]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm

    /* in_proj: BUF_GATE = W_in * xb, rows=3*dim, k=dim */
    ldr     x0, [x20, #LFM3_LM_W0]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_BUF_GATE]
    ldr     x3, [x19, #CTX_DIM]
    add     x3, x3, x3, lsl #1      /* 3*dim */
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul

    /* conv core */
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    ldr     x3, [x19, #CTX_BUF_GATE]
    ldr     x4, [x19, #CTX_BUF_ATT_OUT]
    bl      lfm3_conv_core

.cv_outproj:
    /* out_proj: xb = W_out * out */
    ldr     x0, [x20, #LFM3_LM_W2]
    ldr     x1, [x19, #CTX_BUF_ATT_OUT]
    ldr     x2, [x19, #CTX_BUF_XB]
    ldr     x3, [x19, #CTX_DIM]
    ldr     x4, [x19, #CTX_DIM]
    bl      lfm3_q4_matmul

    /* post-norm: xb = rmsnorm(xb, xb, norm1) */
    ldr     x0, [x19, #CTX_BUF_XB]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x20, #LFM3_LM_NORM1]
    ldr     x3, [x19, #CTX_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm

    /* residual */
    ldr     x0, [x19, #CTX_BUF_X]
    ldr     x1, [x19, #CTX_BUF_XB]
    ldr     x2, [x19, #CTX_DIM]
    bl      vec_add_f32

    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #128
    ret
/* dot_f32(x0=a, x1=b, x2=n) -> s0 */
dot_f32:
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    lsr     x3, x2, #4
    cbz     x3, .dot_tail
1:  ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x1], #32
    fmla    v0.4s, v4.4s, v6.4s
    fmla    v1.4s, v5.4s, v7.4s
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x1], #32
    fmla    v2.4s, v4.4s, v6.4s
    fmla    v3.4s, v5.4s, v7.4s
    subs    x3, x3, #1
    b.ne    1b
.dot_tail:
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    ret

/* emb_row_q6k: dequant one Q6_K row to f32 (linear order).
 * Row layout (exporter rows_q6, linear): q[K] int8 (value-32), sc[K/16] int8, d[K/256] fp16.
 * x0=row ptr, x1=out f32[dim], x2=dim (multiple of 256)
 */
emb_row_q6k:
    add     x9, x0, x2                      /* sc base */
    add     x10, x9, x2, lsr #4             /* d base */
    mov     x11, x0                         /* q ptr */
    mov     x12, x1                         /* out ptr */
    mov     x13, x2                         /* remaining */
.er_blk:
    cbz     x13, .er_done
    ldr     h0, [x10], #2                   /* d fp16 */
    fcvt    s0, h0
    mov     x14, #16                        /* 16 groups of 16 = 256 */
.er_grp:
    ldrsb   w15, [x9], #1                   /* scale int8 */
    scvtf   s1, w15
    fmul    s1, s1, s0                      /* d*sc */
    mov     x16, #16                        /* 16 elements */
.er_el:
    ldrsb   w17, [x11], #1                  /* q int8 (already -32) */
    scvtf   s2, w17
    fmul    s2, s2, s1
    str     s2, [x12], #4
    subs    x16, x16, #1
    b.ne    .er_el
    subs    x14, x14, #1
    b.ne    .er_grp
    subs    x13, x13, #256
    b.ne    .er_blk
.er_done:
    ret

/* quantize_f32_q8k256: quantize float[dim] to per-256 int8 + float scale.
 * x0=src f32[dim], x1=dst int8[dim], x2=dst float scales[dim/256], x3=dim
 * Linear layout. Scale = amax/127 (symmetric), q = round(x*inv_scale).
 */
quantize_f32_q8k256:
    cbz     x3, .q8k_done
.q8k_blk:
    /* find amax */
    mov     x4, #256
    mov     x5, x0
    movi    v0.4s, #0
.q8k_amax:
    ldr     q1, [x5], #16
    fabs    v1.4s, v1.4s
    fmax    v0.4s, v0.4s, v1.4s
    subs    x4, x4, #4
    b.ne    .q8k_amax
    fmaxv   s0, v0.4s
    /* scale = amax/127, inv = 127/amax */
    fcmp    s0, #0.0
    b.eq    .q8k_zero
    mov     w6, #127
    scvtf   s6, w6
    fdiv    s3, s0, s6              /* scale */
    fdiv    s2, s6, s0              /* inv_scale */
    str     s3, [x2], #4
    mov     x4, #256
    dup     v2.4s, v2.s[0]
.q8k_quant:
    ldr     q1, [x0]
    ldr     q4, [x0, #16]
    ldr     q5, [x0, #32]
    ldr     q7, [x0, #48]
    fmul    v1.4s, v1.4s, v2.4s
    fmul    v4.4s, v4.4s, v2.4s
    fmul    v5.4s, v5.4s, v2.4s
    fmul    v7.4s, v7.4s, v2.4s
    fcvtas  v1.4s, v1.4s
    fcvtas  v4.4s, v4.4s
    fcvtas  v5.4s, v5.4s
    fcvtas  v7.4s, v7.4s
    sqxtn   v1.4h, v1.4s
    sqxtn2  v1.8h, v4.4s
    sqxtn   v5.4h, v5.4s
    sqxtn2  v5.8h, v7.4s
    sqxtn   v1.8b, v1.8h
    sqxtn2  v1.16b, v5.8h
    str     q1, [x1], #16
    add     x0, x0, #64
    subs    x4, x4, #16
    b.ne    .q8k_quant
    subs    x3, x3, #256
    b.ne    .q8k_blk
    b       .q8k_done
.q8k_zero:
    str     s6, [x2], #4
    mov     x4, #256
    movi    v1.16b, #0
.q8k_zstore:
    str     q1, [x1], #16
    subs    x4, x4, #16
    b.ne    .q8k_zstore
    add     x0, x0, #1024
    subs    x3, x3, #256
    b.ne    .q8k_blk
.q8k_done:
    ret

/* dot_q6k_q8k256: dot(Q6_K row, Q8K256 activation) -> s0.
 * x0=row ptr (q[dim], sc[dim/16], d[dim/256]), x1=q8 int8[dim], x2=q8 scales float[dim/256], x3=dim
 * Linear layout. Uses sdot per sixteen (16 bytes).
 */
dot_q6k_q8k256:
    add     x9, x0, x3                      /* sc base */
    add     x10, x9, x3, lsr #4             /* d base */
    mov     x11, x0                         /* q ptr */
    mov     x12, x1                         /* q8 ptr */
    mov     x13, x2                         /* q8 scales ptr */
    mov     x14, x3                         /* remaining */
    movi    d0, #0                          /* float acc */
.dq8_blk:
    cbz     x14, .dq8_done
    ldr     h4, [x10], #2                   /* d_q6 fp16 */
    fcvt    s4, h4
    ldr     s5, [x13], #4                   /* d_x8 float */
    fmul    s4, s4, s5                      /* block scale */
    mov     w8, #0                          /* int acc */
    mov     x15, #16                        /* 16 sixteens */
.dq8_sixteen:
    ldr     q6, [x11], #16                  /* 16 q6 bytes */
    ldr     q16, [x12], #16                 /* 16 q8 bytes */
    movi    v2.4s, #0
    sdot    v2.4s, v6.16b, v16.16b
    addv    s2, v2.4s                       /* int32 sum */
    fmov    w6, s2
    ldrsb   w7, [x9], #1                    /* sc */
    madd    w8, w6, w7, w8
    subs    x15, x15, #1
    b.ne    .dq8_sixteen
    scvtf   s1, w8
    fmadd   s0, s4, s1, s0
    subs    x14, x14, #256
    b.ne    .dq8_blk
.dq8_done:
    ret

/* lfm3_lm_head_parallel(emb_ptr, q8_ptr, logits_ptr, dim, vocab_size, q8_scales)
 * x0=emb_ptr x1=q8_ptr x2=logits_ptr x3=dim x4=vocab_size x5=q8_scales
 * Uses worker_count/worker_slots if available.
 */
    .globl lfm3_lm_head_parallel
lfm3_lm_head_parallel:
    adrp    x7, worker_count
    add     x7, x7, :lo12:worker_count
    ldr     x7, [x7]
    cbz     x7, .lhp_serial
    /* rows per worker */
    mov     x9, x4
    add     x10, x7, #1
    udiv    x9, x9, x10
    cmp     x9, #64
    b.lo    .lhp_serial
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    /* save args */
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x5                 /* q8_scales */
    mov     x24, x4                 /* vocab_size */
    adrp    x10, worker_slots
    add     x10, x10, :lo12:worker_slots
    adrp    x11, lfm3_lm_head_range
    add     x11, x11, :lo12:lfm3_lm_head_range
    mov     x12, #0                 /* first */
    mov     x6, x23                 /* arg6 = q8_scales */
    mov     x14, x7                 /* worker count */
.lhp_publish:
    add     x13, x12, x9            /* end */
    stp     x19, x20, [x10, #8]
    stp     x21, x22, [x10, #24]
    stp     x12, x13, [x10, #40]
    stp     x23, xzr, [x10, #56]    /* arg6=q8_scales, arg7=0 */
    str     x11, [x10, #72]         /* fn */
    mov     x12, x13
    mov     w15, #1
.lhp_exchange:
    ldaxr   w16, [x10]
    stlxr   w17, w15, [x10]
    cbnz    w17, .lhp_exchange
    cmp     w16, #2
    b.ne    .lhp_next
    mov     x0, x10
    mov     x1, #129                /* FUTEX_WAKE_PRIVATE */
    mov     x2, #1
    mov     x8, #98                 /* SYS_futex */
    svc     #0
.lhp_next:
    add     x10, x10, #128
    subs    x14, x14, #1
    b.ne    .lhp_publish
    /* main thread does remainder */
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x22
    mov     x4, x12
    mov     x5, x24
    mov     x6, x23
    bl      lfm3_lm_head_range
    /* join */
    adrp    x10, worker_slots
    add     x10, x10, :lo12:worker_slots
    adrp    x7, worker_count
    add     x7, x7, :lo12:worker_count
    ldr     x7, [x7]
    add     x10, x10, x7, lsl #7    /* end = slots + count*128 */
.lhp_join:
    sub     x10, x10, #128
    mov     w14, #4096
.lhp_poll:
    ldar    w15, [x10]
    cmp     w15, #1
    b.ne    .lhp_joined
    subs    w14, w14, #1
    b.ne    .lhp_poll
    mov     x8, #124                /* SYS_sched_yield */
    svc     #0
    mov     w14, #4096
    b       .lhp_poll
.lhp_joined:
    adrp    x9, worker_slots
    add     x9, x9, :lo12:worker_slots
    cmp     x10, x9
    b.ne    .lhp_join
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
.lhp_serial:
    mov     x6, x5                  /* q8_scales */
    mov     x5, x4                  /* end=vocab_size */
    mov     x4, #0                  /* first */
    b       lfm3_lm_head_range

/* lfm3_lm_head_range(emb_ptr, q8_ptr, logits_ptr, dim, first, end, q8_scales)
 * x0=emb_ptr x1=q8_ptr x2=logits_ptr x3=dim x4=first x5=end x6=q8_scales
 * row_bytes loaded from global lfm3_lm_row_bytes.
 */
    .globl lfm3_lm_head_range
lfm3_lm_head_range:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0                 /* emb */
    mov     x20, x1                 /* q8 */
    mov     x21, x6                 /* q8 scales */
    mov     x22, x2                 /* logits */
    mov     x23, x3                 /* dim */
    adrp    x9, lfm3_lm_row_bytes
    add     x9, x9, :lo12:lfm3_lm_row_bytes
    ldr     x24, [x9]               /* row_bytes */
    /* x4=first, x5=end */
.lhr_loop:
    cmp     x4, x5
    b.hs    .lhr_done
    mul     x9, x4, x24
    add     x0, x19, x9
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23
    stp     x4, x5, [sp, #-16]!
    bl      dot_q6k_q8k256
    ldp     x4, x5, [sp], #16
    str     s0, [x22, x4, lsl #2]
    add     x4, x4, #1
    b       .lhr_loop
.lhr_done:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

/* dot_q6k_xb: dot(dequant_q6k(row), xb_f32) -> s0.
 * Linear Q6_K layout, fused (no temp buffer). NEON 16-wide inner loop.
 * x0=row ptr, x1=xb f32[dim], x2=dim (multiple of 256)
 */
dot_q6k_xb:
    add     x9, x0, x2                      /* sc base */
    add     x10, x9, x2, lsr #4             /* d base */
    mov     x11, x0                         /* q ptr */
    mov     x12, x1                         /* xb ptr */
    mov     x13, x2                         /* remaining */
    movi    v0.4s, #0                       /* acc */
.dq_blk:
    cbz     x13, .dq_done
    ldr     h4, [x10], #2                   /* d fp16 */
    fcvt    s4, h4
    mov     x14, #16                        /* 16 groups */
.dq_grp:
    ldrsb   w15, [x9], #1                   /* scale int8 */
    scvtf   s1, w15
    fmul    s1, s1, s4                      /* d*sc (scalar) */
    dup     v1.4s, v1.s[0]                  /* broadcast scale */

    /* 16 q bytes -> 16 f32 -> scaled dot with 16 xb f32 */
    ld1     {v16.16b}, [x11], #16
    sxtl    v17.8h, v16.8b
    sxtl2   v18.8h, v16.16b
    sxtl    v19.4s, v17.4h
    sxtl2   v20.4s, v17.8h
    sxtl    v21.4s, v18.4h
    sxtl2   v22.4s, v18.8h
    scvtf   v19.4s, v19.4s
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    fmul    v19.4s, v19.4s, v1.4s
    fmul    v20.4s, v20.4s, v1.4s
    fmul    v21.4s, v21.4s, v1.4s
    fmul    v22.4s, v22.4s, v1.4s
    ld1     {v23.4s, v24.4s, v25.4s, v26.4s}, [x12], #64
    fmla    v0.4s, v19.4s, v23.4s
    fmla    v0.4s, v20.4s, v24.4s
    fmla    v0.4s, v21.4s, v25.4s
    fmla    v0.4s, v22.4s, v26.4s

    subs    x14, x14, #1
    b.ne    .dq_grp
    subs    x13, x13, #256
    b.ne    .dq_blk
.dq_done:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    ret

    .text

/* vec_add_f32(x0=dst, x1=src, x2=n) */
vec_add_f32:
    cbz     x2, .va_done
1:  cmp     x2, #4
    b.lo    .va_tail
    ldr     q0, [x0]
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0], #16
    subs    x2, x2, #4
    b.ne    1b
    ret
.va_tail:
    ldr     s0, [x0]
    ldr     s1, [x1], #4
    fadd    s0, s0, s1
    str     s0, [x0], #4
    subs    x2, x2, #1
    b.ne    .va_tail
.va_done:
    ret

    .section .rodata
lfm3_bad_hdr:
    .asciz "error: invalid LFM3 .asmbin v7 header\n"
lfm3_bad_tok:
    .asciz "error: LFM3 token id out of range\n"
lfm3_oom:
    .asciz "error: out of memory allocating LFM3 arena\n"
    .balign 8
    .bss
    .balign 8
lfm3_lm_row_bytes: .quad 0
lfm3_4_x:    .skip 32
lfm3_4_xb:   .skip 32
lfm3_4_out:  .skip 32
lfm3_4_gate: .skip 32
lfm3_4_up:   .skip 32
lfm3_4_xq:   .skip 32
lfm3_4_conv: .skip 32
lfm3_4_att_k: .skip 32
lfm3_4_att_v: .skip 32
lfm3_buf_x1:      .quad 0
lfm3_buf_xb1:     .quad 0
lfm3_buf_q1:      .quad 0
lfm3_buf_att1:    .quad 0
lfm3_buf_gate1:   .quad 0
lfm3_buf_up1:     .quad 0
lfm3_buf_xq1:     .quad 0
lfm3_buf_k1:      .quad 0
lfm3_buf_v1:      .quad 0
lfm3_buf_conv1:   .quad 0
    .globl g_model_arch
g_model_arch:
    .quad 0
