/* Qwen3.5 v3 (.asmbin) loader/forward for Linux AArch64.
 * P2/P3/P4: scalar-correct bring-up (reuses q4/q8 matmul + dequant + rmsnorm).
 * Reference: scripts/qwen35/ref_numpy.py, scripts/ASMBIN_V3.md.
 */
    .include "constants.inc"
    .include "qwen35.inc"
    .text

.macro adrl reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
.endm

    .globl qwen35_model_init
    .globl qwen35_forward
    .extern sys_mmap_anon
    .extern g_model_err
    .extern dequant_row_q8_0
    .extern dequant_row_q4_0
    .extern matmul_q8_0
    .extern matmul_q4_0
    .extern rmsnorm
    .extern compute_rope_cs
    .extern rope_apply

/* int qwen35_model_init(void* base, size_t file_size, uint64 max_seq_override, ctx* ctx) */
qwen35_model_init:
    stp     x29, x30, [sp, #-128]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    str     x24, [sp, #96]
    mov     x19, x3                 /* ctx */
    mov     x20, x0                 /* base */
    mov     x21, x1                 /* file_size */
    mov     x22, x2                 /* max_seq_override */

    /* magic / version / file size */
    ldr     w9, [x20, #HDR_MAGIC]
    ldr     w10, =ASMBIN_MAGIC
    cmp     w9, w10
    b.ne    .qmi_bad
    ldr     w9, [x20, #HDR_VERSION]
    cmp     w9, #ASMBIN_VERSION_V3
    b.ne    .qmi_bad
    ldr     x9, [x20, #HDR_FILE_SIZE]
    cmp     x9, x21
    b.ne    .qmi_bad

    /* dims */
    ldr     w23, [x20, #HDR_DIM]            /* dim */
    cbz     w23, .qmi_bad
    ldr     w24, [x20, #HDR_N_LAYERS]
    cbz     w24, .qmi_bad
    cmp     w24, #64
    b.hi    .qmi_bad
    ldr     w25, [x20, #HDR_VOCAB_SIZE]
    cbz     w25, .qmi_bad
    ldr     w26, [x20, #HDR_MAX_SEQ_LEN]
    cbz     w26, .qmi_bad
    /* v3 required fields */
    ldr     w9, [x20, #V3_HDR_N_LIN_K_HEADS]
    cbz     w9, .qmi_bad
    ldr     w10, [x20, #V3_HDR_N_LIN_V_HEADS]
    cbz     w10, .qmi_bad
    ldr     w11, [x20, #V3_HDR_LIN_K_DIM]
    cbz     w11, .qmi_bad
    ldr     w12, [x20, #V3_HDR_LIN_V_DIM]
    cmp     w11, w12
    b.ne    .qmi_bad
    ldr     w9, [x20, #V3_HDR_CONV_K]
    cbz     w9, .qmi_bad
    /* flags2: reject unknown bits */
    ldr     w9, [x20, #V3_HDR_FLAGS2]
    mov     w10, #(V3_FLAG2_ATTN_OUT_GATE|V3_FLAG2_NORMS_1PW_BAKED|V3_FLAG2_EXT_QUANT)
    bic     w10, w9, w10
    cbnz    w10, .qmi_bad

    /* store mmap */
    stp     x20, x21, [x19, #CTX_MMAP_BASE]

    /* store dims in shared ctx */
    str     w23, [x19, #CTX_DIM]
    ldr     w9, [x20, #HDR_HIDDEN_DIM]
    str     w9, [x19, #CTX_HIDDEN_DIM]
    str     w24, [x19, #CTX_N_LAYERS]
    ldr     w9, [x20, #HDR_N_HEADS]
    str     w9, [x19, #CTX_N_HEADS]
    ldr     w9, [x20, #HDR_N_KV_HEADS]
    str     w9, [x19, #CTX_N_KV_HEADS]
    ldr     w9, [x20, #HDR_HEAD_DIM]
    str     w9, [x19, #CTX_HEAD_DIM]
    str     w25, [x19, #CTX_VOCAB_SIZE]
    /* max_seq */
    ldr     w26, [x20, #HDR_MAX_SEQ_LEN]
    mov     x9, x26
    cbz     x22, 1f
    mov     x9, x22
    .ifdef TEXT
    adrp    x10, g_chat
    add     x10, x10, :lo12:g_chat
    ldr     x10, [x10]
    cbz     x10, 1f
    mov     x9, x26
    .endif
1:  /* cap for 8GB Pi (64k max; 2B@64k fits ~2.8GB, 4B@64k is tight) */
    mov     x10, #65536
    cmp     x9, x10
    csel    x9, x10, x9, hi
    str     x9, [x19, #CTX_MAX_SEQ]
    /* eos (shared ctx) */
    ldr     w9, [x20, #HDR_EOS_1]
    str     x9, [x19, #CTX_EOS_1]
    ldr     w9, [x20, #HDR_EOS_2]
    str     x9, [x19, #CTX_EOS_2]
    /* v3-specific */
    ldr     x9, [x20, #V3_HDR_OFF_LAYER_TABLE]
    str     x9, [x19, #Q35_CTX_OFF_LAYER_TBL]
    ldr     x9, [x20, #V3_HDR_LAYER_TYPE_MASK]
    str     x9, [x19, #Q35_CTX_LAYER_MASK]
    ldr     w9, [x20, #V3_HDR_N_LIN_K_HEADS]
    str     w9, [x19, #Q35_CTX_N_LIN_K]
    ldr     w9, [x20, #V3_HDR_N_LIN_V_HEADS]
    str     w9, [x19, #Q35_CTX_N_LIN_V]
    ldr     w9, [x20, #V3_HDR_LIN_K_DIM]
    str     w9, [x19, #Q35_CTX_LIN_K_DIM]
    ldr     w9, [x20, #V3_HDR_LIN_V_DIM]
    str     w9, [x19, #Q35_CTX_LIN_V_DIM]
    ldr     w9, [x20, #V3_HDR_CONV_K]
    str     w9, [x19, #Q35_CTX_CONV_K]
    ldr     w9, [x20, #V3_HDR_ROT_DIM]
    cbnz    w9, 2f
    ldr     w9, [x20, #HDR_HEAD_DIM]
2:  str     w9, [x19, #Q35_CTX_ROT_DIM]
    ldr     w9, [x20, #V3_HDR_FLAGS2]
    str     w9, [x19, #Q35_CTX_FLAGS2]
    ldr     w9, [x20, #V3_HDR_ARGMAX_LIMIT]
    cbnz    w9, 3f
    mov     w9, w25
3:  str     w9, [x19, #Q35_CTX_ARGMAX_LIMIT]
    ldr     w9, [x20, #V3_HDR_TOK_ENDOFTEXT]
    str     w9, [x19, #Q35_CTX_TOK_EOT]
    ldr     w9, [x20, #V3_HDR_TOK_IM_START]
    str     w9, [x19, #Q35_CTX_TOK_IM_START]
    ldr     w9, [x20, #V3_HDR_TOK_IM_END]
    str     w9, [x19, #Q35_CTX_TOK_IM_END]
    ldr     w9, [x20, #V3_HDR_TOK_THINK_START]
    str     w9, [x19, #Q35_CTX_TOK_THINK_S]
    ldr     w9, [x20, #V3_HDR_TOK_THINK_END]
    str     w9, [x19, #Q35_CTX_TOK_THINK_E]

    /* ---- arena layout ----
     * logits[vocab] f32
     * x[dim], xn[dim]
     * q[q_dim], gate[q_dim], k[kv_dim], v[kv_dim], att[q_dim]
     * ffn1[hidden], ffn2[hidden]
     * mixed[conv_channels] (delta qkv), z[zdim], a[n_v], b[n_v]
     * cos[rot_dim/2], sin[rot_dim/2]
     * work_a[64KB], work_b[64KB]
     * layer_meta[n_layers * Q35_LM_SIZE]
     * per-linear: conv_state[(conv_k-1)*conv_channels] + S[n_v*k_dim*v_dim]
     * per-full:   K[max_seq*n_kv*head_dim] + V[max_seq*n_kv*head_dim]
     */
    mov     x27, xzr                /* arena bytes */
    /* logits */
    uxtw    x9, w25
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #CTX_BUF_LOGITS]
    /* x, xn */
    uxtw    x9, w23
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_X]
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_XN]
    /* q_dim = n_heads * head_dim */
    ldr     w9, [x20, #HDR_N_HEADS]
    ldr     w10, [x20, #HDR_HEAD_DIM]
    mul     w11, w9, w10              /* q_dim */
    uxtw    x9, w11
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_Q]
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_GATE]
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_ATT]
    /* kv_dim = n_kv_heads * head_dim */
    ldr     w9, [x20, #HDR_N_KV_HEADS]
    ldr     w10, [x20, #HDR_HEAD_DIM]
    mul     w11, w9, w10
    uxtw    x9, w11
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_K]
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_V]
    /* ffn bufs */
    ldr     w9, [x20, #HDR_HIDDEN_DIM]
    uxtw    x9, w9
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_UP]
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_TMP]
    /* store derived dims */
    ldr     w9, [x20, #HDR_N_HEADS]
    ldr     w10, [x20, #HDR_HEAD_DIM]
    mul     w11, w9, w10
    str     w11, [x19, #Q35_CTX_Q_DIM]
    ldr     w9, [x20, #HDR_N_KV_HEADS]
    mul     w9, w9, w10
    str     w9, [x19, #Q35_CTX_KV_DIM]
    ldr     w9, [x20, #V3_HDR_N_LIN_K_HEADS]
    ldr     w10, [x20, #V3_HDR_LIN_K_DIM]
    mul     w9, w9, w10              /* n_lk*lk_dim */
    ldr     w10, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w11, [x20, #V3_HDR_LIN_V_DIM]
    mul     w10, w10, w11            /* n_lv*lv_dim */
    str     w10, [x19, #Q35_CTX_Z_DIM]
    add     w9, w9, w9
    add     w9, w9, w10              /* conv_channels */
    str     w9, [x19, #Q35_CTX_CONV_CH]
    /* fp16 scales (v3 exporter sets flag; v2+ always fp16) */
    ldr     w10, [x20, #HDR_FLAGS]
    tst     w10, #HDR_FLAG_FP16_SCALES
    cset    w11, ne
    ldr     w10, [x20, #HDR_VERSION]
    cmp     w10, #ASMBIN_VERSION_V2
    b.lo    2f
    mov     w11, #1
2:  str     w11, [x19, #CTX_FP16_SCALES]
    ldr     w10, [x19, #Q35_CTX_Z_DIM]
    add     w9, w9, w10              /* + z_dim for qkvz proj */
    uxtw    x9, w9
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_MIXED]
    /* z buf = n_lv*lv_dim */
    ldr     w9, [x19, #Q35_CTX_Z_DIM]
    uxtw    x9, w9
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_Z]
    /* a,b = n_lv */
    ldr     w9, [x20, #V3_HDR_N_LIN_V_HEADS]
    uxtw    x9, w9
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_A]
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_B]
    /* rope cos/sin/inv_freq [rot_dim/2] */
    ldr     w9, [x19, #Q35_CTX_ROT_DIM]
    lsr     w9, w9, #1
    uxtw    x9, w9
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_COS]
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_SIN]
    /* inv_freq is f64 */
    ldr     w9, [x19, #Q35_CTX_ROT_DIM]
    lsr     w9, w9, #1
    uxtw    x9, w9
    lsl     x9, x9, #3
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_BUF_INV_FREQ]

    /* work_a/work_b/work_c/work_d 64KB each (c/d for 4tok) */
    mov     x9, #65536
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_WORK_A]
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_WORK_B]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_work_c; add x11, x11, :lo12:q35_work_c; str x10, [x11]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_work_d; add x11, x11, :lo12:q35_work_d; str x10, [x11]

    /* 2tok scratch: x1,xn1,tmp1 (dim f32), up1 (2*hidden f32) */
    uxtw    x9, w23
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_x1; add x11, x11, :lo12:q35_buf_x1; str x10, [x11]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_xn1; add x11, x11, :lo12:q35_buf_xn1; str x10, [x11]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_tmp1; add x11, x11, :lo12:q35_buf_tmp1; str x10, [x11]
    ldr     w9, [x20, #HDR_HIDDEN_DIM]
    lsl     w9, w9, #1
    uxtw    x9, w9
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_up1; add x11, x11, :lo12:q35_buf_up1; str x10, [x11]

    /* 4tok scratch: x2,xn2,tmp2,x3,xn3,tmp3 (dim f32), up2,up3 (2*hidden f32) */
    uxtw    x9, w23
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_x2; add x11, x11, :lo12:q35_buf_x2; str x10, [x11]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_xn2; add x11, x11, :lo12:q35_buf_xn2; str x10, [x11]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_tmp2; add x11, x11, :lo12:q35_buf_tmp2; str x10, [x11]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_x3; add x11, x11, :lo12:q35_buf_x3; str x10, [x11]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_xn3; add x11, x11, :lo12:q35_buf_xn3; str x10, [x11]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_tmp3; add x11, x11, :lo12:q35_buf_tmp3; str x10, [x11]
    ldr     w9, [x20, #HDR_HIDDEN_DIM]
    lsl     w9, w9, #1
    uxtw    x9, w9
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_up2; add x11, x11, :lo12:q35_buf_up2; str x10, [x11]
    mov     x10, x27; add x27, x27, x9
    adrp    x11, q35_buf_up3; add x11, x11, :lo12:q35_buf_up3; str x10, [x11]

    /* layer meta */
    uxtw    x9, w24
    mov     x10, #Q35_LM_SIZE
    mul     x9, x9, x10
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x27; add x27, x27, x9; str x10, [x19, #Q35_CTX_LAYER_META]

    /* pass A: add per-layer state sizes to x27 */
    ldr     x28, [x20, #V3_HDR_OFF_LAYER_TABLE]
    add     x28, x20, x28
    mov     x12, xzr
.qmi_size_loop:
    cmp     x12, x24
    b.hs    .qmi_size_done
    mov     x13, #V3_DESC_STRIDE
    madd    x14, x12, x13, x28
    ldr     w15, [x14, #V3_DESC_TYPE]
    cbnz    w15, .qmi_size_linear
    /* full attn: K+V */
    ldr     w4, [x20, #HDR_N_KV_HEADS]
    ldr     w5, [x20, #HDR_HEAD_DIM]
    mul     w4, w4, w5
    ldr     x5, [x19, #CTX_MAX_SEQ]
    mul     x4, x4, x5
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    add     x27, x27, x4
    add     x27, x27, x4
    b       .qmi_size_next
.qmi_size_linear:
    ldr     w4, [x20, #V3_HDR_CONV_K]
    sub     w4, w4, #1
    ldr     w5, [x20, #V3_HDR_N_LIN_K_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    mul     w5, w5, w6
    ldr     w6, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w6, w6, w7
    add     w5, w5, w5
    add     w5, w5, w6
    mul     w4, w4, w5
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    add     x27, x27, x4
    ldr     w4, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w4, w4, w6
    mul     w4, w4, w7
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    add     x27, x27, x4
.qmi_size_next:
    add     x12, x12, #1
    b       .qmi_size_loop
.qmi_size_done:



    /* allocate arena */
    mov     x0, x27
    bl      sys_mmap_anon
    cmp     x0, #0
    b.lt    .qmi_oom
    str     x0, [x19, #CTX_ARENA_BASE]
    str     x27, [x19, #CTX_ARENA_SIZE]
    /* fixup pointers (all stored as offsets except layer meta slot absolute ptrs) */
    ldr     x9, [x19, #CTX_BUF_LOGITS]; add x9, x0, x9; str x9, [x19, #CTX_BUF_LOGITS]
    ldr     x9, [x19, #Q35_CTX_BUF_X]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_X]
    ldr     x9, [x19, #Q35_CTX_BUF_XN]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_XN]
    ldr     x9, [x19, #Q35_CTX_BUF_Q]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_Q]
    ldr     x9, [x19, #Q35_CTX_BUF_GATE]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_GATE]
    ldr     x9, [x19, #Q35_CTX_BUF_ATT]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_ATT]
    ldr     x9, [x19, #Q35_CTX_BUF_K]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_K]
    ldr     x9, [x19, #Q35_CTX_BUF_V]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_V]
    ldr     x9, [x19, #Q35_CTX_BUF_UP]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_UP]
    ldr     x9, [x19, #Q35_CTX_BUF_TMP]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_TMP]
    ldr     x9, [x19, #Q35_CTX_BUF_MIXED]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_MIXED]
    ldr     x9, [x19, #Q35_CTX_BUF_Z]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_Z]
    ldr     x9, [x19, #Q35_CTX_BUF_A]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_A]
    ldr     x9, [x19, #Q35_CTX_BUF_B]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_B]
    ldr     x9, [x19, #Q35_CTX_BUF_COS]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_COS]
    ldr     x9, [x19, #Q35_CTX_BUF_SIN]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_SIN]
    ldr     x9, [x19, #Q35_CTX_BUF_INV_FREQ]; add x9, x0, x9; str x9, [x19, #Q35_CTX_BUF_INV_FREQ]
    ldr     x9, [x19, #Q35_CTX_WORK_A]; add x9, x0, x9; str x9, [x19, #Q35_CTX_WORK_A]
    ldr     x9, [x19, #Q35_CTX_WORK_B]; add x9, x0, x9; str x9, [x19, #Q35_CTX_WORK_B]
    ldr     x9, [x19, #Q35_CTX_LAYER_META]; add x9, x0, x9; str x9, [x19, #Q35_CTX_LAYER_META]
    adrp    x11, q35_buf_x1;   add x11, x11, :lo12:q35_buf_x1;   ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_xn1;  add x11, x11, :lo12:q35_buf_xn1;  ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_tmp1; add x11, x11, :lo12:q35_buf_tmp1; ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_up1;  add x11, x11, :lo12:q35_buf_up1;  ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_x2;   add x11, x11, :lo12:q35_buf_x2;   ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_xn2;  add x11, x11, :lo12:q35_buf_xn2;  ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_tmp2; add x11, x11, :lo12:q35_buf_tmp2; ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_up2;  add x11, x11, :lo12:q35_buf_up2;  ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_x3;   add x11, x11, :lo12:q35_buf_x3;   ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_xn3;  add x11, x11, :lo12:q35_buf_xn3;  ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_tmp3; add x11, x11, :lo12:q35_buf_tmp3; ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_buf_up3;  add x11, x11, :lo12:q35_buf_up3;  ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_work_c;   add x11, x11, :lo12:q35_work_c;   ldr x9, [x11]; add x9, x0, x9; str x9, [x11]
    adrp    x11, q35_work_d;   add x11, x11, :lo12:q35_work_d;   ldr x9, [x11]; add x9, x0, x9; str x9, [x11]

    /* per-layer state: walk descriptor table */
    ldr     x28, [x20, #V3_HDR_OFF_LAYER_TABLE]
    add     x28, x20, x28            /* desc table ptr */
    ldr     x11, [x19, #Q35_CTX_LAYER_META] /* meta ptr */
    /* compute state base offset = layer_meta offset + layer_meta_size */
    uxtw    x27, w24
    mov     x10, #Q35_LM_SIZE
    mul     x27, x27, x10
    add     x27, x27, #63
    and     x27, x27, #-64
    ldr     x9, [x19, #Q35_CTX_LAYER_META]
    ldr     x10, [x19, #CTX_ARENA_BASE]
    sub     x9, x9, x10
    add     x27, x27, x9            /* x27 = running state offset */
    mov     x12, xzr                 /* layer index */
.qmi_layer_loop:
    cmp     x12, x24
    b.hs    .qmi_layers_done
    /* read type */
    mov     x13, #V3_DESC_STRIDE
    madd    x14, x12, x13, x28       /* desc */
    ldr     w15, [x14, #V3_DESC_TYPE]
    mov     x13, #Q35_LM_SIZE
    madd    x16, x12, x13, x11       /* meta */
    str     w15, [x16, #Q35_LM_TYPE]
    ldr     w17, [x14, #V3_DESC_QTYPES]
    str     w17, [x16, #Q35_LM_QTYPES]
    /* copy slot pointers (store absolute addresses = base + offset) */
    mov     x13, xzr
.qmi_copy_slots:
    cmp     x13, #V3_DESC_NSLOTS
    b.hs    .qmi_slots_done
    add     x17, x14, #V3_DESC_SLOTS
    ldr     x4, [x17, x13, lsl #3]   /* slot offset */
    cbz     x4, 4f
    add     x4, x20, x4
4:  add     x5, x16, #Q35_LM_SLOTS
    str     x4, [x5, x13, lsl #3]
    add     x13, x13, #1
    b       .qmi_copy_slots
.qmi_slots_done:
    /* allocate state */
    cbnz    w15, .qmi_linear_state
    /* full attn: K and V caches, fp32, [max_seq * n_kv_heads * head_dim] */
    ldr     w4, [x20, #HDR_N_KV_HEADS]
    ldr     w5, [x20, #HDR_HEAD_DIM]
    mul     w4, w4, w5
    ldr     x5, [x19, #CTX_MAX_SEQ]
    mul     x4, x4, x5
    lsl     x4, x4, #2               /* bytes */
    add     x4, x4, #63
    and     x4, x4, #-64
    mov     x5, x27; add x27, x27, x4; str x5, [x16, #Q35_LM_KV_BASE]
    str     xzr, [x16, #Q35_LM_STATE_BASE]
    add     x27, x27, x4              /* V cache */
    b       .qmi_layer_next
.qmi_linear_state:
    /* conv state: (conv_k-1) * conv_channels * 4 */
    ldr     w4, [x20, #V3_HDR_CONV_K]
    sub     w4, w4, #1
    ldr     w5, [x20, #V3_HDR_N_LIN_K_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    mul     w5, w5, w6
    ldr     w6, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w6, w6, w7
    add     w5, w5, w5
    add     w5, w5, w6               /* conv_channels */
    mul     w4, w4, w5
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    mov     x5, x27; add x27, x27, x4
    /* S state: n_v * k_dim * v_dim * 4 */
    ldr     w4, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w4, w4, w6
    mul     w4, w4, w7
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    mov     x6, x27; add x27, x27, x4
    /* store: STATE_BASE points to conv_state; KV_BASE points to S state (reuse field) */
    str     x6, [x16, #Q35_LM_KV_BASE]      /* S state */
    str     x5, [x16, #Q35_LM_STATE_BASE]    /* conv state */
.qmi_layer_next:
    add     x12, x12, #1
    b       .qmi_layer_loop

.qmi_layers_done:

    /* init rope inv_freq for partial rope (rot_dim) */
    ldr     s0, [x20, #HDR_ROPE_THETA]
    ldr     x0, [x19, #Q35_CTX_BUF_INV_FREQ]
    ldr     w1, [x19, #Q35_CTX_ROT_DIM]
    bl      init_rope_freqs

    /* fixup per-layer state pointers (offsets relative to arena base before fixup) */
    ldr     x0, [x19, #CTX_ARENA_BASE]
    ldr     x11, [x19, #Q35_CTX_LAYER_META]
    mov     x12, xzr
.qmi_fixup_layers:
    cmp     x12, x24
    b.hs    .qmi_fixup_done
    mov     x13, #Q35_LM_SIZE
    madd    x16, x12, x13, x11
    ldr     x4, [x16, #Q35_LM_KV_BASE]
    cbz     x4, 5f
    add     x4, x0, x4
    str     x4, [x16, #Q35_LM_KV_BASE]
5:  ldr     x4, [x16, #Q35_LM_STATE_BASE]
    cbz     x4, 6f
    add     x4, x0, x4
    str     x4, [x16, #Q35_LM_STATE_BASE]
6:  add     x12, x12, #1
    b       .qmi_fixup_layers
.qmi_fixup_done:
    /* Arena is anonymous MAP_PRIVATE: kernel zero-fills pages. KV/S/conv are
       already zero at init; runtime reset (qwen35_reset_state) clears S/conv
       between requests. Skip the redundant 1.5+ GiB init memset on 64k models. */
    /* allocate S/conv checkpoints for server prefix reuse (5 slots) */
    ldr     x11, [x19, #Q35_CTX_LAYER_META]
    mov     x12, xzr
    mov     x25, xzr                    /* slot_bytes */
    mov     w14, w24
.qmi_ckpt_size:
    cmp     x12, x14
    b.hs    .qmi_ckpt_alloc
    mov     x15, #Q35_LM_SIZE
    madd    x16, x12, x15, x11
    ldr     w15, [x16, #Q35_LM_TYPE]
    cbz     w15, .qmi_ckpt_next
    ldr     w4, [x20, #V3_HDR_CONV_K]
    sub     w4, w4, #1
    ldr     w5, [x20, #V3_HDR_N_LIN_K_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    mul     w5, w5, w6
    ldr     w6, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w6, w6, w7
    add     w5, w5, w5
    add     w5, w5, w6
    mul     w4, w4, w5
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    add     x25, x25, x4
    ldr     w4, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w4, w4, w6
    mul     w4, w4, w7
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    add     x25, x25, x4
.qmi_ckpt_next:
    add     x12, x12, #1
    b       .qmi_ckpt_size
.qmi_ckpt_alloc:
    cbz     x25, .qmi_ckpt_off
    mov     x26, #2                     /* nslots: 0=end, 1=stride */
    mul     x0, x25, x26
    bl      sys_mmap_anon
    cmp     x0, #0
    b.lt    .qmi_ckpt_off
    adrl    x9, q35_ckpt_base
    str     x0, [x9]
    adrl    x9, q35_ckpt_slot_bytes
    str     x25, [x9]
    adrl    x9, q35_ckpt_nslots
    mov     x10, #2
    str     x10, [x9]
    b       .qmi_ckpt_done
.qmi_ckpt_off:
    adrl    x9, q35_ckpt_base
    str     xzr, [x9]
    adrl    x9, q35_ckpt_slot_bytes
    str     xzr, [x9]
    adrl    x9, q35_ckpt_nslots
    str     xzr, [x9]
.qmi_ckpt_done:
    mov     x0, xzr
    b       .qmi_ret


    .globl qwen35_reset_state
qwen35_reset_state:
    stp     x29, x30, [sp, #-80]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x0                 /* ctx */
    ldr     x20, [x19, #CTX_MMAP_BASE]
    ldr     w24, [x19, #CTX_N_LAYERS]
    ldr     x11, [x19, #Q35_CTX_LAYER_META]
    mov     x12, xzr
.qrs_zero_layers:
    cmp     x12, x24
    b.hs    .qrs_zero_done
    mov     x13, #Q35_LM_SIZE
    madd    x16, x12, x13, x11
    ldr     w15, [x16, #Q35_LM_TYPE]
    cbnz    w15, .qrs_zero_linear
    /* full attn: K/V need no reset. Attention reads only positions 0..pos and
       every request rewrites those rows before reading them, so stale rows
       beyond pos are unreachable. Zeroing the whole max_seq arena here cost
       ~1.5 GiB of memset per request on the 64k model. */
    b       .qrs_zero_next
.qrs_zero_linear:
    /* conv state */
    ldr     w4, [x20, #V3_HDR_CONV_K]
    sub     w4, w4, #1
    ldr     w5, [x20, #V3_HDR_N_LIN_K_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    mul     w5, w5, w6
    ldr     w6, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w6, w6, w7
    add     w5, w5, w5
    add     w5, w5, w6
    mul     w4, w4, w5
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    ldr     x0, [x16, #Q35_LM_STATE_BASE]
    mov     x1, x4
    bl      .qmi_bzero
    /* S state */
    ldr     w4, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w4, w4, w6
    mul     w4, w4, w7
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    ldr     x0, [x16, #Q35_LM_KV_BASE]
    mov     x1, x4
    bl      .qmi_bzero
.qrs_zero_next:
    add     x12, x12, #1
    b       .qrs_zero_layers
.qrs_zero_done:
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

/* Snapshot/restore S/conv state for server prefix reuse.
 * x0 = ctx, x1 = slot index. No-op if ckpt not allocated or slot out of range. */
    .globl qwen35_snapshot_slot
qwen35_snapshot_slot:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x22, x1                     /* slot */
    adrl    x9, q35_ckpt_base
    ldr     x21, [x9]
    cbz     x21, .qss_done
    adrl    x9, q35_ckpt_nslots
    ldr     x10, [x9]
    cmp     x22, x10
    b.hs    .qss_done
    adrl    x9, q35_ckpt_slot_bytes
    ldr     x10, [x9]
    madd    x21, x22, x10, x21          /* dst cursor */
    ldr     x20, [x19, #CTX_MMAP_BASE]
    ldr     w24, [x19, #CTX_N_LAYERS]
    ldr     x11, [x19, #Q35_CTX_LAYER_META]
    mov     x12, xzr
.qss_loop:
    cmp     x12, x24
    b.hs    .qss_done
    mov     x13, #Q35_LM_SIZE
    madd    x16, x12, x13, x11
    ldr     w15, [x16, #Q35_LM_TYPE]
    cbz     w15, .qss_next              /* full-attn: no S/conv */
    /* conv bytes */
    ldr     w4, [x20, #V3_HDR_CONV_K]
    sub     w4, w4, #1
    ldr     w5, [x20, #V3_HDR_N_LIN_K_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    mul     w5, w5, w6
    ldr     w6, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w6, w6, w7
    add     w5, w5, w5
    add     w5, w5, w6
    mul     w4, w4, w5
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    mov     x25, x4
    mov     x0, x21
    ldr     x1, [x16, #Q35_LM_STATE_BASE]
    mov     x2, x25
    bl      .qmi_bcopy
    add     x21, x21, x25
    /* S bytes */
    ldr     w4, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w4, w4, w6
    mul     w4, w4, w7
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    mov     x25, x4
    mov     x0, x21
    ldr     x1, [x16, #Q35_LM_KV_BASE]
    mov     x2, x25
    bl      .qmi_bcopy
    add     x21, x21, x25
.qss_next:
    add     x12, x12, #1
    b       .qss_loop
.qss_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

    .globl qwen35_restore_slot
qwen35_restore_slot:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x22, x1
    adrl    x9, q35_ckpt_base
    ldr     x21, [x9]
    cbz     x21, .qrsn_done
    adrl    x9, q35_ckpt_nslots
    ldr     x10, [x9]
    cmp     x22, x10
    b.hs    .qrsn_done
    adrl    x9, q35_ckpt_slot_bytes
    ldr     x10, [x9]
    madd    x21, x22, x10, x21
    ldr     x20, [x19, #CTX_MMAP_BASE]
    ldr     w24, [x19, #CTX_N_LAYERS]
    ldr     x11, [x19, #Q35_CTX_LAYER_META]
    mov     x12, xzr
.qrsn_loop:
    cmp     x12, x24
    b.hs    .qrsn_done
    mov     x13, #Q35_LM_SIZE
    madd    x16, x12, x13, x11
    ldr     w15, [x16, #Q35_LM_TYPE]
    cbz     w15, .qrsn_next
    /* conv bytes */
    ldr     w4, [x20, #V3_HDR_CONV_K]
    sub     w4, w4, #1
    ldr     w5, [x20, #V3_HDR_N_LIN_K_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    mul     w5, w5, w6
    ldr     w6, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w6, w6, w7
    add     w5, w5, w5
    add     w5, w5, w6
    mul     w4, w4, w5
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    mov     x25, x4
    ldr     x0, [x16, #Q35_LM_STATE_BASE]
    mov     x1, x21
    mov     x2, x25
    bl      .qmi_bcopy
    add     x21, x21, x25
    /* S bytes */
    ldr     w4, [x20, #V3_HDR_N_LIN_V_HEADS]
    ldr     w6, [x20, #V3_HDR_LIN_K_DIM]
    ldr     w7, [x20, #V3_HDR_LIN_V_DIM]
    mul     w4, w4, w6
    mul     w4, w4, w7
    uxtw    x4, w4
    lsl     x4, x4, #2
    add     x4, x4, #63
    and     x4, x4, #-64
    mov     x25, x4
    ldr     x0, [x16, #Q35_LM_KV_BASE]
    mov     x1, x21
    mov     x2, x25
    bl      .qmi_bcopy
    add     x21, x21, x25
.qrsn_next:
    add     x12, x12, #1
    b       .qrsn_loop
.qrsn_done:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

.qmi_bzero:
    /* x0=ptr, x1=bytes (multiple of 8 not required) */
    cbz     x1, 9f
7:  cmp     x1, #8
    b.lo    8f
    str     xzr, [x0], #8
    sub     x1, x1, #8
    cbnz    x1, 7b
    ret
8:  strb    wzr, [x0], #1
    subs    x1, x1, #1
    b.ne    8b
9:  ret

.qmi_bcopy:
    /* x0=dst, x1=src, x2=bytes */
    cbz     x2, .Lbcpy_done
.Lbcpy_qw:
    cmp     x2, #8
    b.lo    .Lbcpy_b
    ldr     x3, [x1], #8
    str     x3, [x0], #8
    sub     x2, x2, #8
    cbnz    x2, .Lbcpy_qw
    ret
.Lbcpy_b:
    ldrb    w3, [x1], #1
    strb    w3, [x0], #1
    subs    x2, x2, #1
    b.ne    .Lbcpy_b
.Lbcpy_done:
    ret

.qmi_bad:
    adrl    x9, .Lerr_bad_v3
    adrl    x10, g_model_err
    str     x9, [x10]
    mov     x0, #-5
    b       .qmi_ret
.qmi_oom:
    adrl    x9, .Lerr_oom_v3
    adrl    x10, g_model_err
    str     x9, [x10]
    mov     x0, #-4
.qmi_ret:
    ldr     x24, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #128
    ret






/* void qwen35_forward(ctx* x0, uint32 token x1, uint64 pos x2, int compute_logits x3)
 * Scalar-correct P3/P4 bring-up. Single-token only.
 */
    .set QF_POS,  96
    .set QF_LOG,  104
    .set QF_LP,   112
    .set QF_LI,   120
    .set QF_DIM,  128
    .set QF_BASE, 136
    .set QF_NL,   144
    .set QF_EPS,  152
    .set QF_SCRATCH_LR, 160
    .set QF_POS1, 192
.global qwen35_forward_2tok

    .globl qwen35_forward_4tok
qwen35_forward_4tok:
    stp     x29, x30, [sp, #-320]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x29, sp
    mov     x19, x0
    mov     w20, w1                         /* tok0 */
    str     x2, [sp, #QF_POS]
    str     x3, [sp, #QF_LOG]               /* compute_logits for tok3 */
    str     x4, [sp, #176]                  /* tok1 */
    str     x5, [sp, #184]                  /* tok2 */
    str     x6, [sp, #216]                  /* tok3 */
    ldr     x9, [x19, #CTX_MMAP_BASE]
    str     x9, [sp, #QF_BASE]
    ldr     w9, [x19, #CTX_DIM]
    str     x9, [sp, #QF_DIM]
    ldr     w9, [x19, #CTX_N_LAYERS]
    str     x9, [sp, #QF_NL]
    ldr     x9, [sp, #QF_BASE]
    ldr     w9, [x9, #HDR_RMS_EPS]
    str     w9, [sp, #QF_EPS]
    ldr     x9, [sp, #QF_POS]
    add     x9, x9, #1
    str     x9, [sp, #QF_POS1]                 /* pos+1 (for compat) */

    /* embed tok0 -> BUF_X */
    ldr     x25, [sp, #QF_BASE]
    ldr     x10, [x25, #HDR_OFF_EMBED]
    add     x10, x25, x10
    ldr     w11, [x19, #CTX_DIM]
    lsr     w12, w11, #5
    lsl     w12, w12, #1
    add     w12, w11, w12
    umaddl  x0, w20, w12, x10
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    mov     w2, w11
    mov     w3, #1
    bl      dequant_row_q8_0
    /* embed tok1 -> q35_buf_x1 */
    ldr     w20, [sp, #176]
    ldr     x25, [sp, #QF_BASE]
    ldr     x10, [x25, #HDR_OFF_EMBED]
    add     x10, x25, x10
    ldr     w11, [x19, #CTX_DIM]
    lsr     w12, w11, #5
    lsl     w12, w12, #1
    add     w12, w11, w12
    umaddl  x0, w20, w12, x10
    adrp    x1, q35_buf_x1; add x1, x1, :lo12:q35_buf_x1; ldr x1, [x1]
    mov     w2, w11
    mov     w3, #1
    bl      dequant_row_q8_0
    /* embed tok2 -> q35_buf_x2 */
    ldr     w20, [sp, #184]
    ldr     x25, [sp, #QF_BASE]
    ldr     x10, [x25, #HDR_OFF_EMBED]
    add     x10, x25, x10
    ldr     w11, [x19, #CTX_DIM]
    lsr     w12, w11, #5
    lsl     w12, w12, #1
    add     w12, w11, w12
    umaddl  x0, w20, w12, x10
    adrp    x1, q35_buf_x2; add x1, x1, :lo12:q35_buf_x2; ldr x1, [x1]
    mov     w2, w11
    mov     w3, #1
    bl      dequant_row_q8_0
    /* embed tok3 -> q35_buf_x3 */
    ldr     w20, [sp, #216]
    ldr     x25, [sp, #QF_BASE]
    ldr     x10, [x25, #HDR_OFF_EMBED]
    add     x10, x25, x10
    ldr     w11, [x19, #CTX_DIM]
    lsr     w12, w11, #5
    lsl     w12, w12, #1
    add     w12, w11, w12
    umaddl  x0, w20, w12, x10
    adrp    x1, q35_buf_x3; add x1, x1, :lo12:q35_buf_x3; ldr x1, [x1]
    mov     w2, w11
    mov     w3, #1
    bl      dequant_row_q8_0

    /* layer loop */
    mov     x27, xzr
    str     x27, [sp, #QF_LI]
.qf4_layer_loop:
    ldr     x27, [sp, #QF_LI]
    ldr     x9, [sp, #QF_NL]
    cmp     x27, x9
    b.hs    .qf4_layers_done
    mov     x10, #Q35_LM_SIZE
    mul     x10, x27, x10
    ldr     x26, [x19, #Q35_CTX_LAYER_META]
    add     x26, x26, x10
    str     x26, [sp, #QF_LP]

    ldr     x26, [sp, #QF_LP]
    ldr     w9, [x26, #Q35_LM_TYPE]
    cbnz    w9, .qf4_do_delta
    bl      .qf_full_attn_4tok
    b       .qf4_do_mlp
.qf4_do_delta:
    bl      .qf_delta_net_4tok
.qf4_do_mlp:
    ldr     x26, [sp, #QF_LP]
    bl      .qf_layer_mlp_body_4tok

    ldr     x27, [sp, #QF_LI]
    add     x27, x27, #1
    str     x27, [sp, #QF_LI]
    b       .qf4_layer_loop

.qf4_layers_done:
    /* final norm + logits for tok3 only */
    ldr     x3, [sp, #QF_LOG]
    cbz     x3, .qf4_ret
    /* copy tok3 X -> BUF_X */
    adrp    x0, q35_buf_x3; add x0, x0, :lo12:q35_buf_x3; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_copy_f32
    /* final norm */
    ldr     x25, [sp, #QF_BASE]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x25, #HDR_OFF_FINAL_NORM]
    add     x2, x25, x2
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [x25, #HDR_RMS_EPS]
    bl      rmsnorm
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    ldr     x25, [sp, #QF_BASE]
    ldr     x0, [x25, #HDR_OFF_EMBED]
    add     x0, x25, x0
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    ldr     w3, [x19, #CTX_DIM]
    mov     x4, xzr
    ldr     w5, [x19, #CTX_VOCAB_SIZE]
    mov     x6, #1
    bl      matmul_q8_0_range
.qf4_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #320
    ret

qwen35_forward_2tok:
    stp     x29, x30, [sp, #-256]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x29, sp
    mov     x19, x0
    mov     w20, w1                         /* tok0 */
    str     x2, [sp, #QF_POS]
    str     x3, [sp, #QF_LOG]               /* compute_logits for tok1 */
    str     x4, [sp, #176]                  /* tok1 */
    ldr     x9, [x19, #CTX_MMAP_BASE]
    str     x9, [sp, #QF_BASE]
    ldr     w9, [x19, #CTX_DIM]
    str     x9, [sp, #QF_DIM]
    ldr     w9, [x19, #CTX_N_LAYERS]
    str     x9, [sp, #QF_NL]
    ldr     x9, [sp, #QF_BASE]
    ldr     w9, [x9, #HDR_RMS_EPS]
    str     w9, [sp, #QF_EPS]
    ldr     x9, [sp, #QF_POS]
    add     x9, x9, #1
    str     x9, [sp, #QF_POS1]                 /* pos+1 */

    /* embed tok0 -> BUF_X */
    ldr     x23, [x19, #Q35_CTX_BUF_X]
    ldr     x25, [sp, #QF_BASE]
    ldr     x10, [x25, #HDR_OFF_EMBED]
    add     x10, x25, x10
    ldr     w11, [x19, #CTX_DIM]
    lsr     w12, w11, #5
    lsl     w12, w12, #1
    add     w12, w11, w12
    umaddl  x0, w20, w12, x10
    mov     x1, x23
    mov     w2, w11
    mov     w3, #1
    bl      dequant_row_q8_0
    /* embed tok1 -> q35_buf_x1 */
    ldr     w20, [sp, #176]
    adrp    x1, q35_buf_x1; add x1, x1, :lo12:q35_buf_x1; ldr x1, [x1]
    ldr     x25, [sp, #QF_BASE]
    ldr     x10, [x25, #HDR_OFF_EMBED]
    add     x10, x25, x10
    ldr     w11, [x19, #CTX_DIM]
    lsr     w12, w11, #5
    lsl     w12, w12, #1
    add     w12, w11, w12
    umaddl  x0, w20, w12, x10
    mov     w2, w11
    mov     w3, #1
    bl      dequant_row_q8_0

    /* layer loop */
    mov     x27, xzr
    str     x27, [sp, #QF_LI]
.qf2_layer_loop:
    ldr     x27, [sp, #QF_LI]
    ldr     x9, [sp, #QF_NL]
    cmp     x27, x9
    b.hs    .qf2_layers_done
    mov     x10, #Q35_LM_SIZE
    mul     x10, x27, x10
    ldr     x26, [x19, #Q35_CTX_LAYER_META]
    add     x26, x26, x10
    str     x26, [sp, #QF_LP]

    ldr     x26, [sp, #QF_LP]
    ldr     w9, [x26, #Q35_LM_TYPE]
    cbnz    w9, .qf2_do_delta
    bl      .qf_full_attn_2tok
    b       .qf2_do_mlp
.qf2_do_delta:
    bl      .qf_delta_net_2tok
.qf2_do_mlp:
    ldr     x26, [sp, #QF_LP]
    /* batched MLP */
    bl      .qf_layer_mlp_body_2tok

    ldr     x27, [sp, #QF_LI]
    add     x27, x27, #1
    str     x27, [sp, #QF_LI]
    b       .qf2_layer_loop

.qf2_layers_done:
    /* final norm + logits for tok1 only */
    ldr     x3, [sp, #QF_LOG]
    cbz     x3, .qf2_ret
    /* copy tok1 X -> BUF_X */
    adrp    x0, q35_buf_x1; add x0, x0, :lo12:q35_buf_x1; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_copy_f32
    /* final norm */
    ldr     x25, [sp, #QF_BASE]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x25, #HDR_OFF_FINAL_NORM]
    add     x2, x25, x2
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [x25, #HDR_RMS_EPS]
    bl      rmsnorm
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    ldr     x25, [sp, #QF_BASE]
    ldr     x0, [x25, #HDR_OFF_EMBED]
    add     x0, x25, x0
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    ldr     w3, [x19, #CTX_DIM]
    mov     x4, xzr
    ldr     w5, [x19, #CTX_VOCAB_SIZE]
    mov     x6, #1
    bl      matmul_q8_0_range
.qf2_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #256
    ret

qwen35_forward:
    stp     x29, x30, [sp, #-256]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x29, sp
    mov     x19, x0
    mov     w20, w1
    str     x2, [sp, #QF_POS]
    str     x3, [sp, #QF_LOG]
    ldr     x9, [x19, #CTX_MMAP_BASE]
    str     x9, [sp, #QF_BASE]
    ldr     w9, [x19, #CTX_DIM]
    str     x9, [sp, #QF_DIM]
    ldr     w9, [x19, #CTX_N_LAYERS]
    str     x9, [sp, #QF_NL]
    ldr     x9, [sp, #QF_BASE]
    ldr     w9, [x9, #HDR_RMS_EPS]
    str     w9, [sp, #QF_EPS]

    /* embed */
    ldr     x23, [x19, #Q35_CTX_BUF_X]
    ldr     x25, [sp, #QF_BASE]
    ldr     x10, [x25, #HDR_OFF_EMBED]
    add     x10, x25, x10
    ldr     w11, [x19, #CTX_DIM]
    lsr     w12, w11, #5
    lsl     w12, w12, #1
    add     w12, w11, w12
    umaddl  x0, w20, w12, x10
    mov     x1, x23
    mov     w2, w11
    mov     w3, #1
    bl      dequant_row_q8_0

    mov     x27, xzr
    str     x27, [sp, #QF_LI]
.qf_layer_loop:
    ldr     x27, [sp, #QF_LI]
    ldr     x9, [sp, #QF_NL]
    cmp     x27, x9
    b.hs    .qf_layers_done
    mov     x10, #Q35_LM_SIZE
    mul     x10, x27, x10
    ldr     x26, [x19, #Q35_CTX_LAYER_META]
    add     x26, x26, x10
    str     x26, [sp, #QF_LP]
    bl      .qf_layer_attn_body
    bl      .qf_layer_mlp_body
    ldr     x27, [sp, #QF_LI]
    add     x27, x27, #1
    str     x27, [sp, #QF_LI]
    b       .qf_layer_loop

.qf_layer_attn_body:
    str     x30, [sp, #QF_SCRATCH_LR]
    /* in_norm */
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm

    ldr     x26, [sp, #QF_LP]
    ldr     w9, [x26, #Q35_LM_TYPE]
    cbnz    w9, .qf_do_delta
    bl      .qf_full_attn
    b       .qf_after_attn
.qf_do_delta:
    bl      .qf_delta_net
.qf_after_attn:
    ldr     x30, [sp, #QF_SCRATCH_LR]
    ret

.qf_layer_mlp_body:
    str     x30, [sp, #QF_SCRATCH_LR]
    /* post_norm */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x26, #Q35_LM_SLOTS + 1*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm

    /* MLP gate_up: M=2*hidden, K=dim */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 4*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_BUF_UP]
    ldr     w3, [x19, #CTX_DIM]              /* K */
    mov     x4, xzr                          /* first row */
    ldr     w5, [x19, #CTX_HIDDEN_DIM]
    lsl     w5, w5, #1                       /* end row = M */
    bl      matmul_q4_0_range
    /* silu(gate)*up */
    ldr     w4, [x19, #CTX_HIDDEN_DIM]
    ldr     x0, [x19, #Q35_CTX_BUF_UP]
    bl      .qf_silu_mul_hidden
    /* down_proj needs quantized gate*up */
    ldr     w1, [x19, #CTX_HIDDEN_DIM]
    ldr     x0, [x19, #Q35_CTX_BUF_UP]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 5*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_BUF_TMP]
    ldr     w3, [x19, #CTX_HIDDEN_DIM]       /* K */
    mov     x4, xzr                          /* first row */
    ldr     w5, [x19, #CTX_DIM]              /* end row = M */
    bl      matmul_q4_0_range
    ldr     x0, [x19, #Q35_CTX_BUF_X]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    ldr     x30, [sp, #QF_SCRATCH_LR]
    ret

.qf_silu_mul_hidden:
    /* x0=up/gate buf, w4=hidden. silu(gate)*up in place. */
    str     x30, [sp, #168]
    uxtw    x1, w4
    add     x1, x0, x1, lsl #2
    mov     w2, w4
1:  cbz     w2, 2f
    ldr     s0, [x0]
    ldr     s1, [x1], #4
    fmov    s16, s0
    bl      .qf_sigmoid_s0
    fmul    s0, s16, s2
    fmul    s0, s0, s1
    str     s0, [x0], #4
    sub     w2, w2, #1
    b       1b
2:  ldr     x30, [sp, #168]
    ret

.qf_swap_x_x1:
    /* swap BUF_X <-> q35_buf_x1, BUF_XN <-> q35_buf_xn1 */
    ldr     x9, [x19, #Q35_CTX_BUF_X]
    adrp    x10, q35_buf_x1; add x10, x10, :lo12:q35_buf_x1
    ldr     x11, [x10]
    str     x11, [x19, #Q35_CTX_BUF_X]
    str     x9, [x10]
    ldr     x9, [x19, #Q35_CTX_BUF_XN]
    adrp    x10, q35_buf_xn1; add x10, x10, :lo12:q35_buf_xn1
    ldr     x11, [x10]
    str     x11, [x19, #Q35_CTX_BUF_XN]
    str     x9, [x10]
    ret

.qf_swap_x_x2:
    /* swap BUF_X <-> q35_buf_x2, BUF_XN <-> q35_buf_xn2 */
    ldr     x9, [x19, #Q35_CTX_BUF_X]
    adrp    x10, q35_buf_x2; add x10, x10, :lo12:q35_buf_x2
    ldr     x11, [x10]
    str     x11, [x19, #Q35_CTX_BUF_X]
    str     x9, [x10]
    ldr     x9, [x19, #Q35_CTX_BUF_XN]
    adrp    x10, q35_buf_xn2; add x10, x10, :lo12:q35_buf_xn2
    ldr     x11, [x10]
    str     x11, [x19, #Q35_CTX_BUF_XN]
    str     x9, [x10]
    ret

.qf_swap_x_x3:
    /* swap BUF_X <-> q35_buf_x3, BUF_XN <-> q35_buf_xn3 */
    ldr     x9, [x19, #Q35_CTX_BUF_X]
    adrp    x10, q35_buf_x3; add x10, x10, :lo12:q35_buf_x3
    ldr     x11, [x10]
    str     x11, [x19, #Q35_CTX_BUF_X]
    str     x9, [x10]
    ldr     x9, [x19, #Q35_CTX_BUF_XN]
    adrp    x10, q35_buf_xn3; add x10, x10, :lo12:q35_buf_xn3
    ldr     x11, [x10]
    str     x11, [x19, #Q35_CTX_BUF_XN]
    str     x9, [x10]
    ret

.qf_layer_mlp_body_2tok:
    /* tok0 in BUF_X/XN/UP/TMP/WORK_A, tok1 in q35_buf_x1/xn1/up1/tmp1/WORK_B */
    str     x30, [sp, #QF_SCRATCH_LR]
    /* post_norm tok0 */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x26, #Q35_LM_SLOTS + 1*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    /* post_norm tok1 */
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    adrp    x1, q35_buf_x1;  add x1, x1, :lo12:q35_buf_x1;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 1*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm

    /* quantize tok0 xn -> WORK_A */
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    /* quantize tok1 xn -> WORK_B */
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0

    /* gate_up 2tok: M=2*hidden, K=dim */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 4*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    ldr     x3, [x19, #Q35_CTX_BUF_UP]
    adrp    x4, q35_buf_up1; add x4, x4, :lo12:q35_buf_up1; ldr x4, [x4]
    ldr     w5, [x19, #CTX_DIM]
    mov     x6, xzr
    ldr     w7, [x19, #CTX_HIDDEN_DIM]
    lsl     w7, w7, #1
    bl      matmul_q4_0_2tok_range

    /* silu tok0 */
    ldr     w4, [x19, #CTX_HIDDEN_DIM]
    ldr     x0, [x19, #Q35_CTX_BUF_UP]
    bl      .qf_silu_mul_hidden
    /* silu tok1 */
    ldr     w4, [x19, #CTX_HIDDEN_DIM]
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    bl      .qf_silu_mul_hidden

    /* quantize tok0 up -> WORK_A */
    ldr     w1, [x19, #CTX_HIDDEN_DIM]
    ldr     x0, [x19, #Q35_CTX_BUF_UP]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    /* quantize tok1 up -> WORK_B */
    ldr     w1, [x19, #CTX_HIDDEN_DIM]
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0

    /* down_proj 2tok */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 5*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    ldr     x3, [x19, #Q35_CTX_BUF_TMP]
    adrp    x4, q35_buf_tmp1; add x4, x4, :lo12:q35_buf_tmp1; ldr x4, [x4]
    ldr     w5, [x19, #CTX_HIDDEN_DIM]
    mov     x6, xzr
    ldr     w7, [x19, #CTX_DIM]
    bl      matmul_q4_0_2tok_range

    /* residual tok0 */
    ldr     x0, [x19, #Q35_CTX_BUF_X]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    /* residual tok1 */
    adrp    x0, q35_buf_x1;   add x0, x0, :lo12:q35_buf_x1;   ldr x0, [x0]
    adrp    x1, q35_buf_tmp1; add x1, x1, :lo12:q35_buf_tmp1; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    ldr     x30, [sp, #QF_SCRATCH_LR]
    ret


.qf_layer_mlp_body_4tok:
    /* tok0: BUF_X/XN/UP/TMP/WORK_A, tok1: x1/xn1/up1/tmp1/WORK_B,
       tok2: x2/xn2/up2/tmp2/WORK_C, tok3: x3/xn3/up3/tmp3/WORK_D */
    str     x30, [sp, #QF_SCRATCH_LR]
    /* post_norm tok0..3 */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x26, #Q35_LM_SLOTS + 1*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    adrp    x1, q35_buf_x1;  add x1, x1, :lo12:q35_buf_x1;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 1*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn2; add x0, x0, :lo12:q35_buf_xn2; ldr x0, [x0]
    adrp    x1, q35_buf_x2;  add x1, x1, :lo12:q35_buf_x2;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 1*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn3; add x0, x0, :lo12:q35_buf_xn3; ldr x0, [x0]
    adrp    x1, q35_buf_x3;  add x1, x1, :lo12:q35_buf_x3;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 1*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm

    /* quantize xn0..3 -> WORK_A..D */
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn2; add x0, x0, :lo12:q35_buf_xn2; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    adrp    x2, q35_work_c; add x2, x2, :lo12:q35_work_c; ldr x2, [x2]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn3; add x0, x0, :lo12:q35_buf_xn3; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    adrp    x2, q35_work_d; add x2, x2, :lo12:q35_work_d; ldr x2, [x2]
    bl      quantize_x_q8_0

    /* gate_up 4tok: M=2*hidden, K=dim */
    ldr     x9, [x19, #Q35_CTX_WORK_A]
    str     x9, [sp, #256]
    ldr     x9, [x19, #Q35_CTX_WORK_B]
    str     x9, [sp, #264]
    adrp    x9, q35_work_c; add x9, x9, :lo12:q35_work_c; ldr x9, [x9]
    str     x9, [sp, #272]
    adrp    x9, q35_work_d; add x9, x9, :lo12:q35_work_d; ldr x9, [x9]
    str     x9, [sp, #280]
    ldr     x9, [x19, #Q35_CTX_BUF_UP]
    str     x9, [sp, #288]
    adrp    x9, q35_buf_up1; add x9, x9, :lo12:q35_buf_up1; ldr x9, [x9]
    str     x9, [sp, #296]
    adrp    x9, q35_buf_up2; add x9, x9, :lo12:q35_buf_up2; ldr x9, [x9]
    str     x9, [sp, #304]
    adrp    x9, q35_buf_up3; add x9, x9, :lo12:q35_buf_up3; ldr x9, [x9]
    str     x9, [sp, #312]
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 4*8]
    add     x1, sp, #256
    ldr     w2, [x19, #CTX_DIM]
    mov     x3, xzr
    ldr     w4, [x19, #CTX_HIDDEN_DIM]
    lsl     w4, w4, #1
    bl      matmul_q4_0_4tok_range

    /* silu tok0..3 */
    ldr     w4, [x19, #CTX_HIDDEN_DIM]
    ldr     x0, [x19, #Q35_CTX_BUF_UP]
    bl      .qf_silu_mul_hidden
    ldr     w4, [x19, #CTX_HIDDEN_DIM]
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    bl      .qf_silu_mul_hidden
    ldr     w4, [x19, #CTX_HIDDEN_DIM]
    adrp    x0, q35_buf_up2; add x0, x0, :lo12:q35_buf_up2; ldr x0, [x0]
    bl      .qf_silu_mul_hidden
    ldr     w4, [x19, #CTX_HIDDEN_DIM]
    adrp    x0, q35_buf_up3; add x0, x0, :lo12:q35_buf_up3; ldr x0, [x0]
    bl      .qf_silu_mul_hidden

    /* quantize up0..3 -> WORK_A..D */
    ldr     x0, [x19, #Q35_CTX_BUF_UP]
    ldr     w1, [x19, #CTX_HIDDEN_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     w1, [x19, #CTX_HIDDEN_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_up2; add x0, x0, :lo12:q35_buf_up2; ldr x0, [x0]
    ldr     w1, [x19, #CTX_HIDDEN_DIM]
    adrp    x2, q35_work_c; add x2, x2, :lo12:q35_work_c; ldr x2, [x2]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_up3; add x0, x0, :lo12:q35_buf_up3; ldr x0, [x0]
    ldr     w1, [x19, #CTX_HIDDEN_DIM]
    adrp    x2, q35_work_d; add x2, x2, :lo12:q35_work_d; ldr x2, [x2]
    bl      quantize_x_q8_0

    /* down_proj 4tok */
    ldr     x9, [x19, #Q35_CTX_WORK_A]
    str     x9, [sp, #256]
    ldr     x9, [x19, #Q35_CTX_WORK_B]
    str     x9, [sp, #264]
    adrp    x9, q35_work_c; add x9, x9, :lo12:q35_work_c; ldr x9, [x9]
    str     x9, [sp, #272]
    adrp    x9, q35_work_d; add x9, x9, :lo12:q35_work_d; ldr x9, [x9]
    str     x9, [sp, #280]
    ldr     x9, [x19, #Q35_CTX_BUF_TMP]
    str     x9, [sp, #288]
    adrp    x9, q35_buf_tmp1; add x9, x9, :lo12:q35_buf_tmp1; ldr x9, [x9]
    str     x9, [sp, #296]
    adrp    x9, q35_buf_tmp2; add x9, x9, :lo12:q35_buf_tmp2; ldr x9, [x9]
    str     x9, [sp, #304]
    adrp    x9, q35_buf_tmp3; add x9, x9, :lo12:q35_buf_tmp3; ldr x9, [x9]
    str     x9, [sp, #312]
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 5*8]
    add     x1, sp, #256
    ldr     w2, [x19, #CTX_HIDDEN_DIM]
    mov     x3, xzr
    ldr     w4, [x19, #CTX_DIM]
    bl      matmul_q4_0_4tok_range

    /* residual tok0..3 */
    ldr     x0, [x19, #Q35_CTX_BUF_X]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x1;   add x0, x0, :lo12:q35_buf_x1;   ldr x0, [x0]
    adrp    x1, q35_buf_tmp1; add x1, x1, :lo12:q35_buf_tmp1; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x2;   add x0, x0, :lo12:q35_buf_x2;   ldr x0, [x0]
    adrp    x1, q35_buf_tmp2; add x1, x1, :lo12:q35_buf_tmp2; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x3;   add x0, x0, :lo12:q35_buf_x3;   ldr x0, [x0]
    adrp    x1, q35_buf_tmp3; add x1, x1, :lo12:q35_buf_tmp3; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    ldr     x30, [sp, #QF_SCRATCH_LR]
    ret

.qf_delta_net_2tok:
    str     x30, [sp, #QF_SCRATCH_LR]
    /* in_norm tok0 -> BUF_XN */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    /* in_norm tok1 -> XN1 */
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    adrp    x1, q35_buf_x1;  add x1, x1, :lo12:q35_buf_x1;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    /* quantize XN0 -> WORK_A, XN1 -> WORK_B */
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    /* batched qkvz: MIXED0=BUF_MIXED, MIXED1=up1 */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 2*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    ldr     x3, [x19, #Q35_CTX_BUF_MIXED]
    adrp    x4, q35_buf_up1; add x4, x4, :lo12:q35_buf_up1; ldr x4, [x4]
    ldr     w5, [x19, #CTX_DIM]
    mov     x6, xzr
    ldr     w7, [x19, #Q35_CTX_CONV_CH]
    ldr     w9, [x19, #Q35_CTX_Z_DIM]
    add     w7, w7, w9
    bl      matmul_q4_0_2tok_range
    /* split z0: MIXED0[conv_ch .. +z_dim] -> BUF_Z (qkv stays in MIXED0) */
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_CONV_CH]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_Z]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32
    /* tok0 stateful (skip qkvz+out_proj) */
    adrp    x9, q35_skip_qkvz; add x9, x9, :lo12:q35_skip_qkvz
    mov     x10, #1; str x10, [x9]
    adrp    x9, q35_skip_outproj; add x9, x9, :lo12:q35_skip_outproj
    str     x10, [x9]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_delta_net
    /* save att0 (z_dim) */
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    adrp    x1, q35_buf_tmp1; add x1, x1, :lo12:q35_buf_tmp1; ldr x1, [x1]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32
    /* MIXED1 qkv -> BUF_MIXED, z1 -> BUF_Z */
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w2, [x19, #Q35_CTX_CONV_CH]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_CONV_CH]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_Z]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32
    /* tok1: swap, pos+1, run */
    bl      .qf_swap_x_x1
    ldr     x9, [sp, #QF_POS1]; str x9, [sp, #QF_POS]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_delta_net
    /* restore swap/pos/flags */
    bl      .qf_swap_x_x1
    ldr     x9, [sp, #QF_POS1]; sub x9, x9, #1; str x9, [sp, #QF_POS]
    adrp    x9, q35_skip_qkvz; add x9, x9, :lo12:q35_skip_qkvz
    str     xzr, [x9]
    adrp    x9, q35_skip_outproj; add x9, x9, :lo12:q35_skip_outproj
    str     xzr, [x9]

    /* batched out_proj: att0=tmp1 -> TMP0, att1=BUF_ATT -> TMP1(up1) */
    adrp    x0, q35_buf_tmp1; add x0, x0, :lo12:q35_buf_tmp1; ldr x0, [x0]
    ldr     w1, [x19, #Q35_CTX_Z_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    ldr     w1, [x19, #Q35_CTX_Z_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 3*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    ldr     x3, [x19, #Q35_CTX_BUF_TMP]
    adrp    x4, q35_buf_up1; add x4, x4, :lo12:q35_buf_up1; ldr x4, [x4]
    ldr     w5, [x19, #Q35_CTX_Z_DIM]
    mov     x6, xzr
    ldr     w7, [x19, #CTX_DIM]
    bl      matmul_q4_0_2tok_range

    /* residuals */
    ldr     x0, [x19, #Q35_CTX_BUF_X]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x1; add x0, x0, :lo12:q35_buf_x1; ldr x0, [x0]
    adrp    x1, q35_buf_up1; add x1, x1, :lo12:q35_buf_up1; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    ldr     x30, [sp, #QF_SCRATCH_LR]
    ret


.qf_delta_net_4tok:
    str     x30, [sp, #QF_SCRATCH_LR]
    /* save original pos */
    ldr     x9, [sp, #QF_POS]
    str     x9, [sp, #200]

    /* in_norm tok0..3 */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    adrp    x1, q35_buf_x1;  add x1, x1, :lo12:q35_buf_x1;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn2; add x0, x0, :lo12:q35_buf_xn2; ldr x0, [x0]
    adrp    x1, q35_buf_x2;  add x1, x1, :lo12:q35_buf_x2;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn3; add x0, x0, :lo12:q35_buf_xn3; ldr x0, [x0]
    adrp    x1, q35_buf_x3;  add x1, x1, :lo12:q35_buf_x3;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm

    /* quantize XN0..3 -> WORK_A..D */
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn2; add x0, x0, :lo12:q35_buf_xn2; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    adrp    x2, q35_work_c; add x2, x2, :lo12:q35_work_c; ldr x2, [x2]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn3; add x0, x0, :lo12:q35_buf_xn3; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    adrp    x2, q35_work_d; add x2, x2, :lo12:q35_work_d; ldr x2, [x2]
    bl      quantize_x_q8_0

    /* batched qkvz 4tok: MIXED0=BUF_MIXED, MIXED1=up1, MIXED2=up2, MIXED3=up3 */
    ldr     x9, [x19, #Q35_CTX_WORK_A]
    str     x9, [sp, #256]
    ldr     x9, [x19, #Q35_CTX_WORK_B]
    str     x9, [sp, #264]
    adrp    x9, q35_work_c; add x9, x9, :lo12:q35_work_c; ldr x9, [x9]
    str     x9, [sp, #272]
    adrp    x9, q35_work_d; add x9, x9, :lo12:q35_work_d; ldr x9, [x9]
    str     x9, [sp, #280]
    ldr     x9, [x19, #Q35_CTX_BUF_MIXED]
    str     x9, [sp, #288]
    adrp    x9, q35_buf_up1; add x9, x9, :lo12:q35_buf_up1; ldr x9, [x9]
    str     x9, [sp, #296]
    adrp    x9, q35_buf_up2; add x9, x9, :lo12:q35_buf_up2; ldr x9, [x9]
    str     x9, [sp, #304]
    adrp    x9, q35_buf_up3; add x9, x9, :lo12:q35_buf_up3; ldr x9, [x9]
    str     x9, [sp, #312]
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 2*8]
    add     x1, sp, #256
    ldr     w2, [x19, #CTX_DIM]
    mov     x3, xzr
    ldr     w4, [x19, #Q35_CTX_CONV_CH]
    ldr     w9, [x19, #Q35_CTX_Z_DIM]
    add     w4, w4, w9
    bl      matmul_q4_0_4tok_range

    /* split z0: MIXED0[conv_ch .. +z_dim] -> BUF_Z */
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_CONV_CH]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_Z]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32

    /* tok0 stateful (skip qkvz+out_proj) */
    adrp    x9, q35_skip_qkvz; add x9, x9, :lo12:q35_skip_qkvz
    mov     x10, #1; str x10, [x9]
    adrp    x9, q35_skip_outproj; add x9, x9, :lo12:q35_skip_outproj
    str     x10, [x9]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_delta_net
    /* save att0 */
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    adrp    x1, q35_buf_tmp1; add x1, x1, :lo12:q35_buf_tmp1; ldr x1, [x1]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32

    /* tok1: MIXED1(up1) -> BUF_MIXED + z1 */
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w2, [x19, #Q35_CTX_CONV_CH]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_CONV_CH]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_Z]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x1
    ldr     x9, [sp, #200]; add x9, x9, #1; str x9, [sp, #QF_POS]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_delta_net
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    adrp    x1, q35_buf_tmp2; add x1, x1, :lo12:q35_buf_tmp2; ldr x1, [x1]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x1

    /* tok2: MIXED2(up2) -> BUF_MIXED + z2 */
    adrp    x0, q35_buf_up2; add x0, x0, :lo12:q35_buf_up2; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w2, [x19, #Q35_CTX_CONV_CH]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up2; add x0, x0, :lo12:q35_buf_up2; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_CONV_CH]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_Z]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x2
    ldr     x9, [sp, #200]; add x9, x9, #2; str x9, [sp, #QF_POS]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_delta_net
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    adrp    x1, q35_buf_tmp3; add x1, x1, :lo12:q35_buf_tmp3; ldr x1, [x1]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x2

    /* tok3: MIXED3(up3) -> BUF_MIXED + z3 */
    adrp    x0, q35_buf_up3; add x0, x0, :lo12:q35_buf_up3; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w2, [x19, #Q35_CTX_CONV_CH]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up3; add x0, x0, :lo12:q35_buf_up3; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_CONV_CH]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_Z]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x3
    ldr     x9, [sp, #200]; add x9, x9, #3; str x9, [sp, #QF_POS]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_delta_net
    /* att3 stays in BUF_ATT */
    bl      .qf_swap_x_x3

    /* restore pos and clear flags */
    ldr     x9, [sp, #200]; str x9, [sp, #QF_POS]
    adrp    x9, q35_skip_qkvz; add x9, x9, :lo12:q35_skip_qkvz
    str     xzr, [x9]
    adrp    x9, q35_skip_outproj; add x9, x9, :lo12:q35_skip_outproj
    str     xzr, [x9]

    /* batched out_proj 4tok: att0=tmp1,att1=tmp2,att2=tmp3,att3=BUF_ATT */
    adrp    x0, q35_buf_tmp1; add x0, x0, :lo12:q35_buf_tmp1; ldr x0, [x0]
    ldr     w1, [x19, #Q35_CTX_Z_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_tmp2; add x0, x0, :lo12:q35_buf_tmp2; ldr x0, [x0]
    ldr     w1, [x19, #Q35_CTX_Z_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_tmp3; add x0, x0, :lo12:q35_buf_tmp3; ldr x0, [x0]
    ldr     w1, [x19, #Q35_CTX_Z_DIM]
    adrp    x2, q35_work_c; add x2, x2, :lo12:q35_work_c; ldr x2, [x2]
    bl      quantize_x_q8_0
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    ldr     w1, [x19, #Q35_CTX_Z_DIM]
    adrp    x2, q35_work_d; add x2, x2, :lo12:q35_work_d; ldr x2, [x2]
    bl      quantize_x_q8_0

    ldr     x9, [x19, #Q35_CTX_WORK_A]; str x9, [sp, #256]
    ldr     x9, [x19, #Q35_CTX_WORK_B]; str x9, [sp, #264]
    adrp    x9, q35_work_c; add x9, x9, :lo12:q35_work_c; ldr x9, [x9]; str x9, [sp, #272]
    adrp    x9, q35_work_d; add x9, x9, :lo12:q35_work_d; ldr x9, [x9]; str x9, [sp, #280]
    ldr     x9, [x19, #Q35_CTX_BUF_TMP]; str x9, [sp, #288]
    adrp    x9, q35_buf_up1; add x9, x9, :lo12:q35_buf_up1; ldr x9, [x9]; str x9, [sp, #296]
    adrp    x9, q35_buf_up2; add x9, x9, :lo12:q35_buf_up2; ldr x9, [x9]; str x9, [sp, #304]
    adrp    x9, q35_buf_up3; add x9, x9, :lo12:q35_buf_up3; ldr x9, [x9]; str x9, [sp, #312]
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 3*8]
    add     x1, sp, #256
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    mov     x3, xzr
    ldr     w4, [x19, #CTX_DIM]
    bl      matmul_q4_0_4tok_range

    /* residuals tok0..3 */
    ldr     x0, [x19, #Q35_CTX_BUF_X]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x1; add x0, x0, :lo12:q35_buf_x1; ldr x0, [x0]
    adrp    x1, q35_buf_up1; add x1, x1, :lo12:q35_buf_up1; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x2; add x0, x0, :lo12:q35_buf_x2; ldr x0, [x0]
    adrp    x1, q35_buf_up2; add x1, x1, :lo12:q35_buf_up2; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x3; add x0, x0, :lo12:q35_buf_x3; ldr x0, [x0]
    adrp    x1, q35_buf_up3; add x1, x1, :lo12:q35_buf_up3; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    ldr     x30, [sp, #QF_SCRATCH_LR]
    ret

.qf_full_attn_2tok:
    str     x30, [sp, #QF_SCRATCH_LR]
    /* in_norm tok0 -> BUF_XN */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    /* in_norm tok1 -> XN1 */
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    adrp    x1, q35_buf_x1;  add x1, x1, :lo12:q35_buf_x1;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    /* quantize XN0, XN1 */
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    /* batched qkv+gate: MIXED0=BUF_MIXED, MIXED1=up1 */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 2*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    ldr     x3, [x19, #Q35_CTX_BUF_MIXED]
    adrp    x4, q35_buf_up1; add x4, x4, :lo12:q35_buf_up1; ldr x4, [x4]
    ldr     w5, [x19, #CTX_DIM]
    mov     x6, xzr
    ldr     w7, [x19, #Q35_CTX_Q_DIM]
    ldr     w9, [x19, #Q35_CTX_KV_DIM]
    add     w7, w7, w9
    add     w7, w7, w9
    ldr     w9, [x19, #Q35_CTX_Q_DIM]
    add     w7, w7, w9
    bl      matmul_q4_0_2tok_range
    /* split MIXED0 -> Q,K,V,GATE */
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     x1, [x19, #Q35_CTX_BUF_Q]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_K]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_V]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_GATE]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    /* tok0 stateful (skip qkvz+out_proj) */
    adrp    x9, q35_skip_qkvz; add x9, x9, :lo12:q35_skip_qkvz
    mov     x10, #1; str x10, [x9]
    adrp    x9, q35_skip_outproj; add x9, x9, :lo12:q35_skip_outproj
    str     x10, [x9]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_full_attn
    /* save att0 */
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    adrp    x1, q35_buf_tmp1; add x1, x1, :lo12:q35_buf_tmp1; ldr x1, [x1]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    /* split MIXED1 -> Q,K,V,GATE */
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_Q]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_K]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_V]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_GATE]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    /* tok1 */
    bl      .qf_swap_x_x1
    ldr     x9, [sp, #QF_POS1]; str x9, [sp, #QF_POS]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_full_attn
    /* restore */
    bl      .qf_swap_x_x1
    ldr     x9, [sp, #QF_POS1]; sub x9, x9, #1; str x9, [sp, #QF_POS]
    adrp    x9, q35_skip_qkvz; add x9, x9, :lo12:q35_skip_qkvz
    str     xzr, [x9]
    adrp    x9, q35_skip_outproj; add x9, x9, :lo12:q35_skip_outproj
    str     xzr, [x9]

    /* batched out_proj */
    adrp    x0, q35_buf_tmp1; add x0, x0, :lo12:q35_buf_tmp1; ldr x0, [x0]
    ldr     w1, [x19, #Q35_CTX_Q_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    ldr     w1, [x19, #Q35_CTX_Q_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 3*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    ldr     x3, [x19, #Q35_CTX_BUF_TMP]
    adrp    x4, q35_buf_up1; add x4, x4, :lo12:q35_buf_up1; ldr x4, [x4]
    ldr     w5, [x19, #Q35_CTX_Q_DIM]
    mov     x6, xzr
    ldr     w7, [x19, #CTX_DIM]
    bl      matmul_q4_0_2tok_range

    /* residuals */
    ldr     x0, [x19, #Q35_CTX_BUF_X]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x1; add x0, x0, :lo12:q35_buf_x1; ldr x0, [x0]
    adrp    x1, q35_buf_up1; add x1, x1, :lo12:q35_buf_up1; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    ldr     x30, [sp, #QF_SCRATCH_LR]
    ret


.qf_full_attn_4tok:
    str     x30, [sp, #QF_SCRATCH_LR]
    /* save original pos */
    ldr     x9, [sp, #QF_POS]
    str     x9, [sp, #200]

    /* in_norm tok0..3 */
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    adrp    x1, q35_buf_x1;  add x1, x1, :lo12:q35_buf_x1;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn2; add x0, x0, :lo12:q35_buf_xn2; ldr x0, [x0]
    adrp    x1, q35_buf_x2;  add x1, x1, :lo12:q35_buf_x2;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm
    ldr     x26, [sp, #QF_LP]
    adrp    x0, q35_buf_xn3; add x0, x0, :lo12:q35_buf_xn3; ldr x0, [x0]
    adrp    x1, q35_buf_x3;  add x1, x1, :lo12:q35_buf_x3;  ldr x1, [x1]
    ldr     x2, [x26, #Q35_LM_SLOTS + 0*8]
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [sp, #QF_EPS]
    bl      rmsnorm

    /* quantize XN0..3 -> WORK_A..D */
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn1; add x0, x0, :lo12:q35_buf_xn1; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn2; add x0, x0, :lo12:q35_buf_xn2; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    adrp    x2, q35_work_c; add x2, x2, :lo12:q35_work_c; ldr x2, [x2]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_xn3; add x0, x0, :lo12:q35_buf_xn3; ldr x0, [x0]
    ldr     w1, [x19, #CTX_DIM]
    adrp    x2, q35_work_d; add x2, x2, :lo12:q35_work_d; ldr x2, [x2]
    bl      quantize_x_q8_0

    /* batched qkv+gate 4tok: MIXED0=BUF_MIXED, MIXED1=up1, MIXED2=up2, MIXED3=up3 */
    ldr     x9, [x19, #Q35_CTX_WORK_A]
    str     x9, [sp, #256]
    ldr     x9, [x19, #Q35_CTX_WORK_B]
    str     x9, [sp, #264]
    adrp    x9, q35_work_c; add x9, x9, :lo12:q35_work_c; ldr x9, [x9]
    str     x9, [sp, #272]
    adrp    x9, q35_work_d; add x9, x9, :lo12:q35_work_d; ldr x9, [x9]
    str     x9, [sp, #280]
    ldr     x9, [x19, #Q35_CTX_BUF_MIXED]
    str     x9, [sp, #288]
    adrp    x9, q35_buf_up1; add x9, x9, :lo12:q35_buf_up1; ldr x9, [x9]
    str     x9, [sp, #296]
    adrp    x9, q35_buf_up2; add x9, x9, :lo12:q35_buf_up2; ldr x9, [x9]
    str     x9, [sp, #304]
    adrp    x9, q35_buf_up3; add x9, x9, :lo12:q35_buf_up3; ldr x9, [x9]
    str     x9, [sp, #312]
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 2*8]
    add     x1, sp, #256
    ldr     w2, [x19, #CTX_DIM]
    mov     x3, xzr
    ldr     w4, [x19, #Q35_CTX_Q_DIM]
    ldr     w9, [x19, #Q35_CTX_KV_DIM]
    add     w4, w4, w9
    add     w4, w4, w9
    ldr     w9, [x19, #Q35_CTX_Q_DIM]
    add     w4, w4, w9
    bl      matmul_q4_0_4tok_range

    /* split MIXED0 -> Q,K,V,GATE */
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     x1, [x19, #Q35_CTX_BUF_Q]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_K]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_V]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_GATE]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32

    /* tok0 stateful (skip qkvz+out_proj) */
    adrp    x9, q35_skip_qkvz; add x9, x9, :lo12:q35_skip_qkvz
    mov     x10, #1; str x10, [x9]
    adrp    x9, q35_skip_outproj; add x9, x9, :lo12:q35_skip_outproj
    str     x10, [x9]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_full_attn
    /* save att0 */
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    adrp    x1, q35_buf_tmp1; add x1, x1, :lo12:q35_buf_tmp1; ldr x1, [x1]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32

    /* tok1: MIXED1(up1) -> Q,K,V,GATE */
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_Q]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_K]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_V]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up1; add x0, x0, :lo12:q35_buf_up1; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_GATE]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x1
    ldr     x9, [sp, #200]; add x9, x9, #1; str x9, [sp, #QF_POS]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_full_attn
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    adrp    x1, q35_buf_tmp2; add x1, x1, :lo12:q35_buf_tmp2; ldr x1, [x1]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x1

    /* tok2: MIXED2(up2) -> Q,K,V,GATE */
    adrp    x0, q35_buf_up2; add x0, x0, :lo12:q35_buf_up2; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_Q]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up2; add x0, x0, :lo12:q35_buf_up2; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_K]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up2; add x0, x0, :lo12:q35_buf_up2; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_V]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up2; add x0, x0, :lo12:q35_buf_up2; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_GATE]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x2
    ldr     x9, [sp, #200]; add x9, x9, #2; str x9, [sp, #QF_POS]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_full_attn
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    adrp    x1, q35_buf_tmp3; add x1, x1, :lo12:q35_buf_tmp3; ldr x1, [x1]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x2

    /* tok3: MIXED3(up3) -> Q,K,V,GATE */
    adrp    x0, q35_buf_up3; add x0, x0, :lo12:q35_buf_up3; ldr x0, [x0]
    ldr     x1, [x19, #Q35_CTX_BUF_Q]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up3; add x0, x0, :lo12:q35_buf_up3; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_K]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up3; add x0, x0, :lo12:q35_buf_up3; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_V]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    adrp    x0, q35_buf_up3; add x0, x0, :lo12:q35_buf_up3; ldr x0, [x0]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_GATE]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    bl      .qf_swap_x_x3
    ldr     x9, [sp, #200]; add x9, x9, #3; str x9, [sp, #QF_POS]
    ldr     x26, [sp, #QF_LP]
    bl      .qf_full_attn
    /* att3 stays in BUF_ATT */
    bl      .qf_swap_x_x3

    /* restore pos and clear flags */
    ldr     x9, [sp, #200]; str x9, [sp, #QF_POS]
    adrp    x9, q35_skip_qkvz; add x9, x9, :lo12:q35_skip_qkvz
    str     xzr, [x9]
    adrp    x9, q35_skip_outproj; add x9, x9, :lo12:q35_skip_outproj
    str     xzr, [x9]

    /* batched out_proj 4tok: att0=tmp1,att1=tmp2,att2=tmp3,att3=BUF_ATT */
    adrp    x0, q35_buf_tmp1; add x0, x0, :lo12:q35_buf_tmp1; ldr x0, [x0]
    ldr     w1, [x19, #Q35_CTX_Q_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_tmp2; add x0, x0, :lo12:q35_buf_tmp2; ldr x0, [x0]
    ldr     w1, [x19, #Q35_CTX_Q_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_B]
    bl      quantize_x_q8_0
    adrp    x0, q35_buf_tmp3; add x0, x0, :lo12:q35_buf_tmp3; ldr x0, [x0]
    ldr     w1, [x19, #Q35_CTX_Q_DIM]
    adrp    x2, q35_work_c; add x2, x2, :lo12:q35_work_c; ldr x2, [x2]
    bl      quantize_x_q8_0
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    ldr     w1, [x19, #Q35_CTX_Q_DIM]
    adrp    x2, q35_work_d; add x2, x2, :lo12:q35_work_d; ldr x2, [x2]
    bl      quantize_x_q8_0

    ldr     x9, [x19, #Q35_CTX_WORK_A]; str x9, [sp, #256]
    ldr     x9, [x19, #Q35_CTX_WORK_B]; str x9, [sp, #264]
    adrp    x9, q35_work_c; add x9, x9, :lo12:q35_work_c; ldr x9, [x9]; str x9, [sp, #272]
    adrp    x9, q35_work_d; add x9, x9, :lo12:q35_work_d; ldr x9, [x9]; str x9, [sp, #280]
    ldr     x9, [x19, #Q35_CTX_BUF_TMP]; str x9, [sp, #288]
    adrp    x9, q35_buf_up1; add x9, x9, :lo12:q35_buf_up1; ldr x9, [x9]; str x9, [sp, #296]
    adrp    x9, q35_buf_up2; add x9, x9, :lo12:q35_buf_up2; ldr x9, [x9]; str x9, [sp, #304]
    adrp    x9, q35_buf_up3; add x9, x9, :lo12:q35_buf_up3; ldr x9, [x9]; str x9, [sp, #312]
    ldr     x26, [sp, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 3*8]
    add     x1, sp, #256
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    mov     x3, xzr
    ldr     w4, [x19, #CTX_DIM]
    bl      matmul_q4_0_4tok_range

    /* residuals tok0..3 */
    ldr     x0, [x19, #Q35_CTX_BUF_X]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x1; add x0, x0, :lo12:q35_buf_x1; ldr x0, [x0]
    adrp    x1, q35_buf_up1; add x1, x1, :lo12:q35_buf_up1; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x2; add x0, x0, :lo12:q35_buf_x2; ldr x0, [x0]
    adrp    x1, q35_buf_up2; add x1, x1, :lo12:q35_buf_up2; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    adrp    x0, q35_buf_x3; add x0, x0, :lo12:q35_buf_x3; ldr x0, [x0]
    adrp    x1, q35_buf_up3; add x1, x1, :lo12:q35_buf_up3; ldr x1, [x1]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32
    ldr     x30, [sp, #QF_SCRATCH_LR]
    ret

.qf_layers_done:
    ldr     x25, [sp, #QF_BASE]
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     x1, [x19, #Q35_CTX_BUF_X]
    ldr     x2, [x25, #HDR_OFF_FINAL_NORM]
    add     x2, x25, x2
    ldr     w3, [x19, #CTX_DIM]
    ldr     s0, [x25, #HDR_RMS_EPS]
    bl      rmsnorm
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    ldr     x25, [sp, #QF_BASE]
    ldr     x0, [x25, #HDR_OFF_EMBED]
    add     x0, x25, x0
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #CTX_BUF_LOGITS]
    ldr     w3, [x19, #CTX_DIM]
    mov     x4, xzr
    ldr     w5, [x19, #CTX_VOCAB_SIZE]
    mov     x6, #1
    bl      matmul_q8_0_range
.qf_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #256
    ret

/* ---- helpers ---- */
.qf_copy_f32:
    cbz     w2, 2f
1:  ldr     w3, [x0], #4
    str     w3, [x1], #4
    subs    w2, w2, #1
    b.ne    1b
2:  ret

.qf_add_f32:
    cbz     w2, 2f
1:  ldr     s0, [x0]
    ldr     s1, [x1], #4
    fadd    s0, s0, s1
    str     s0, [x0], #4
    subs    w2, w2, #1
    b.ne    1b
2:  ret

/* sigmoid(s0)->s2, clobbers s3,s4,w3,w4 */
.qf_sigmoid_s0:
    fneg    s3, s0
    mov     w3, #0xc2ae0000
    fmov    s4, w3
    fmax    s3, s3, s4
    mov     w3, #0x42ae0000
    fmov    s4, w3
    fmin    s3, s3, s4
    movz    w3, #0x3fb8, lsl #16
    movk    w3, #0xaa3b
    fmov    s4, w3
    fmul    s4, s3, s4
    frintm  s2, s4
    fcvtzs  w4, s2
    movz    w3, #0x3f31, lsl #16
    movk    w3, #0x7218
    fmov    s4, w3
    fmul    s4, s2, s4
    fsub    s3, s3, s4
    movz    w3, #0x3c08, lsl #16
    movk    w3, #0x8889
    fmov    s4, w3
    fmul    s4, s4, s3
    movz    w3, #0x3d2a, lsl #16
    movk    w3, #0xaaab
    fmov    s2, w3
    fadd    s4, s4, s2
    fmul    s4, s4, s3
    movz    w3, #0x3e2a, lsl #16
    movk    w3, #0xaaab
    fmov    s2, w3
    fadd    s4, s4, s2
    fmul    s4, s4, s3
    fmov    s2, #0.5
    fadd    s4, s4, s2
    fmul    s4, s4, s3
    fmov    s2, #1.0
    fadd    s4, s4, s2
    fmul    s4, s4, s3
    fadd    s4, s4, s2
    add     w4, w4, #127
    lsl     w4, w4, #23
    fmov    s2, w4
    fmul    s4, s4, s2
    fmov    s2, #1.0
    fadd    s4, s4, s2
    fdiv    s2, s2, s4
    ret

/* exp(s0)->s0 clobbers s1-s4,w3,w4 */
.qf_exp_s0:
    mov     w3, #0xc2ae0000
    fmov    s4, w3
    fmax    s0, s0, s4
    mov     w3, #0x42ae0000
    fmov    s4, w3
    fmin    s0, s0, s4
    movz    w3, #0x3fb8, lsl #16
    movk    w3, #0xaa3b
    fmov    s4, w3
    fmul    s4, s0, s4
    frintm  s2, s4
    fcvtzs  w4, s2
    movz    w3, #0x3f31, lsl #16
    movk    w3, #0x7218
    fmov    s4, w3
    fmul    s4, s2, s4
    fsub    s3, s0, s4
    movz    w3, #0x3c08, lsl #16
    movk    w3, #0x8889
    fmov    s4, w3
    fmul    s4, s4, s3
    movz    w3, #0x3d2a, lsl #16
    movk    w3, #0xaaab
    fmov    s2, w3
    fadd    s4, s4, s2
    fmul    s4, s4, s3
    movz    w3, #0x3e2a, lsl #16
    movk    w3, #0xaaab
    fmov    s2, w3
    fadd    s4, s4, s2
    fmul    s4, s4, s3
    fmov    s2, #0.5
    fadd    s4, s4, s2
    fmul    s4, s4, s3
    fmov    s2, #1.0
    fadd    s4, s4, s2
    fmul    s4, s4, s3
    fadd    s4, s4, s2
    add     w4, w4, #127
    lsl     w4, w4, #23
    fmov    s2, w4
    fmul    s0, s4, s2
    ret

/* softplus(s0)->s0 clobbers s1-s4,w3,w4,x30 */
.qf_softplus_s0:
    fmov    s1, #20.0
    fcmp    s0, s1
    b.gt    9f
    stp     x29, x30, [sp, #-16]!
    bl      .qf_exp_s0
    ldp     x29, x30, [sp], #16
    fmov    s1, #1.0
    fadd    s0, s0, s1
    /* log(s0) */
    fmov    w3, s0
    lsr     w4, w3, #23
    sub     w4, w4, #127
    and     w3, w3, #0x7FFFFF
    orr     w3, w3, #0x3F800000
    fmov    s1, w3
    fmov    s2, #1.0
    fsub    s1, s1, s2
    fmul    s2, s1, s1
    movz    w3, #0x3e80, lsl #16
    fmov    s3, w3
    fmul    s3, s2, s3
    movz    w3, #0x3eaa, lsl #16
    movk    w3, #0xaaab
    fmov    s4, w3
    fsub    s4, s4, s3
    fmul    s4, s4, s1
    fmov    s3, #0.5
    fsub    s4, s3, s4
    fmul    s4, s4, s2
    fsub    s4, s1, s4
    scvtf   s1, w4
    movz    w3, #0x3f31, lsl #16
    movk    w3, #0x7218
    fmov    s2, w3
    fmul    s1, s1, s2
    fadd    s0, s1, s4
9:  ret

/* ============= FULL ATTENTION (scalar) ============= */
.qf_full_attn:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    /* expects x19=ctx, x26=layer_meta */
    /* qkv+gate proj: mixed = W_proj(xn), M=q_dim+kv_dim+kv_dim+q_dim */
    adrp    x9, q35_skip_qkvz
    ldr     x9, [x9, :lo12:q35_skip_qkvz]
    cbnz    x9, .qf_full_skip_qkvz
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    ldr     x0, [x26, #Q35_LM_SLOTS + 2*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #CTX_DIM]              /* K */
    mov     x4, xzr                          /* first row */
    ldr     w5, [x19, #Q35_CTX_Q_DIM]        /* end row = M */
    ldr     w9, [x19, #Q35_CTX_KV_DIM]
    add     w5, w5, w9
    add     w5, w5, w9
    ldr     w9, [x19, #Q35_CTX_Q_DIM]
    add     w5, w5, w9
    bl      matmul_q4_0_range
    /* split */
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     x1, [x19, #Q35_CTX_BUF_Q]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_K]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_V]
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]
    ldr     w4, [x19, #Q35_CTX_KV_DIM]
    add     w3, w3, w4
    add     w3, w3, w4
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_GATE]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
    bl      .qf_copy_f32
.qf_full_skip_qkvz:

    /* QK norm */
    ldr     x26, [x29, #64] /* can't rely on stack; reload */
    /* easier reload layer meta from caller-saved context */
    mov     x26, xzr
    /* reload x26 from outer frame */
    /* outer sp is x29+64 */
    /* just reload */
    ldp     x29, x30, [sp], #64
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    /* x19 still ok (callee-saved) */
    /* reload layer meta from QF_LP: outer sp = x29+64, QF_LP offset 112 */
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     w20, [x19, #CTX_N_HEADS]
    ldr     w21, [x19, #CTX_HEAD_DIM]
    mov     w22, wzr
1:  cmp     w22, w20
    b.hs    2f
    ldr     x0, [x19, #Q35_CTX_BUF_Q]
    umull   x9, w22, w21
    add     x0, x0, x9, lsl #2
    mov     x1, x0
    ldr     x2, [x26, #Q35_LM_SLOTS + 6*8]
    mov     w3, w21
    add     x9, x29, #64
    ldr     s0, [x9, #QF_EPS]
    bl      rmsnorm
    add     w22, w22, #1
    b       1b
2:  /* k norm */
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     w20, [x19, #CTX_N_KV_HEADS]
    ldr     w21, [x19, #CTX_HEAD_DIM]
    mov     w22, wzr
1:  cmp     w22, w20
    b.hs    2f
    ldr     x0, [x19, #Q35_CTX_BUF_K]
    umull   x9, w22, w21
    add     x0, x0, x9, lsl #2
    mov     x1, x0
    ldr     x2, [x26, #Q35_LM_SLOTS + 7*8]
    mov     w3, w21
    add     x9, x29, #64
    ldr     s0, [x9, #QF_EPS]
    bl      rmsnorm
    add     w22, w22, #1
    b       1b
2:
    /* RoPE: partial, first rot_dim dims, pairs (i, i+half_rot) */
    ldr     w23, [x19, #Q35_CTX_ROT_DIM]
    lsr     w24, w23, #1
    ldr     x25, [x19, #Q35_CTX_BUF_INV_FREQ]
    add     x9, x29, #64
    ldr     x28, [x9, #QF_POS]
    /* apply to q */
    ldr     w20, [x19, #CTX_N_HEADS]
    ldr     w21, [x19, #CTX_HEAD_DIM]
    mov     w22, wzr
.qf_rope_q_head:
    cmp     w22, w20
    b.hs    .qf_rope_q_done
    ldr     x0, [x19, #Q35_CTX_BUF_Q]
    umull   x9, w22, w21
    add     x0, x0, x9, lsl #2        /* head ptr */
    mov     w10, wzr
.qf_rope_q_dim:
    cmp     w10, w24
    b.hs    .qf_rope_q_next
    ldr     d0, [x25, w10, uxtw #3]
    ucvtf   d1, x28
    fmul    d0, d0, d1
    str     x0, [sp, #40]
    bl      .qf_sincos
    ldr     x0, [sp, #40]
    /* s6=sin, s7=cos */
    ldr     s0, [x0, w10, uxtw #2]  /* x1 */
    add     w11, w10, w24
    ldr     s1, [x0, w11, uxtw #2]  /* x2 */
    fmul    s2, s0, s7
    fmul    s3, s1, s6
    fsub    s2, s2, s3              /* x1*cos - x2*sin */
    fmul    s3, s1, s7
    fmul    s4, s0, s6
    fadd    s3, s3, s4              /* x2*cos + x1*sin */
    str     s2, [x0, w10, uxtw #2]
    str     s3, [x0, w11, uxtw #2]
    add     w10, w10, #1
    b       .qf_rope_q_dim
.qf_rope_q_next:
    add     w22, w22, #1
    b       .qf_rope_q_head
.qf_rope_q_done:
    /* apply to k */
    ldr     w20, [x19, #CTX_N_KV_HEADS]
    mov     w22, wzr
.qf_rope_k_head:
    cmp     w22, w20
    b.hs    .qf_rope_k_done
    ldr     x0, [x19, #Q35_CTX_BUF_K]
    umull   x9, w22, w21
    add     x0, x0, x9, lsl #2
    mov     w10, wzr
.qf_rope_k_dim:
    cmp     w10, w24
    b.hs    .qf_rope_k_next
    ldr     d0, [x25, w10, uxtw #3]
    ucvtf   d1, x28
    fmul    d0, d0, d1
    str     x0, [sp, #40]
    bl      .qf_sincos
    ldr     x0, [sp, #40]
    ldr     s0, [x0, w10, uxtw #2]
    add     w11, w10, w24
    ldr     s1, [x0, w11, uxtw #2]
    fmul    s2, s0, s7
    fmul    s3, s1, s6
    fsub    s2, s2, s3
    fmul    s3, s1, s7
    fmul    s4, s0, s6
    fadd    s3, s3, s4
    str     s2, [x0, w10, uxtw #2]
    str     s3, [x0, w11, uxtw #2]
    add     w10, w10, #1
    b       .qf_rope_k_dim
.qf_rope_k_next:
    add     w22, w22, #1
    b       .qf_rope_k_head
.qf_rope_k_done:

    /* store K,V to cache */
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     x10, [x26, #Q35_LM_KV_BASE]    /* K cache base */
    ldr     w11, [x19, #CTX_N_KV_HEADS]
    ldr     w12, [x19, #CTX_HEAD_DIM]
    mul     w11, w11, w12                   /* kv_dim */
    ldr     x13, [x9, #QF_POS]
    uxtw    x11, w11
    mul     x14, x13, x11
    lsl     x14, x14, #2                    /* offset bytes */
    add     x15, x10, x14                   /* K[pos] */
    /* V base = K base + max_seq*kv_dim*4 */
    ldr     x16, [x19, #CTX_MAX_SEQ]
    mul     x16, x16, x11
    lsl     x16, x16, #2
    add     x16, x10, x16                   /* V base */
    add     x16, x16, x14                   /* V[pos] */
    /* copy k */
    ldr     x0, [x19, #Q35_CTX_BUF_K]
    mov     x1, x15
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32
    ldr     x0, [x19, #Q35_CTX_BUF_V]
    mov     x1, x16
    ldr     w2, [x19, #Q35_CTX_KV_DIM]
    bl      .qf_copy_f32

    /* attention: for each q head, compute scores over 0..pos, softmax, weighted V */
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     x28, [x9, #QF_POS]
    ldr     w20, [x19, #CTX_N_HEADS]
    ldr     w21, [x19, #CTX_N_KV_HEADS]
    udiv    w22, w20, w21                   /* gqa ratio */
    ldr     w23, [x19, #CTX_HEAD_DIM]
    /* att_out zero */
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    ldr     w1, [x19, #Q35_CTX_Q_DIM]
1:  cbz     w1, 2f
    str     wzr, [x0], #4
    sub     w1, w1, #1
    b       1b
2:
    mov     w24, wzr                        /* head h */
.qf_attn_head:
    cmp     w24, w20
    b.hs    .qf_attn_done
    /* kv head = h / gqa */
    udiv    w25, w24, w22
    /* score max */
    mov     w10, #0xff800000
    fmov    s16, w10                        /* -inf */
    /* pass 1: scores into BUF_TMP as f32[pos+1] */
    ldr     x0, [x19, #Q35_CTX_BUF_Q]
    umull   x9, w24, w23
    add     x0, x0, x9, lsl #2               /* q_h */
    mov     x27, xzr                        /* t */
.qf_score_loop:
    cmp     x27, x28
    b.gt    .qf_score_done
    /* k ptr = K_base + (t*kv_dim + kv_h*head_dim)*4 */
    ldr     x10, [x26, #Q35_LM_KV_BASE]
    ldr     w11, [x19, #Q35_CTX_KV_DIM]
    umull   x12, w11, w27
    umaddl  x12, w25, w23, x12
    lsl     x12, x12, #2
    add     x10, x10, x12
    /* dot(q_h, k_t) */
    mov     w11, w23
    fmov    s0, wzr
    mov     x12, x0
    mov     x13, x10
3:  cbz     w11, 4f
    ldr     s1, [x12], #4
    ldr     s2, [x13], #4
    fmadd   s0, s1, s2, s0
    sub     w11, w11, #1
    b       3b
4:  /* scale 1/sqrt(head_dim)=1/16 for 256 */
    mov     w11, #0x3d800000                /* 0.0625f */
    fmov    s1, w11
    fmul    s0, s0, s1
    /* store score */
    ldr     x11, [x19, #Q35_CTX_BUF_TMP]
    str     s0, [x11, x27, lsl #2]
    fmax    s16, s16, s0
    add     x27, x27, #1
    b       .qf_score_loop
.qf_score_done:
    /* softmax */
    ldr     x11, [x19, #Q35_CTX_BUF_TMP]
    mov     x27, xzr
    fmov    s17, wzr                        /* sum */
5:  cmp     x27, x28
    b.gt    6f
    ldr     s0, [x11, x27, lsl #2]
    fsub    s0, s0, s16
    bl      .qf_exp_s0
    str     s0, [x11, x27, lsl #2]
    fadd    s17, s17, s0
    add     x27, x27, #1
    b       5b
6:  /* normalize and weighted sum */
    mov     x27, xzr
.qf_wv_loop:
    cmp     x27, x28
    b.gt    .qf_wv_done
    ldr     x11, [x19, #Q35_CTX_BUF_TMP]
    ldr     s0, [x11, x27, lsl #2]
    fdiv    s0, s0, s17
    /* v ptr */
    ldr     x10, [x26, #Q35_LM_KV_BASE]
    ldr     x16, [x19, #CTX_MAX_SEQ]
    ldr     w11, [x19, #Q35_CTX_KV_DIM]
    umull   x12, w11, w16
    lsl     x12, x12, #2
    add     x10, x10, x12                   /* V base */
    umull   x12, w11, w27
    umaddl  x12, w25, w23, x12
    lsl     x12, x12, #2
    add     x10, x10, x12                   /* V[t,kv_h] */
    /* att_out[h] += w * v */
    ldr     x11, [x19, #Q35_CTX_BUF_ATT]
    umull   x12, w24, w23
    add     x11, x11, x12, lsl #2
    mov     w12, w23
7:  cbz     w12, 8f
    ldr     s1, [x11]
    ldr     s2, [x10], #4
    fmadd   s1, s0, s2, s1
    str     s1, [x11], #4
    sub     w12, w12, #1
    b       7b
8:  add     x27, x27, #1
    b       .qf_wv_loop
.qf_wv_done:
    add     w24, w24, #1
    b       .qf_attn_head
.qf_attn_done:

    /* output gate: att = att * sigmoid(gate) */
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    ldr     x1, [x19, #Q35_CTX_BUF_GATE]
    ldr     w2, [x19, #Q35_CTX_Q_DIM]
1:  cbz     w2, 2f
    ldr     s0, [x1], #4
    bl      .qf_sigmoid_s0
    ldr     s0, [x0]
    fmul    s0, s0, s2
    str     s0, [x0], #4
    sub     w2, w2, #1
    b       1b
2:
    /* o_proj */
    adrp    x9, q35_skip_outproj
    ldr     x9, [x9, :lo12:q35_skip_outproj]
    cbnz    x9, .qf_full_skip_outproj
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    ldr     w1, [x19, #Q35_CTX_Q_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 3*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_BUF_TMP]
    ldr     w3, [x19, #Q35_CTX_Q_DIM]        /* K */
    mov     x4, xzr                          /* first row */
    ldr     w5, [x19, #CTX_DIM]              /* end row = M */
    bl      matmul_q4_0_range
    /* residual */
    ldr     x0, [x19, #Q35_CTX_BUF_X]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32

.qf_full_skip_outproj:
    ldp     x29, x30, [sp], #64
    ret

/* ---- sincos(d0=angle) -> s6=sin, s7=cos. clobbers d0-d5,x0,x9 ---- */
.qf_sincos:
    stp     x29, x30, [sp, #-16]!
    bl      fast_sincos_f64
    ldp     x29, x30, [sp], #16
    fcvt    s6, d0
    fcvt    s7, d1
    ret

/* ============= DELTA NET (scalar) ============= */
.qf_delta_net:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    /* x19=ctx, x26=layer_meta */
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]

    /* mixed = W_qkvz(xn) -> [qkv(conv_ch) | z(z_dim)] */
    adrp    x9, q35_skip_qkvz
    ldr     x9, [x9, :lo12:q35_skip_qkvz]
    cbnz    x9, .qf_delta_skip_qkvz
    ldr     x0, [x19, #Q35_CTX_BUF_XN]
    ldr     w1, [x19, #CTX_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]                 /* reload layer meta */
    ldr     x0, [x26, #Q35_LM_SLOTS + 2*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #CTX_DIM]              /* K */
    mov     x4, xzr                          /* first row */
    ldr     w5, [x19, #Q35_CTX_CONV_CH]      /* end row = M */
    ldr     w9, [x19, #Q35_CTX_Z_DIM]
    add     w5, w5, w9                       /* qkv + z */
    bl      matmul_q4_0_range
    /* split mixed->qkv and z */
    /* mixed has [qkv(conv_ch)] [z(z_dim)] */
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     w3, [x19, #Q35_CTX_CONV_CH]
    uxtw    x3, w3
    add     x0, x0, x3, lsl #2
    ldr     x1, [x19, #Q35_CTX_BUF_Z]
    ldr     w2, [x19, #Q35_CTX_Z_DIM]
    bl      .qf_copy_f32
.qf_delta_skip_qkvz:

    /* compute a,b via f32 matmuls: a = W_a @ xn, b = W_b @ xn */
    /* W_a is slot 11: f32 [n_v, dim] row-major; W_b slot 10 */
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 11*8]  /* W_a */
    ldr     x1, [x19, #Q35_CTX_BUF_XN]
    ldr     x2, [x19, #Q35_CTX_BUF_A]
    ldr     w3, [x19, #CTX_DIM]
    ldr     w4, [x19, #Q35_CTX_N_LIN_V]
    bl      .qf_matmul_f32
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 10*8]  /* W_b */
    ldr     x1, [x19, #Q35_CTX_BUF_XN]
    ldr     x2, [x19, #Q35_CTX_BUF_B]
    ldr     w3, [x19, #CTX_DIM]
    ldr     w4, [x19, #Q35_CTX_N_LIN_V]
    bl      .qf_matmul_f32

    /* conv1d: save original mixed to TMP, compute conv into MIXED, shift state with original */
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     x20, [x26, #Q35_LM_STATE_BASE]   /* conv state */
    ldr     x21, [x26, #Q35_LM_SLOTS + 6*8]  /* conv_w tap-major [4][C] */
    ldr     w22, [x19, #Q35_CTX_CONV_CH]
    ldr     w23, [x19, #Q35_CTX_CONV_K]      /* 4 */
    /* copy original mixed -> TMP */
    ldr     x0, [x19, #Q35_CTX_BUF_MIXED]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    mov     w2, w22
    bl      .qf_copy_f32
    /* convolve: output overwrites MIXED */
    mov     w24, wzr
.qf_conv_ch:
    cmp     w24, w22
    b.hs    .qf_conv_done
    fmov    s0, wzr
    mov     w25, wzr
.qf_conv_tap:
    sub     w9, w23, #1
    cmp     w25, w9
    b.hs    .qf_conv_last
    madd    w10, w25, w22, w24
    ldr     s1, [x20, w10, uxtw #2]
    ldr     s2, [x21, w10, uxtw #2]
    fmadd   s0, s1, s2, s0
    add     w25, w25, #1
    b       .qf_conv_tap
.qf_conv_last:
    ldr     x10, [x19, #Q35_CTX_BUF_TMP]     /* original mixed */
    ldr     s1, [x10, w24, uxtw #2]
    madd    w10, w25, w22, w24
    ldr     s2, [x21, w10, uxtw #2]
    fmadd   s0, s1, s2, s0
    bl      .qf_silu_s0
    ldr     x10, [x19, #Q35_CTX_BUF_MIXED]
    str     s0, [x10, w24, uxtw #2]
    add     w24, w24, #1
    b       .qf_conv_ch
.qf_conv_done:
    /* shift conv state: [0]=[1], [1]=[2], [2]=original */
    /* state has (conv_k-1)=3 rows */
    ldr     w23, [x19, #Q35_CTX_CONV_K]
    sub     w23, w23, #1                     /* 3 */
    mov     w25, #1
.qf_conv_shift_row:
    cmp     w25, w23
    b.hs    .qf_conv_shift_last
    /* dst row (j-1) <- src row j */
    sub     w9, w25, #1
    umull   x10, w9, w22
    add     x10, x20, x10, lsl #2           /* dst */
    umull   x11, w25, w22
    add     x11, x20, x11, lsl #2           /* src */
    mov     w12, w22
    mov     x0, x11
    mov     x1, x10
    mov     w2, w12
    bl      .qf_copy_f32
    add     w25, w25, #1
    b       .qf_conv_shift_row
.qf_conv_shift_last:
    /* last row = original mixed from TMP */
    sub     w9, w23, #1
    umull   x1, w9, w22
    add     x1, x20, x1, lsl #2
    ldr     x0, [x19, #Q35_CTX_BUF_TMP]
    mov     w2, w22
    bl      .qf_copy_f32

.qf_delta_after_conv:
    /* mixed now holds convolved qkv */

    /* split q,k,v from convolved mixed */
    ldr     w20, [x19, #Q35_CTX_N_LIN_K]
    ldr     w21, [x19, #Q35_CTX_LIN_K_DIM]
    mul     w22, w20, w21                   /* q_size = n_lk*lk_dim */
    mul     w23, w20, w21                   /* k_size */
    ldr     w24, [x19, #Q35_CTX_N_LIN_V]
    mul     w24, w24, w21                   /* v_size = n_lv*lv_dim (lv_dim==lk_dim) */

    /* q at mixed[0], k at mixed[q_size], v at mixed[q_size+k_size] */
    ldr     x25, [x19, #Q35_CTX_BUF_MIXED]  /* q */
    uxtw    x9, w22
    add     x26, x25, x9, lsl #2            /* k */
    uxtw    x9, w23
    add     x27, x26, x9, lsl #2            /* v */

    /* q = l2norm(q) / sqrt(d) */
    ldr     w20, [x19, #Q35_CTX_N_LIN_K]    /* heads for q */
    ldr     w21, [x19, #Q35_CTX_LIN_K_DIM]
    mov     w10, wzr
.qf_qnorm2:
    cmp     w10, w20
    b.hs    .qf_qnorm2_done
    umull   x11, w10, w21
    add     x11, x25, x11, lsl #2
    bl      .qf_l2norm_head              /* x11=head ptr, w21=dim */
    /* scale by 1/sqrt(d) */
    /* 1/sqrt(128)=0.08838834764831845 */
    movz    w9, #0x3db5, lsl #16
    movk    w9, #0x04f3
    fmov    s2, w9
    mov     w12, w21
    mov     x13, x11
1:  cbz     w12, 2f
    ldr     s0, [x13]
    fmul    s0, s0, s2
    str     s0, [x13], #4
    sub     w12, w12, #1
    b       1b
2:  add     w10, w10, #1
    b       .qf_qnorm2
.qf_qnorm2_done:

    /* k = l2norm(k) */
    mov     w10, wzr
.qf_knorm2:
    cmp     w10, w20
    b.hs    .qf_knorm2_done
    umull   x11, w10, w21
    add     x11, x26, x11, lsl #2
    bl      .qf_l2norm_head
    add     w10, w10, #1
    b       .qf_knorm2
.qf_knorm2_done:

    /* decay/gate + recurrence per v-head */
    add     x9, x29, #64
    ldr     x28, [x9, #QF_LP]
    ldr     x22, [x28, #Q35_LM_KV_BASE]      /* S state: [n_v, d_k, d_v] */
    ldr     w20, [x19, #Q35_CTX_N_LIN_V]
    ldr     w21, [x19, #Q35_CTX_LIN_K_DIM]   /* d_k */
    ldr     w23, [x19, #Q35_CTX_LIN_V_DIM]   /* d_v */
    ldr     w24, [x19, #Q35_CTX_N_LIN_K]     /* n_k heads */
    /* ratio = n_v / n_k */
    udiv    w9, w20, w24
    str     w9, [sp, #40]                    /* ratio tmp */

    mov     w10, wzr                         /* head h */
.qf_delta_head:
    cmp     w10, w20
    b.hs    .qf_delta_head_done
    /* g = -exp(A_log)[h] * softplus(a[h] + dt_bias[h]) */
    ldr     x11, [x28, #Q35_LM_SLOTS + 7*8]  /* negExpA [n_v] */
    ldr     s0, [x11, w10, uxtw #2]
    ldr     x11, [x19, #Q35_CTX_BUF_A]
    ldr     s1, [x11, w10, uxtw #2]
    ldr     x11, [x28, #Q35_LM_SLOTS + 8*8]  /* dt_bias */
    ldr     s2, [x11, w10, uxtw #2]
    fadd    s1, s1, s2
    /* softplus(s1) -> s0; save negExpA across call */
    str     s0, [sp, #56]
    fmov    s0, s1
    bl      .qf_softplus_s0
    ldr     s3, [sp, #56]
    fmul    s0, s3, s0                       /* g (negative) */
    /* exp(g) */
    bl      .qf_exp_s0
    fmov    s16, s0                          /* decay factor */

    /* beta = sigmoid(b[h]) */
    ldr     x11, [x19, #Q35_CTX_BUF_B]
    ldr     s0, [x11, w10, uxtw #2]
    bl      .qf_sigmoid_s0
    fmov    s17, s2                          /* beta */

    /* S_h pointer */
    mul     w11, w21, w23
    umull   x11, w10, w11
    add     x11, x22, x11, lsl #2           /* S_h = S + h*d_k*d_v */

    /* decay S_h *= exp(g) */
    mul     w12, w21, w23
    mov     x13, x11
    mov     w14, w12
1:  cbz     w14, 2f
    ldr     s0, [x13]
    fmul    s0, s0, s16
    str     s0, [x13], #4
    sub     w14, w14, #1
    b       1b
2:
    /* key head index */
    ldr     w9, [sp, #40]                   /* ratio */
    udiv    w12, w10, w9                    /* k_head = h / ratio */
    /* k_ptr, v_ptr, q_ptr */
    umull   x13, w12, w21
    add     x15, x25, x13, lsl #2           /* q_h */
    add     x13, x26, x13, lsl #2           /* k_h */
    umull   x14, w10, w23
    add     x14, x27, x14, lsl #2           /* v_h */

    /* kv = S_h^T @ k_h  => kv[j] = sum_i S_h[i*d_v + j] * k_h[i] */
    /* Keep temporary kv separate from outputs of earlier heads. */
    ldr     x16, [x19, #Q35_CTX_WORK_B]
    mov     w6, wzr                         /* j */
.qf_kv_j:
    cmp     w6, w23
    b.hs    .qf_kv_done
    fmov    s0, wzr
    mov     w7, wzr                         /* i */
.qf_kv_i:
    cmp     w7, w21
    b.hs    .qf_kv_i_done
    madd    x8, x7, x23, x6                 /* i*d_v + j */
    ldr     s1, [x11, x8, lsl #2]
    ldr     s2, [x13, w7, uxtw #2]
    fmadd   s0, s1, s2, s0
    add     w7, w7, #1
    b       .qf_kv_i
.qf_kv_i_done:
    str     s0, [x16, w6, uxtw #2]
    add     w6, w6, #1
    b       .qf_kv_j
.qf_kv_done:

    /* delta_j = (v_h[j] - kv[j]) * beta ; S_h[i,j] += k_h[i]*delta_j ; o_j = sum_i S_h[i,j]*q_h[i] */
    /* compute output o_h into BUF_TMP (reuse) */
    ldr     x17, [x19, #Q35_CTX_BUF_TMP]
    /* zero o_h */
    mov     w6, wzr
1:  cmp     w6, w23
    b.hs    2f
    str     wzr, [x17, w6, uxtw #2]
    add     w6, w6, #1
    b       1b
2:
    mov     w7, wzr                         /* i */
.qf_delta_i:
    cmp     w7, w21
    b.hs    .qf_delta_i_done
    ldr     s18, [x13, w7, uxtw #2]         /* k_h[i] */
    ldr     s19, [x15, w7, uxtw #2]         /* q_h[i] */
    mov     w6, wzr                         /* j */
.qf_delta_j:
    cmp     w6, w23
    b.hs    .qf_delta_j_done
    madd    x8, x7, x23, x6
    ldr     s0, [x11, x8, lsl #2]           /* S[i,j] */
    ldr     s1, [x14, w6, uxtw #2]           /* v_h[j] */
    ldr     s2, [x16, w6, uxtw #2]           /* kv[j] */
    fsub    s1, s1, s2
    fmul    s1, s1, s17                     /* delta_j */
    fmadd   s0, s18, s1, s0                 /* S += k*delta */
    str     s0, [x11, x8, lsl #2]
    /* o_j += S[i,j]*q_h[i] */
    ldr     s2, [x17, w6, uxtw #2]
    fmadd   s2, s0, s19, s2
    str     s2, [x17, w6, uxtw #2]
    add     w6, w6, #1
    b       .qf_delta_j
.qf_delta_j_done:
    add     w7, w7, #1
    b       .qf_delta_i
.qf_delta_i_done:

    /* store o_h into BUF_ATT at [h*d_v] (reuse as output buffer) */
    mov     w6, wzr
3:  cmp     w6, w23
    b.hs    4f
    ldr     s0, [x17, w6, uxtw #2]
    umaddl  x8, w10, w23, x6
    ldr     x9, [x19, #Q35_CTX_BUF_ATT]
    str     s0, [x9, x8, lsl #2]
    add     w6, w6, #1
    b       3b
4:
    add     w10, w10, #1
    b       .qf_delta_head
.qf_delta_head_done:

    /* gated norm: o = (o * inv_rms * gnorm_w) * silu(z) */
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     w20, [x19, #Q35_CTX_N_LIN_V]
    ldr     w21, [x19, #Q35_CTX_LIN_V_DIM]
    ldr     x22, [x26, #Q35_LM_SLOTS + 9*8]  /* gnorm_w */
    mov     w23, wzr
.qf_gnorm_head:
    cmp     w23, w20
    b.hs    .qf_gnorm_done
    umaddl  x11, w23, w21, xzr
    ldr     x12, [x19, #Q35_CTX_BUF_ATT]
    add     x11, x12, x11, lsl #2            /* o_h */
    /* rms */
    fmov    s0, wzr
    mov     w12, w21
    mov     x13, x11
1:  cbz     w12, 2f
    ldr     s1, [x13], #4
    fmadd   s0, s1, s1, s0
    sub     w12, w12, #1
    b       1b
2:  scvtf   s1, w21
    fdiv    s0, s0, s1
    add     x9, x29, #64
    ldr     s1, [x9, #QF_EPS]
    fadd    s0, s0, s1
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s16, s1, s0                      /* inv_rms */
    /* apply */
    mov     w12, w21
    mov     x13, x11
    mov     x14, x22
    ldr     x15, [x19, #Q35_CTX_BUF_Z]
    umull   x9, w23, w21
    add     x15, x15, x9, lsl #2
3:  cbz     w12, 4f
    ldr     s0, [x13]
    fmul    s0, s0, s16
    ldr     s1, [x14], #4
    fmul    s0, s0, s1
    ldr     s4, [x15], #4                   /* z */
    /* silu(z) = z * sigmoid(z) */
    stp     x11, x13, [sp, #-64]!
    stp     x14, x15, [sp, #16]
    str     w12, [sp, #32]
    str     x22, [sp, #40]
    str     s4, [sp, #48]
    str     s0, [sp, #52]                   /* save normed*weight */
    fmov    s0, s4
    bl      .qf_sigmoid_s0                  /* s2 = sigmoid(z) */
    ldr     s4, [sp, #48]
    ldr     s5, [sp, #52]
    fmul    s4, s4, s2                      /* silu(z) */
    fmul    s0, s5, s4
    ldr     x22, [sp, #40]
    ldr     w12, [sp, #32]
    ldp     x14, x15, [sp, #16]
    ldp     x11, x13, [sp], #64
    str     s0, [x13], #4
    sub     w12, w12, #1
    b       3b
4:  add     w23, w23, #1
    b       .qf_gnorm_head
.qf_gnorm_done:

    /* out_proj: TMP = W_out(BUF_ATT) */
    adrp    x9, q35_skip_outproj
    ldr     x9, [x9, :lo12:q35_skip_outproj]
    cbnz    x9, .qf_delta_skip_outproj
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     x0, [x19, #Q35_CTX_BUF_ATT]
    ldr     w1, [x19, #Q35_CTX_Z_DIM]
    ldr     x2, [x19, #Q35_CTX_WORK_A]
    bl      quantize_x_q8_0
    add     x9, x29, #64
    ldr     x26, [x9, #QF_LP]
    ldr     x0, [x26, #Q35_LM_SLOTS + 3*8]
    ldr     x1, [x19, #Q35_CTX_WORK_A]
    ldr     x2, [x19, #Q35_CTX_BUF_TMP]
    ldr     w3, [x19, #Q35_CTX_Z_DIM]        /* K = n_v*d_v */
    mov     x4, xzr                          /* first row */
    ldr     w5, [x19, #CTX_DIM]              /* end row = M */
    bl      matmul_q4_0_range
    /* residual */
    ldr     x0, [x19, #Q35_CTX_BUF_X]
    ldr     x1, [x19, #Q35_CTX_BUF_TMP]
    ldr     w2, [x19, #CTX_DIM]
    bl      .qf_add_f32

.qf_delta_skip_outproj:
    ldp     x29, x30, [sp], #64
    ret

/* l2norm_head: x11=ptr, w21=dim. clobbers s0-s3,x12,x13 */
.qf_l2norm_head:
    fmov    s0, wzr
    mov     w12, w21
    mov     x13, x11
1:  cbz     w12, 2f
    ldr     s1, [x13], #4
    fmadd   s0, s1, s1, s0
    sub     w12, w12, #1
    b       1b
2:  movz    w12, #0x37bd
    movk    w12, #0x3586, lsl #16   /* 1e-6f */
    fmov    s1, w12
    fadd    s0, s0, s1
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    mov     w12, w21
    mov     x13, x11
3:  cbz     w12, 4f
    ldr     s1, [x13]
    fmul    s1, s1, s0
    str     s1, [x13], #4
    sub     w12, w12, #1
    b       3b
4:  ret

/* silu(s0)->s0 clobbers s2-s4,w3,w4,x30 */
.qf_silu_s0:
    stp     x29, x30, [sp, #-32]!
    str     s0, [sp, #16]
    bl      .qf_sigmoid_s0
    ldr     s4, [sp, #16]
    fmul    s0, s4, s2
    ldp     x29, x30, [sp], #32
    ret

/* matmul_f32(W=x0[M,K], x=x1[K], out=x2[M], K=w3, M=w4) */
.qf_matmul_f32:
    cbz     w4, 4f
    mov     w5, wzr
1:  cmp     w5, w4
    b.hs    4f
    fmov    s0, wzr
    mov     w6, wzr
    umull   x7, w5, w3
    add     x7, x0, x7, lsl #2
    mov     x8, x1
2:  cmp     w6, w3
    b.hs    3f
    ldr     s1, [x7], #4
    ldr     s2, [x8], #4
    fmadd   s0, s1, s2, s0
    add     w6, w6, #1
    b       2b
3:  str     s0, [x2, w5, uxtw #2]
    add     w5, w5, #1
    b       1b
4:  ret

.section .rodata
.Lerr_bad_v3:      .asciz "qwen35: invalid v3 model"
.Lerr_oom_v3:      .asciz "qwen35: arena alloc failed"
.Lerr_not_impl:    .asciz "qwen35: forward not implemented (P2 scaffold)"
.text

    .bss
    .align 3
    .globl q35_buf_x1
q35_buf_x1:   .quad 0
    .globl q35_buf_xn1
q35_buf_xn1:  .quad 0
    .globl q35_buf_up1
q35_buf_up1:  .quad 0
    .globl q35_buf_tmp1
q35_buf_tmp1: .quad 0
    .globl q35_buf_x2
q35_buf_x2:   .quad 0
    .globl q35_buf_xn2
q35_buf_xn2:  .quad 0
    .globl q35_buf_up2
q35_buf_up2:  .quad 0
    .globl q35_buf_tmp2
q35_buf_tmp2: .quad 0
    .globl q35_buf_x3
q35_buf_x3:   .quad 0
    .globl q35_buf_xn3
q35_buf_xn3:  .quad 0
    .globl q35_buf_up3
q35_buf_up3:  .quad 0
    .globl q35_buf_tmp3
q35_buf_tmp3: .quad 0
    .globl q35_work_c
q35_work_c:   .quad 0
    .globl q35_work_d
q35_work_d:   .quad 0
q35_skip_outproj: .quad 0
q35_skip_qkvz: .quad 0
    .globl q35_ckpt_base
q35_ckpt_base: .quad 0
    .globl q35_ckpt_slot_bytes
q35_ckpt_slot_bytes: .quad 0
    .globl q35_ckpt_nslots
q35_ckpt_nslots: .quad 0
