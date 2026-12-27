/* Qwen3.5 v3 (.asmbin) loader/forward scaffold for Linux AArch64.
 * P2 scaffold: header validation + minimal arena + stub forward.
 * Math/reference: scripts/qwen35/ref_numpy.py, scripts/ASMBIN_V3.md.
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

/* int qwen35_model_init(void* base, size_t file_size, uint64 max_seq_override, ctx* ctx)
 * Returns 0 on success, negative on error. */
qwen35_model_init:
    stp     x29, x30, [sp, #-96]!
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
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
    and     w10, w9, #(~(V3_FLAG2_ATTN_OUT_GATE|V3_FLAG2_NORMS_1PW_BAKED|V3_FLAG2_EXT_QUANT) & 0xFFFF)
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
    mov     x9, x26
    cbz     x22, 1f
    mov     x9, x22
1:  str     x9, [x19, #CTX_MAX_SEQ]
    /* eos (shared ctx); section offsets read from header via mmap base when needed */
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

    /* minimal arena: logits + x + xn + qkv scratch */
    mov     x24, xzr                /* arena size accumulator */
    /* logits: vocab * 4 */
    mov     w9, w25
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x24
    add     x24, x24, x9
    str     x10, [x19, #CTX_BUF_LOGITS]   /* offset for now */
    /* x, xn: dim*4 each */
    mov     w9, w23
    lsl     x9, x9, #2
    add     x9, x9, #63
    and     x9, x9, #-64
    mov     x10, x24
    add     x24, x24, x9
    str     x10, [x19, #Q35_CTX_BUF_X]
    mov     x10, x24
    add     x24, x24, x9
    str     x10, [x19, #Q35_CTX_BUF_XN]

    /* allocate arena */
    mov     x0, x24
    bl      sys_mmap_anon
    cmp     x0, #0
    b.lt    .qmi_oom
    str     x0, [x19, #CTX_ARENA_BASE]
    str     x24, [x19, #CTX_ARENA_SIZE]
    /* fixup pointers */
    ldr     x9, [x19, #CTX_BUF_LOGITS]
    add     x9, x0, x9
    str     x9, [x19, #CTX_BUF_LOGITS]
    ldr     x9, [x19, #Q35_CTX_BUF_X]
    add     x9, x0, x9
    str     x9, [x19, #Q35_CTX_BUF_X]
    ldr     x9, [x19, #Q35_CTX_BUF_XN]
    add     x9, x0, x9
    str     x9, [x19, #Q35_CTX_BUF_XN]

    mov     x0, xzr
    b       .qmi_ret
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
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

/* void qwen35_forward(ctx* x0, uint32 token x1, uint64 pos x2, int compute_logits x3)
 * P2 scaffold: not implemented yet. */
qwen35_forward:
    adrl    x9, .Lerr_not_impl
    adrl    x10, g_model_err
    str     x9, [x10]
    ret

.section .rodata
.Lerr_bad_v3:      .asciz "qwen35: invalid v3 model"
.Lerr_oom_v3:      .asciz "qwen35: arena alloc failed"
.Lerr_not_impl:    .asciz "qwen35: forward not implemented (P2 scaffold)"
.text
