/* Qwen3/LFM3 byte BPE over the validated .asmbin tables. */
    .include "constants.inc"
    .text
    .globl text_prompt, text_write, text_chat_turn
    .extern g_model_arch, g_system, g_think

.macro adrl reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
.endm

/* x0 = context, x1 = NUL-terminated prompt, x2 = MAX_PROMPT_TOKENS
 * uint32 slots, w3 = raw. Return token count or zero on error. */
text_prompt:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #48]
    adrl    x8, g_model_arch
    ldr     w15, [x8]                  /* arch: 0=qwen3, 1=lfm3 */
    ldr     x4, [x0, #CTX_MMAP_BASE]
    ldr     x8, [x0, #CTX_MMAP_SIZE]
    ldr     x9, [x4, #HDR_OFF_TOKENIZER]
    add     x10, x9, #64
    cmp     x10, x8
    b.hi    .Lbpe_fail
    sub     x10, x8, x9              /* tok-relative max */
    add     x4, x4, x9
    ldr     x5, [x4, #TOKH_OFF_B2T]
    cmp     x5, x10
    b.hs    .Lbpe_fail
    add     x5, x4, x5                 /* b2t */
    ldr     x6, [x4, #TOKH_OFF_HT]
    cmp     x6, x10
    b.hs    .Lbpe_fail
    add     x6, x4, x6                 /* ht */
    ldr     x19, [x0, #CTX_VOCAB_SIZE] /* vocab */
    cbz     x19, .Lbpe_fail
    mov     x20, x1                    /* user text */
    mov     x21, x2                    /* out cursor */
    mov     w22, w3                    /* raw flag */
    mov     x23, xzr                   /* total tokens */

    cbnz    w22, .Lraw_encode
    mov     w22, w15                  /* bpe_encode clobbers w15 */

    /* optional system prompt (LFM3 + Qwen3) */
    adrl    x8, g_system
    ldr     x8, [x8]
    cbz     x8, .Lno_sys
    /* emit <|im_start|>system\n */
    cmp     w22, #ARCH_QWEN35
    b.eq    .Lsys_qwen35
    cbnz    w22, .Lsys_lfm3
    adr     x9, Lqwen3_system
    b       .Lsys_hdr
.Lsys_qwen35:
    adr     x9, Lqwen35_system
    b       .Lsys_hdr
.Lsys_lfm3:
    adr     x9, Llfm3_system
.Lsys_hdr:
    mov     x10, #MAX_PROMPT_TOKENS
    sub     x10, x10, #32
    cmp     x23, x10
    b.hs    .Lbpe_fail
    ldp     w10, w11, [x9]
    ldr     w12, [x9, #8]
    stp     w10, w11, [x21]
    str     w12, [x21, #8]
    add     x21, x21, #12
    add     x23, x23, #3
    /* encode system */
    mov     x0, x19
    mov     x1, x8
    mov     x2, x21
    mov     x7, #MAX_PROMPT_TOKENS
    sub     x7, x7, x23
    sub     x7, x7, #16
    bl      bpe_encode
    cbz     x0, .Lbpe_fail
    add     x21, x21, x0, lsl #2
    add     x23, x23, x0
    /* emit <|im_end|>\n */
    cmp     w22, #ARCH_QWEN35
    b.eq    .Lsys_end_qwen35
    cbnz    w22, .Lsys_end_lfm3
    adr     x9, Lqwen3_im_end
    b       .Lsys_end
.Lsys_end_qwen35:
    adr     x9, Lqwen35_im_end
    b       .Lsys_end
.Lsys_end_lfm3:
    adr     x9, Llfm3_im_end
.Lsys_end:
    ldp     w10, w11, [x9]
    stp     w10, w11, [x21]
    add     x21, x21, #8
    add     x23, x23, #2

.Lno_sys:
    cmp     w22, #ARCH_QWEN35
    b.eq    .Lqwen35_prompt
    cbnz    w22, .Llfm3_prompt
    /* Qwen3: <|im_start|>user\n */
    adr     x8, Luser
    ldp     w9, w10, [x8]
    ldr     w11, [x8, #8]
    stp     w9, w10, [x21]
    str     w11, [x21, #8]
    add     x21, x21, #12
    add     x23, x23, #3
    b       .Ldo_encode
.Lqwen35_prompt:
    adr     x8, Lqwen35_user
    ldp     w9, w10, [x8]
    ldr     w11, [x8, #8]
    stp     w9, w10, [x21]
    str     w11, [x21, #8]
    add     x21, x21, #12
    add     x23, x23, #3
    b       .Ldo_encode
.Llfm3_prompt:
    /* LFM3: <|im_start|>user\n */
    adr     x8, Llfm3_user
    ldp     w9, w10, [x8]
    ldr     w11, [x8, #8]
    stp     w9, w10, [x21]
    str     w11, [x21, #8]
    add     x21, x21, #12
    add     x23, x23, #3
.Ldo_encode:
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x7, #MAX_PROMPT_TOKENS
    sub     x7, x7, x23
    sub     x7, x7, #12
    bl      bpe_encode
    cbz     x0, .Lbpe_fail
    mov     x4, x0
    add     x21, x21, x4, lsl #2
    add     x23, x23, x4
    /* tail */
    cmp     w22, #ARCH_QWEN35
    b.eq    .Lqwen35_tail
    cbnz    w22, .Llfm3_tail
    adr     x8, Lassistant
    mov     w9, #9
    b       .Lbpe_tail
.Lqwen35_tail:
    adr     x8, Lqwen35_assistant
    mov     w9, #9
    adrl    x10, g_think
    ldr     x10, [x10]
    cbz     x10, .Lbpe_tail
    mov     w9, #5
    b       .Lbpe_tail
.Llfm3_tail:
    adr     x8, Llfm3_assistant
    mov     w9, #5
.Lbpe_tail:
    add     x10, x23, x9
    mov     x11, #MAX_PROMPT_TOKENS
    cmp     x10, x11
    b.hi    .Lbpe_fail
.Lbpe_tail_copy:
    ldr     w10, [x8], #4
    str     w10, [x21], #4
    add     x23, x23, #1
    subs    w9, w9, #1
    b.ne    .Lbpe_tail_copy
    /* LFM3 default: append <think></think> unless --think */
    cmp     w22, #ARCH_LFM3
    b.ne    .Ltail_done
    adrl    x8, g_think
    ldr     x8, [x8]
    cbnz    x8, .Ltail_done
    add     x10, x23, #2
    mov     x11, #MAX_PROMPT_TOKENS
    cmp     x10, x11
    b.hi    .Lbpe_fail
    adr     x8, Llfm3_nothink
    ldp     w10, w11, [x8]
    stp     w10, w11, [x21]
    add     x21, x21, #8
    add     x23, x23, #2
.Ltail_done:
    mov     x0, x23
    b       .Lbpe_ret

.Lraw_encode:
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x7, #MAX_PROMPT_TOKENS
    bl      bpe_encode
    b       .Lbpe_ret

.Lbpe_fail:
    mov     x0, xzr
.Lbpe_ret:
    ldr     x23, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret


/* x0=context, x1=user text, x2=out token buf, w3=arch(0=qwen3,1=lfm3), x4=max tokens (capacity)
 * Builds a follow-up user turn: <|im_end|>\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n(+no-think)
 * Returns token count or 0. */
text_chat_turn:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     w22, w3
    mov     x24, x4                    /* capacity */
    mov     x23, xzr
    ldr     x4, [x19, #CTX_MMAP_BASE]
    ldr     x8, [x19, #CTX_MMAP_SIZE]
    ldr     x9, [x4, #HDR_OFF_TOKENIZER]
    add     x10, x9, #64
    cmp     x10, x8
    b.hi    .Lct_fail
    sub     x10, x8, x9
    add     x4, x4, x9
    ldr     x5, [x4, #TOKH_OFF_B2T]
    cmp     x5, x10
    b.hs    .Lct_fail
    add     x5, x4, x5
    ldr     x6, [x4, #TOKH_OFF_HT]
    cmp     x6, x10
    b.hs    .Lct_fail
    add     x6, x4, x6
    ldr     x19, [x19, #CTX_VOCAB_SIZE]
    cbz     x19, .Lct_fail
    /* need header + tail + nothink room */
    cmp     x24, #24
    b.lo    .Lct_fail
    cmp     w22, #ARCH_QWEN35
    b.eq    .Lct_qwen35
    cbnz    w22, .Lct_lfm3
    adr     x8, Lqwen3_user_turn
    mov     w9, #4
    b       .Lct_hdr
.Lct_qwen35:
    adr     x8, Lqwen35_user_turn
    mov     w9, #4
    b       .Lct_hdr
.Lct_lfm3:
    adr     x8, Llfm3_user_turn
    mov     w9, #4
.Lct_hdr:
    ldr     w10, [x8], #4
    str     w10, [x21], #4
    add     x23, x23, #1
    subs    w9, w9, #1
    b.ne    .Lct_hdr
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    sub     x7, x24, x23
    subs    x7, x7, #16                /* reserve tail */
    b.ls    .Lct_fail
    bl      bpe_encode
    cbz     x0, .Lct_fail
    add     x21, x21, x0, lsl #2
    add     x23, x23, x0
    cmp     w22, #ARCH_QWEN35
    b.eq    .Lct_qwen35_tail
    cbnz    w22, .Lct_lfm3_tail
    adr     x8, Lassistant
    mov     w9, #9
    b       .Lct_tail
.Lct_qwen35_tail:
    adr     x8, Lqwen35_assistant
    mov     w9, #9
    adrl    x10, g_think
    ldr     x10, [x10]
    cbz     x10, .Lct_tail
    mov     w9, #5
    b       .Lct_tail
.Lct_lfm3_tail:
    adr     x8, Llfm3_assistant
    mov     w9, #5
.Lct_tail:
    add     x10, x23, x9
    cmp     x10, x24
    b.hi    .Lct_fail
.Lct_tail_copy:
    ldr     w10, [x8], #4
    str     w10, [x21], #4
    add     x23, x23, #1
    subs    w9, w9, #1
    b.ne    .Lct_tail_copy
    cmp     w22, #ARCH_LFM3
    b.ne    .Lct_done
    adrl    x8, g_think
    ldr     x8, [x8]
    cbnz    x8, .Lct_done
    add     x10, x23, #2
    cmp     x10, x24
    b.hi    .Lct_fail
    adr     x8, Llfm3_nothink
    ldp     w10, w11, [x8]
    stp     w10, w11, [x21]
    add     x23, x23, #2
.Lct_done:
    mov     x0, x23
    b       .Lct_ret
.Lct_fail:
    mov     x0, xzr
.Lct_ret:
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
/* bpe_encode: encode NUL-terminated string at x1 into x2 (uint32 tokens).
 * x0=vocab_size, x5=b2t, x6=ht, x7=max_tokens. Returns count in x0.
 * Clobbers x1,x3,x4,x7-x17. Preserves x5,x6. */
bpe_encode:
    mov     x4, xzr
1:  ldrb    w8, [x1], #1
    cbz     w8, 2f
    cmp     x4, x7
    b.hs    .Lbe_fail
    ldr     w9, [x5, x8, lsl #2]
    cmp     w9, w0
    b.hs    .Lbe_fail
    str     w9, [x2, x4, lsl #2]
    add     x4, x4, #1
    b       1b
2:  cbz     x4, .Lbe_fail
    ldr     x3, Lfib
3:  mov     w7, #-1
    mov     x8, #1
4:  cmp     x8, x4
    b.hs    7f
    add     x9, x2, x8, lsl #2
    ldur    w10, [x9, #-4]
    ldr     w11, [x9]
    orr     x10, x11, x10, lsl #32
    mul     x11, x10, x3
    lsr     x11, x11, #45
    mov     w12, #128
5:  add     x13, x6, x11, lsl #4
    ldr     w14, [x13, #12]
    cmn     w14, #1
    b.eq    6f
    ldr     x15, [x13]
    cmp     x15, x10
    b.eq    8f
    add     x11, x11, #1
    and     x11, x11, #MODEL_HT_MASK
    subs    w12, w12, #1
    b.ne    5b
    b       6f
8:  cmp     w14, w7
    b.hs    6f
    mov     w7, w14
    mov     x16, x8
    ldr     w17, [x13, #8]
6:  add     x8, x8, #1
    b       4b
7:  cmn     w7, #1
    b.eq    9f
    cmp     w17, w0
    b.hs    .Lbe_fail
    add     x9, x2, x16, lsl #2
    stur    w17, [x9, #-4]
    sub     x4, x4, #1
10: cmp     x16, x4
    b.hs    3b
    ldr     w10, [x9, #4]
    str     w10, [x9], #4
    add     x16, x16, #1
    b       10b
9:  mov     x0, x4
    ret
.Lbe_fail:
    mov     x0, xzr
    ret

/* x0 = context, x1 = token ID. Write the model's original bytes,
 * including partial UTF-8 sequences, to stdout. Return 0 or an error. */
text_write:
    ldr     x2, [x0, #CTX_VOCAB_SIZE]
    cmp     x1, x2
    b.hs    .Ltw_bad
    ldr     x3, [x0, #CTX_MMAP_BASE]
    ldr     x9, [x0, #CTX_MMAP_SIZE]
    ldr     x4, [x3, #HDR_OFF_TOKENIZER]
    add     x10, x4, #64
    cmp     x10, x9
    b.hi    .Ltw_bad
    sub     x10, x9, x4
    add     x3, x3, x4
    ldp     x4, x5, [x3, #TOKH_OFF_OFFSETS]
    cmp     x4, x10
    b.hs    .Ltw_bad
    cmp     x5, x10
    b.hs    .Ltw_bad
    add     x4, x3, x4
    add     x4, x4, x1, lsl #2
    ldp     w6, w7, [x4]
    cmp     w7, w6
    b.lo    .Ltw_bad
    sub     w2, w7, w6
    cmp     w2, #256
    b.hi    .Ltw_bad
    add     x1, x3, x5
    add     x1, x1, w6, uxtw
    mov     x0, #1
    b       sys_write_all
.Ltw_bad:
    mov     x0, xzr
    ret

    .balign 8
Lfib:       .quad 0x9E3779B97F4A7C15
Luser:      .long 151644, 872, 198
/* <|im_start|>system\n */
Lqwen3_system: .long 151644, 8948, 198
/* <|im_end|>\n */
Lqwen3_im_end: .long 151645, 198
/* <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n */
Lassistant: .long 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271
/* LFM3: <|im_start|>system\n */
Llfm3_system: .long 124899, 1897, 207
/* LFM3: <|im_end|>\n */
Llfm3_im_end: .long 124900, 207
/* LFM3: <|im_start|>user\n */
Llfm3_user: .long 124899, 5922, 207
/* LFM3: <|im_end|>\n<|im_start|>assistant\n */
Llfm3_assistant: .long 124900, 207, 124899, 63514, 207
/* LFM3: <think></think> */
Llfm3_nothink: .long 124901, 124902
/* Qwen3: \n<|im_start|>user\n (im_end already emitted as EOS) */
Lqwen3_user_turn: .long 198, 151644, 872, 198
Lqwen35_system: .long 248045, 8678, 198
Lqwen35_im_end: .long 248046, 198
Lqwen35_user: .long 248045, 846, 198
Lqwen35_assistant: .long 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271
Lqwen35_user_turn: .long 198, 248045, 846, 198
/* LFM3: \n<|im_start|>user\n (im_end already emitted as EOS) */
Llfm3_user_turn: .long 207, 124899, 5922, 207
