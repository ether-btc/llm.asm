    .include "constants.inc"
/* Qwen3 .asmbin v4 split Q4_0 rows: K/2 packed bytes then K/32 FP16
 * scales. A group of 32 bytes stores the low block first, then the high.
 * K is nonzero and divisible by 64. */
    .text
    .global matmul_q4_0, matmul_q4_0_range, dequant_row_q4_0

    .macro unpack_pair
    ldp     q0, q1, [x9], #32
    ushr    v2.16b, v0.16b, #4
    ushr    v3.16b, v1.16b, #4
    and     v0.16b, v0.16b, v30.16b
    and     v1.16b, v1.16b, v30.16b
    .irp v,v0.16b,v1.16b,v2.16b,v3.16b
    sub     \v, \v, v31.16b
    .endr
    .endm

/* x0=row, x1=FP32 output, x2=K. Clobbers x0-x2,x9,v0-v7,v16,v30-v31,NZCV. */
dequant_row_q4_0:
    movi    v30.16b, #15
    movi    v31.16b, #8
    mov     x9, x0
    add     x0, x0, x2, lsr #1
.Lembed:
    unpack_pair
    .macro expand16 src
    sxtl    v4.8h, \src\().8b
    sxtl2   v5.8h, \src\().16b
    sxtl    v6.4s, v4\().4h
    sxtl2   v7.4s, v4\().8h
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v16.s[0]
    fmul    v7.4s, v7.4s, v16.s[0]
    stp     q6, q7, [x1], #32
    sxtl    v6.4s, v5\().4h
    sxtl2   v7.4s, v5\().8h
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v16.s[0]
    fmul    v7.4s, v7.4s, v16.s[0]
    stp     q6, q7, [x1], #32
    .endm
    ldr     h16, [x0], #2
    fcvt    s16, h16
    expand16 v0
    expand16 v1
    ldr     h16, [x0], #2
    fcvt    s16, h16
    expand16 v2
    expand16 v3
    subs    x2, x2, #64
    b.ne    .Lembed
    ret

/* x0=W, x1=packed Q8_0 input, x2=FP32 output, x3=rows, x4=K.
 * Clobbers x0,x2,x3,x9-x14,v0-v7,v16-v20,v30-v31,NZCV. */
    .macro dot32 a,b,lane
    ldp     q4, q5, [x10], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, \a\().16b, v4.16b
    sdot    v6.4s, \b\().16b, v5.16b
    .else
    /* Two signed products fit int16 even for (-8)*(-128). */
    smull   v6.8h, \a\().8b, v4.8b
    smull2  v7.8h, \a\().16b, v4.16b
    smlal   v6.8h, \b\().8b, v5.8b
    smlal2  v7.8h, \b\().16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     v18.s[\lane], v6.s[0]
    .endm

/* matmul_q4_0_range(W, q8_x, out, K, first, end)
 * x0=W x1=in x2=out x3=K x4=first x5=end. Computes rows [first,end). */
matmul_q4_0_range:
    cmp     x4, x5
    b.hs    .Lq4r_done
    lsr     x7, x3, #1
    add     x7, x7, x3, lsr #4      /* row stride = K/2 + K/16 */
    madd    x0, x4, x7, x0
    add     x2, x2, x4, lsl #2
    sub     x6, x5, x4              /* rows */
    mov     x4, x3                  /* K */
    mov     x3, x6                  /* rows */
    b       matmul_q4_0
.Lq4r_done:
    ret

matmul_q4_0:
    cbz     x3, .Ldone
    movi    v30.16b, #15
    movi    v31.16b, #8
    lsr     x14, x4, #1
    add     x14, x14, x4, lsr #4
.Lrow:
    mov     x9, x0
    mov     x10, x1
    add     x11, x0, x4, lsr #1
    add     x12, x1, x4
    lsr     x13, x4, #7
    movi    v16.4s, #0
    fmov    s17, wzr
    cbz     x13, .Ltail
.Lgroup:
    unpack_pair
    dot32   v0,v1,0
    dot32   v2,v3,1
    unpack_pair
    dot32   v0,v1,2
    dot32   v2,v3,3
    ldr     d19, [x11], #8
    fcvtl   v19.4s, v19.4h
    ldr     q20, [x12], #16
    scvtf   v18.4s, v18.4s
    fmul    v19.4s, v19.4s, v20.4s
    fmla    v16.4s, v18.4s, v19.4s
    subs    x13, x13, #1
    b.ne    .Lgroup
.Ltail:
    /* The AVX2 reference accumulates two remaining blocks separately. */
    tbz     x4, #6, .Lstore
    unpack_pair
    dot32   v0,v1,0
    dot32   v2,v3,1
    ldr     s19, [x11]
    fcvtl   v19.4s, v19.4h
    ldr     d20, [x12]
    scvtf   v18.2s, v18.2s
    fmul    v19.2s, v19.2s, v20.2s
    fmadd   s17, s18, s19, s17
    dup     s18, v18.s[1]
    fmla    s17, s18, v19.s[1]
.Lstore:
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    fadd    s16, s16, s17
    str     s16, [x2], #4
    add     x0, x0, x14
    subs    x3, x3, #1
    b.ne    .Lrow
.Ldone:
    ret

/* matmul_q4_0_2tok(W, qx0, qx1, out0, out1, nrows, K, fp16_scales)
 * x0=W x1=qx0 x2=qx1 x3=out0 x4=out1 x5=nrows x6=K x7=fp16_scales
 * Two outputs per weight row (reads weights once).
 * Clobbers x0-x17, v0-v7, v16-v24, v30-v31, NZCV.
 */
    .global matmul_q4_0_2tok, matmul_q4_0_2tok_range
/* matmul_q4_0_2tok_range(W, qx0, qx1, out0, out1, K, first, end)
 * x0=W x1=qx0 x2=qx1 x3=out0 x4=out1 x5=K x6=first x7=end */
matmul_q4_0_2tok_range:
    cmp     x6, x7
    b.hs    .L2r_done
    lsr     x9, x5, #1
    add     x9, x9, x5, lsr #4      /* row stride */
    madd    x0, x6, x9, x0
    add     x3, x3, x6, lsl #2
    add     x4, x4, x6, lsl #2
    sub     x9, x7, x6               /* rows */
    mov     x10, x5                  /* K */
    mov     x5, x9                   /* nrows */
    mov     x6, x10                  /* K */
    mov     x7, xzr                  /* fp16_scales unused */
    b       matmul_q4_0_2tok
.L2r_done:
    ret

matmul_q4_0_2tok:
    cbz     x5, .L2_done
    stp     x19, x20, [sp, #-16]!
    movi    v30.16b, #15
    movi    v31.16b, #8
    lsr     x14, x6, #1
    add     x14, x14, x6, lsr #4        /* row stride */
    mov     x19, x1                      /* qx0 base */
    mov     x20, x2                      /* qx1 base */
.L2_row:
    mov     x9, x0                       /* W row */
    mov     x10, x19                     /* qx0 data */
    mov     x15, x20                     /* qx1 data */
    add     x11, x0, x6, lsr #1          /* W scales */
    add     x12, x19, x6                 /* qx0 scales */
    add     x16, x20, x6                 /* qx1 scales */
    lsr     x13, x6, #7                  /* 128-weight groups */
    movi    v16.4s, #0                   /* acc tok0 */
    movi    v21.4s, #0                   /* acc tok1 */
    fmov    s17, wzr                     /* tail acc tok0 */
    fmov    s23, wzr                     /* tail acc tok1 */
    cbz     x13, .L2_tail
.L2_group:
    unpack_pair                          /* v0-v3 */
    /* tok0 block 0,1 */
    dot32   v0,v1,0
    dot32   v2,v3,1
    /* tok1 block 0,1 (same weights, qx1) */
    ldp     q4, q5, [x15], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, v0.16b, v4.16b
    sdot    v6.4s, v1.16b, v5.16b
    .else
    smull   v6.8h, v0.8b, v4.8b
    smull2  v7.8h, v0.16b, v4.16b
    smlal   v6.8h, v1.8b, v5.8b
    smlal2  v7.8h, v1.16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     v22.s[0], v6.s[0]
    ldp     q4, q5, [x15], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, v2.16b, v4.16b
    sdot    v6.4s, v3.16b, v5.16b
    .else
    smull   v6.8h, v2.8b, v4.8b
    smull2  v7.8h, v2.16b, v4.16b
    smlal   v6.8h, v3.8b, v5.8b
    smlal2  v7.8h, v3.16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     v22.s[1], v6.s[0]

    unpack_pair                          /* v0-v3 */
    /* tok0 block 2,3 */
    dot32   v0,v1,2
    dot32   v2,v3,3
    /* tok1 block 2,3 */
    ldp     q4, q5, [x15], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, v0.16b, v4.16b
    sdot    v6.4s, v1.16b, v5.16b
    .else
    smull   v6.8h, v0.8b, v4.8b
    smull2  v7.8h, v0.16b, v4.16b
    smlal   v6.8h, v1.8b, v5.8b
    smlal2  v7.8h, v1.16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     v22.s[2], v6.s[0]
    ldp     q4, q5, [x15], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, v2.16b, v4.16b
    sdot    v6.4s, v3.16b, v5.16b
    .else
    smull   v6.8h, v2.8b, v4.8b
    smull2  v7.8h, v2.16b, v4.16b
    smlal   v6.8h, v3.8b, v5.8b
    smlal2  v7.8h, v3.16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     v22.s[3], v6.s[0]

    /* scales: weight_scales * act_scales, apply to both tokens */
    ldr     d19, [x11], #8
    fcvtl   v19.4s, v19.4h              /* weight scales f32 */
    ldr     q20, [x12], #16              /* tok0 act scales */
    ldr     q24, [x16], #16              /* tok1 act scales */
    scvtf   v18.4s, v18.4s
    scvtf   v22.4s, v22.4s
    fmul    v20.4s, v19.4s, v20.4s       /* ws * as0 */
    fmul    v24.4s, v19.4s, v24.4s       /* ws * as1 */
    fmla    v16.4s, v18.4s, v20.4s
    fmla    v21.4s, v22.4s, v24.4s
    subs    x13, x13, #1
    b.ne    .L2_group
.L2_tail:
    tbz     x6, #6, .L2_store
    unpack_pair
    dot32   v0,v1,0
    dot32   v2,v3,1
    /* tok1 tail */
    ldp     q4, q5, [x15], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, v0.16b, v4.16b
    sdot    v6.4s, v1.16b, v5.16b
    .else
    smull   v6.8h, v0.8b, v4.8b
    smull2  v7.8h, v0.16b, v4.16b
    smlal   v6.8h, v1.8b, v5.8b
    smlal2  v7.8h, v1.16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     v22.s[0], v6.s[0]
    ldp     q4, q5, [x15], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, v2.16b, v4.16b
    sdot    v6.4s, v3.16b, v5.16b
    .else
    smull   v6.8h, v2.8b, v4.8b
    smull2  v7.8h, v2.16b, v4.16b
    smlal   v6.8h, v3.8b, v5.8b
    smlal2  v7.8h, v3.16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     v22.s[1], v6.s[0]

    ldr     s19, [x11]
    fcvtl   v19.4s, v19.4h              /* weight scales */
    ldr     d20, [x12]                  /* tok0 act scales */
    ldr     d24, [x16]                  /* tok1 act scales */
    scvtf   v18.2s, v18.2s
    scvtf   v22.2s, v22.2s
    fmul    v20.2s, v19.2s, v20.2s      /* ws*as0 */
    fmul    v24.2s, v19.2s, v24.2s      /* ws*as1 */
    fmadd   s17, s18, s20, s17
    dup     s18, v18.s[1]
    fmla    s17, s18, v20.s[1]
    fmov    s6, s24
    fmadd   s23, s22, s6, s23
    dup     s22, v22.s[1]
    dup     s6, v24.s[1]
    fmadd   s23, s22, s6, s23
.L2_store:
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    fadd    s16, s16, s17
    str     s16, [x3], #4
    faddp   v21.4s, v21.4s, v21.4s
    faddp   s21, v21.2s
    fadd    s21, s21, s23
    str     s21, [x4], #4
    add     x0, x0, x14
    subs    x5, x5, #1
    b.ne    .L2_row
    ldp     x19, x20, [sp], #16
.L2_done:
    ret

/* Four tokens share each unpacked weight pair. Stack arguments are nrows,
 * K, fp16_scales (the split Q4 format always uses FP16), and out3. */
    .macro dot32_4 ptr, dst, a, b, lane
    ldp     q4, q5, [\ptr], #32
    .ifdef DOTPROD
    movi    v6.4s, #0
    sdot    v6.4s, \a\().16b, v4.16b
    sdot    v6.4s, \b\().16b, v5.16b
    .else
    smull   v6.8h, \a\().8b, v4.8b
    smull2  v7.8h, \a\().16b, v4.16b
    smlal   v6.8h, \b\().8b, v5.8b
    smlal2  v7.8h, \b\().16b, v5.16b
    saddlp  v6.4s, v6.8h
    sadalp  v6.4s, v7.8h
    .endif
    addv    s6, v6.4s
    mov     \dst\().s[\lane], v6.s[0]
    .endm

    .macro dot_pair_4 lane0, lane1
    unpack_pair
    dot32_4 x10, v18, v0, v1, \lane0
    dot32_4 x10, v18, v2, v3, \lane1
    dot32_4 x15, v22, v0, v1, \lane0
    dot32_4 x15, v22, v2, v3, \lane1
    dot32_4 x17, v24, v0, v1, \lane0
    dot32_4 x17, v24, v2, v3, \lane1
    dot32_4 x8,  v29, v0, v1, \lane0
    dot32_4 x8,  v29, v2, v3, \lane1
    .endm

    .macro group_4 ptr, dots, acc
    ldr     q20, [\ptr], #16
    scvtf   \dots\().4s, \dots\().4s
    fmul    v20.4s, v19.4s, v20.4s
    fmla    \acc\().4s, \dots\().4s, v20.4s
    .endm

    .macro tail_4 ptr, dots, scalar, acc
    ldr     d20, [\ptr]
    scvtf   \dots\().2s, \dots\().2s
    fmul    v20.2s, v19.2s, v20.2s
    fmadd   \acc, \scalar, s20, \acc
    dup     s6, \dots\().s[1]
    fmla    \acc, s6, v20.s[1]
    .endm

    .macro store_4 acc, scalar, tail, ptr
    faddp   \acc\().4s, \acc\().4s, \acc\().4s
    faddp   \scalar, \acc\().2s
    fadd    \scalar, \scalar, \tail
    str     \scalar, [\ptr], #4
    .endm

    .global matmul_q4_0_4tok, matmul_q4_0_4tok_range
/* matmul_q4_0_4tok_range(W, ctx, K, first, end)
 * ctx: {qx0,qx1,qx2,qx3,out0,out1,out2,out3} */
matmul_q4_0_4tok_range:
    cmp     x3, x4
    b.hs    .L4r_done
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x1
    mov     x20, x2
    mov     x21, x3
    mov     x22, x4
    lsr     x12, x20, #1
    add     x12, x12, x20, lsr #4
    madd    x0, x21, x12, x0
    ldp     x1, x2, [x19]
    ldp     x3, x4, [x19, #16]
    ldp     x5, x6, [x19, #32]
    ldp     x7, x12, [x19, #48]
    add     x5, x5, x21, lsl #2
    add     x6, x6, x21, lsl #2
    add     x7, x7, x21, lsl #2
    add     x12, x12, x21, lsl #2
    sub     x10, x22, x21
    sub     sp, sp, #32
    stp     x10, x20, [sp]
    str     xzr, [sp, #16]
    str     x12, [sp, #24]
    bl      matmul_q4_0_4tok
    add     sp, sp, #32
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x29, x30, [sp], #48
.L4r_done:
    ret

matmul_q4_0_4tok:
    ldr     x9, [sp]
    cbz     x9, .L4_done
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    mov     x28, x9
    ldr     x27, [sp, #88]
    ldr     x26, [sp, #104]
    mov     x19, x1
    mov     x20, x2
    mov     x21, x3
    mov     x22, x4
    mov     x23, x5
    mov     x24, x6
    mov     x25, x7
    lsr     x14, x27, #1
    add     x14, x14, x27, lsr #4
    movi    v30.16b, #15
    movi    v31.16b, #8
.L4_row:
    mov     x9, x0
    mov     x10, x19
    mov     x15, x20
    mov     x17, x21
    mov     x8, x22
    add     x11, x0, x27, lsr #1
    add     x12, x19, x27
    add     x16, x20, x27
    add     x1, x21, x27
    add     x2, x22, x27
    lsr     x13, x27, #7
    movi    v16.4s, #0
    movi    v21.4s, #0
    movi    v25.4s, #0
    movi    v27.4s, #0
    fmov    s17, wzr
    fmov    s23, wzr
    fmov    s26, wzr
    fmov    s28, wzr
    cbz     x13, .L4_tail
.L4_group:
    dot_pair_4 0, 1
    dot_pair_4 2, 3
    ldr     d19, [x11], #8
    fcvtl   v19.4s, v19.4h
    group_4 x12, v18, v16
    group_4 x16, v22, v21
    group_4 x1, v24, v25
    group_4 x2, v29, v27
    subs    x13, x13, #1
    b.ne    .L4_group
.L4_tail:
    tbz     x27, #6, .L4_store
    dot_pair_4 0, 1
    ldr     s19, [x11]
    fcvtl   v19.4s, v19.4h
    tail_4 x12, v18, s18, s17
    tail_4 x16, v22, s22, s23
    tail_4 x1, v24, s24, s26
    tail_4 x2, v29, s29, s28
.L4_store:
    store_4 v16, s16, s17, x23
    store_4 v21, s21, s23, x24
    store_4 v25, s25, s26, x25
    store_4 v27, s27, s28, x26
    add     x0, x0, x14
    subs    x28, x28, #1
    b.ne    .L4_row
    ldp     x19, x20, [sp]
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x25, x26, [sp, #48]
    ldp     x27, x28, [sp, #64]
    add     sp, sp, #80
.L4_done:
    ret

/* x0=128-byte header. Return w0=projection mask plus bit 7 for embedding,
 * or -1 on unsupported flags. Clobbers x0-x3 and NZCV. Caller validates
 * dimensions and tensor spans separately. */
    .global q4_mask
q4_mask:
    ldr     w1, [x0, #HDR_FLAGS]
    ldr     w2, [x0, #HDR_VERSION]
    cmp     w2, #ASMBIN_VERSION_V4
    b.eq    .Lv4
    tst     w1, #~7
    b.ne    .Linvalid
    mov     w0, wzr
    ret
.Lv4:
    tst     w1, #~31                    /* excludes Q4_K and Q1 */
    b.ne    .Linvalid
    tst     w1, #HDR_FLAG_FP16_SCALES
    b.eq    .Linvalid
    tst     w1, #(HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED)
    b.eq    .Linvalid
    ldr     w0, [x0, #HDR_Q4_MASK]
    tst     w0, #~127
    b.ne    .Linvalid
    tst     w1, #HDR_FLAG_Q4_LAYERS
    b.ne    .Llayers
    cbnz    w0, .Linvalid
    b       .Lembedding
.Llayers:
    cbnz    w0, .Lgroups
    mov     w0, #127                    /* legacy all-Q4 mask */
.Lgroups:
    and     w2, w0, #7
    cbz     w2, .Lgate
    cmp     w2, #7
    b.ne    .Linvalid
.Lgate:
    and     w2, w0, #0x30
    cbz     w2, .Lembedding
    cmp     w2, #0x30
    b.ne    .Linvalid
.Lembedding:
    tst     w1, #HDR_FLAG_Q4_EMBED
    b.eq    .Lvalid
    tst     w1, #HDR_FLAG_TIED_EMB
    b.eq    .Linvalid
    orr     w0, w0, #128
.Lvalid:
    ret
.Linvalid:
    mov     w0, #-1
    ret
