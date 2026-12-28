/* Freestanding greedy decode with explicit token IDs. The Linux process
 * and the Phase 2 guest each handle one request.
 */
    .include "constants.inc"
    .text

.macro address reg, sym
    .ifdef DARWIN
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
    .else
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
    .endif
.endm

.macro match name, target
    ldr     x0, [x19]
    address x1, \name
1:  ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    2f
    cbnz    w2, 1b
    b       \target
2:
.endm

    .ifndef BAREMETAL
    .ifdef DARWIN
    .globl _main
_main:
    add     x19, x1, #8                 /* dyld passes argc, argv */
    .else
    .globl _start
_start:
    add     x19, sp, #16                /* argv + 1 */
    .endif
    mov     x20, xzr                    /* model path */
    mov     x21, xzr                    /* prompt CSV */
    mov     x22, xzr                    /* generation limit */
    mov     x23, xzr                    /* --print-tokens */
    .ifdef TEXT
    mov     x28, xzr                    /* bit 0 = -p, bit 1 = --raw */
    .endif
    .ifdef THREADS
    mov     x26, xzr
    .endif
.Largs:
    ldr     x0, [x19]
    cbz     x0, .Lparsed
    match   print_opt, .Lprint
    .ifdef TEXT
    match   raw_opt, .Lraw
    .endif
    match   no_think_opt, .Lno_think
    match   think_opt, .Lthink
    match   chat_opt, .Lchat
    match   server_opt, .Lserver
    ldr     x1, [x19, #8]
    cbz     x1, .Lusage
    match   model_opt, .Lmodel
    match   token_opt, .Ltokens
    .ifdef TEXT
    match   prompt_opt, .Lprompt
    .endif
    match   count_opt, .Lcount
    match   temp_opt, .Ltemp
    match   topk_opt, .Ltopk
    match   seed_opt, .Lseed
    match   rep_opt, .Lrep
    match   system_opt, .Lsystem
    match   max_think_opt, .Lmax_think
    .ifdef THREADS
    match   threads_opt, .Lthreads
    .endif
    b       .Lusage
    .ifdef THREADS
.Lthreads:
    cbnz    x26, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cbz     x1, .Lusage
    cmp     x1, #MAX_THREADS
    b.hi    .Lusage
    mov     x26, x1
    b       .Lnext
    .endif
.Lprint:
    cbnz    x23, .Lusage
    mov     x23, #1
    add     x19, x19, #8
    b       .Largs
.Lmodel:
    cbnz    x20, .Lusage
    ldr     x20, [x19, #8]
    b       .Lnext
 .Lserver:
    address x8, g_server
    ldr     x9, [x8]
    cbnz    x9, .Lusage
    mov     x9, #1
    str     x9, [x8]
    add     x19, x19, #8
    b       .Largs
    .ifdef TEXT
.Lraw:
    tbnz    x28, #1, .Lusage
    orr     x28, x28, #2
    add     x19, x19, #8
    b       .Largs
.Lprompt:
    orr     x28, x28, #1
    .endif
.Ltokens:
    cbnz    x21, .Lusage
    ldr     x21, [x19, #8]
    b       .Lnext
.Ltemp:
    address x8, g_temp
    ldr     x9, [x8]
    cbnz    x9, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    /* 0 = greedy, 1..200 = 0.01..2.00 */
    cmp     x1, #200
    b.hi    .Lusage
    address x8, g_temp
    str     x1, [x8]
    b       .Lnext
.Ltopk:
    address x8, g_top_k
    ldr     x9, [x8]
    cbnz    x9, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cbz     x1, .Lusage
    address x8, g_top_k
    str     x1, [x8]
    b       .Lnext
.Lseed:
    address x8, g_seed
    ldr     x9, [x8]
    cbnz    x9, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cbz     x1, .Lusage
    address x8, g_seed
    str     x1, [x8]
    b       .Lnext
.Lrep:
    address x8, g_rep_pen
    ldr     x9, [x8]
    cbnz    x9, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cmp     x1, #100
    b.lo    .Lusage
    cmp     x1, #200
    b.hi    .Lusage
    address x8, g_rep_pen
    str     x1, [x8]
    b       .Lnext
.Lsystem:
    address x8, g_system
    ldr     x9, [x8]
    cbnz    x9, .Lusage
    ldr     x9, [x19, #8]
    address x8, g_system
    str     x9, [x8]
    b       .Lnext
.Lmax_think:
    address x8, g_max_think
    ldr     x9, [x8]
    cbnz    x9, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cbz     x1, .Lusage
    address x8, g_max_think
    str     x1, [x8]
    b       .Lnext
.Lno_think:
    address x8, g_think
    str     xzr, [x8]
    sub     x19, x19, #8
    b       .Lnext
.Lthink:
    address x8, g_think
    mov     x9, #1
    str     x9, [x8]
    sub     x19, x19, #8
    b       .Lnext
.Lchat:
    address x8, g_chat
    mov     x9, #1
    str     x9, [x8]
    sub     x19, x19, #8
    b       .Lnext
.Lcount:
    cbnz    x22, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cbz     x1, .Lusage
    cmp     x1, #MAX_GEN_TOKENS
    b.hi    .Lusage
    mov     x22, x1
.Lnext:
    add     x19, x19, #16
    b       .Largs

.Lparsed:
    cbz     x20, .Lusage
    address x8, g_server
    ldr     x9, [x8]
    cbnz    x9, .Lserver_init
    cbz     x21, .Lusage
    cbz     x22, .Lusage
    b       .Lparsed_args_ok
.Lserver_init:
    cbnz    x22, 1f
    mov     x22, #128
1:
    orr     x28, x28, #1
    mov     x0, x20
    mov     x1, xzr
    bl      model_init
    cbnz    x0, .Lload_error
    address x20, g_ctx
    .ifdef THREADS
    mov     x0, x26
    bl      start_workers
    cbz     x0, .Lsrv_ready
    address x1, worker_error
    b       .Lreport
.Lsrv_ready:
    .endif
    b       .Lserver_wait
.Lparsed_args_ok:
    .ifdef TEXT
    tbz     x28, #0, .Lcsv_mode
    cbnz    x23, .Lusage
    address x19, prompt
    mov     x0, x20
    /* Cap the arena before looking up the model's BPE tables. A byte
     * needs at most one token plus the fixed chat wrapper (+system). */
    mov     x1, #0
.Ltext_length:
    cmp     x1, #MAX_PROMPT_TOKENS
    b.hi    .Lbounds
    ldrb    w8, [x21, x1]
    add     x1, x1, #1
    cbnz    w8, .Ltext_length
    /* add system prompt length if present */
    address x8, g_system
    ldr     x8, [x8]
    cbz     x8, .Ltext_nosys
    mov     x9, #0
.Lsys_len:
    ldrb    w10, [x8, x9]
    add     x9, x9, #1
    cbnz    w10, .Lsys_len
    add     x1, x1, x9
    add     x1, x1, #8
.Ltext_nosys:
    add     x1, x1, #11
    /* LFM3 default no-think adds 2 tokens */
    add     x1, x1, #2
    add     x1, x1, x22
    sub     x1, x1, #1
    bl      model_init
    cbnz    x0, .Lload_error
    address x20, g_ctx
    mov     x0, x20
    mov     x1, x21
    mov     x2, x19
    lsr     x3, x28, #1
    bl      text_prompt
    cbz     x0, .Lbounds
    mov     x23, x0
    address x8, g_init_prompt_len
    str     x23, [x8]
    add     x21, x23, x22
    sub     x21, x21, #1
    b       .Lcheck_context
.Lcsv_mode:
    cbnz    x28, .Lusage
    .endif
    cbz     x23, .Lusage
    .else
    /* Phase 2 supplies a bounded boot request in place of Linux argv. */
    .globl decode
decode:
    mov     x20, x0                     /* mapped model length */
    mov     x21, x1                     /* NUL-terminated token CSV */
    mov     x22, x2
    cbz     x22, .Lusage
    cmp     x22, #MAX_GEN_TOKENS
    b.hi    .Lusage
    .endif
    address x19, prompt
    mov     x23, xzr                    /* prompt length */
    mov     x0, x21
.Lcsv:
    cmp     x23, #MAX_PROMPT_TOKENS
    b.hs    .Lusage
    bl      decimal
    str     w1, [x19, x23, lsl #2]
    add     x23, x23, #1
    cmp     w2, #','
    b.eq    .Lcsv
    cbnz    w2, .Lusage
    address x8, g_init_prompt_len
    str     x23, [x8]

    mov     x0, x20
    add     x1, x22, x23
    sub     x21, x1, #1                 /* last prediction needs no KV slot */
    mov     x1, x21
    bl      model_init
    cbnz    x0, .Lload_error
    address x20, g_ctx
    .ifdef TEXT
.Lcheck_context:
    .endif
    ldr     x8, [x20, #CTX_MAX_SEQ]
    cmp     x21, x8
    b.hi    .Lbounds
    ldr     x24, [x20, #CTX_VOCAB_SIZE]
    mov     x25, xzr
.Lvalidate:
    ldr     w0, [x19, x25, lsl #2]
    cmp     x0, x24
    b.hs    .Lbounds
    add     x25, x25, #1
    cmp     x25, x23
    b.lo    .Lvalidate

    .ifdef THREADS
    mov     x0, x26
    bl      start_workers
    cbz     x0, .Lready
    address x1, worker_error
    b       .Lreport
.Lready:
    .endif
    address x8, g_server
    ldr     x9, [x8]
    cbnz    x9, .Lserver_wait
    mrs     x0, cntvct_el0
    address x1, time_t0
    str     x0, [x1]
    mrs     x0, cntfrq_el0
    address x1, time_freq
    str     x0, [x1]
    mov     x25, xzr                    /* position */
.Lprefill:
    .ifdef PREFILL
    add     x0, x19, x25, lsl #2
    mov     x1, x25
    sub     x3, x23, x25
    mov     x4, #PREFILL_WIDTH
    cmp     x3, x4
    csel    x3, x3, x4, lo
    add     x25, x25, x3
    .else
    ldr     w0, [x19, x25, lsl #2]
    mov     x1, x25
    add     x25, x25, #1
    .endif
    cmp     x25, x23
    cset    x2, eq
    bl      transformer_forward
    /* server: stride checkpoint at 256-token boundaries */
    address x8, g_server
    ldr     x8, [x8]
    cbz     x8, .Lno_stride_ckpt
    address x8, q35_ckpt_base
    ldr     x8, [x8]
    cbz     x8, .Lno_stride_ckpt
    tst     x25, #0xFF
    b.ne    .Lno_stride_ckpt
    cmp     x25, x23
    b.hs    .Lno_stride_ckpt
    cbz     x25, .Lno_stride_ckpt
    mov     x0, x20
    mov     x1, #1
    bl      qwen35_snapshot_slot
    address x8, srv_ckpt_pos
    str     x25, [x8, #8]
    address x8, srv_ckpt_valid
    mov     x9, #1
    str     x9, [x8, #8]
.Lno_stride_ckpt:
    cmp     x25, x23
    b.lo    .Lprefill
    address x8, g_model_err
    ldr     x8, [x8]
    cbnz    x8, .Lmodel_error
    mrs     x0, cntvct_el0
    address x1, time_t1
    str     x0, [x1]
    /* server: save end-of-prefill checkpoint + prompt ids */
    address x8, g_server
    ldr     x8, [x8]
    cbz     x8, .Lno_end_ckpt
    address x8, q35_ckpt_base
    ldr     x8, [x8]
    cbz     x8, .Lno_end_ckpt
    mov     x0, x20
    mov     x1, xzr
    bl      qwen35_snapshot_slot
    address x8, srv_ckpt_pos
    str     x23, [x8]
    address x8, srv_ckpt_valid
    mov     x9, #1
    str     x9, [x8]
    address x8, srv_prev_ids
    mov     x9, xzr
.Lsrv_save_ids:
    cmp     x9, x23
    b.hs    .Lsrv_save_done
    ldr     w10, [x19, x9, lsl #2]
    str     w10, [x8, x9, lsl #2]
    add     x9, x9, #1
    b       .Lsrv_save_ids
.Lsrv_save_done:
    address x8, srv_prev_len
    str     x23, [x8]
.Lno_end_ckpt:
    .ifdef TEXT
    cbnz    x28, .Lgenerated
    .endif
    mov     x0, #2
    address x1, prefix
    bl      write_cstr
    cbnz    x0, .Lio
    .ifdef TEXT
.Lgenerated:
    .endif
    mov     x26, xzr
.Lpredict:
    ldr     x0, [x20, #CTX_BUF_LOGITS]
    mov     x1, x24
    /* repeat penalty */
    address x8, g_rep_pen
    ldr     x4, [x8]
    cbz     x4, .Lno_rep
    mov     x2, x19
    add     x3, x23, x26
    bl      apply_repeat_penalty
    ldr     x0, [x20, #CTX_BUF_LOGITS]
    mov     x1, x24
.Lno_rep:
    .ifdef DARWIN_TEST_LOGITS
    bl      __wrap_argmax_f32
    mov     x27, x0
    .else
    address x8, g_temp
    ldr     x9, [x8]
    cbz     x9, .Lgreedy_tok
    bl      sample_token
    b       .Lhave_tok
.Lgreedy_tok:
    bl      argmax_f32
.Lhave_tok:
    mov     x27, x0
    .endif
    /* store token (including stop tokens, for chat continuity) */
    add     x9, x23, x26
    cmp     x9, #MAX_PROMPT_TOKENS
    b.hs    1f
    str     w27, [x19, x9, lsl #2]
1:
    ldr     x8, [x20, #CTX_EOS_1]
    cmp     x27, x8
    b.eq    .Lstop_token
    ldr     x8, [x20, #CTX_EOS_2]
    cmp     x27, x8
    b.eq    .Lstop_token
    /* stop on chat turn start (im_start): LFM3=124899, Qwen3=151644 */
    movz    x8, #0xE7E3
    movk    x8, #0x1, lsl #16
    cmp     x27, x8
    b.eq    .Lstop_token
    movz    x8, #0x505C
    movk    x8, #0x2, lsl #16
    cmp     x27, x8
    b.eq    .Lstop_token
    movz    x8, #0xc8ed
    movk    x8, #0x3, lsl #16          /* Qwen3.5 im_start: 248045 */
    cmp     x27, x8
    b.eq    .Lstop_token
    /* think state tracking */
    movz    x8, #0xE7E5
    movk    x8, #0x1, lsl #16
    cmp     x27, x8
    b.eq    .Lthink_open_tok
    movz    x8, #0x5073
    movk    x8, #0x2, lsl #16
    cmp     x27, x8
    b.eq    .Lthink_open_tok
    movz    x8, #0xE7E6
    movk    x8, #0x1, lsl #16
    cmp     x27, x8
    b.eq    .Lthink_close_tok
    movz    x8, #0x5074
    movk    x8, #0x2, lsl #16
    cmp     x27, x8
    b.eq    .Lthink_close_tok
    movz    x8, #0xc904
    movk    x8, #0x3, lsl #16          /* Qwen3.5 think start: 248068 */
    cmp     x27, x8
    b.eq    .Lthink_open_tok
    movz    x8, #0xc905
    movk    x8, #0x3, lsl #16          /* Qwen3.5 think end: 248069 */
    cmp     x27, x8
    b.eq    .Lthink_close_tok
    b       .Lthink_count
.Lthink_open_tok:
    address x8, g_in_think
    mov     x9, #1
    str     x9, [x8]
    address x8, g_think_count
    str     xzr, [x8]
    b       .Lthink_count
.Lthink_close_tok:
    address x8, g_in_think
    str     xzr, [x8]
    address x8, g_think_count
    str     xzr, [x8]
    /* stop on think block close: LFM3=124902 (</think>) */
    movz    x8, #0xE7E6
    movk    x8, #0x1, lsl #16
    cmp     x27, x8
    b.eq    .Lstop_token
    movz    x8, #0x5074
    movk    x8, #0x2, lsl #16
    cmp     x27, x8
    b.eq    .Lstop_token
    b       .Lafter_think
.Lthink_count:
    address x8, g_in_think
    ldr     x9, [x8]
    cbz     x9, .Lafter_think
    address x8, g_max_think
    ldr     x10, [x8]
    cbz     x10, .Lafter_think
    address x8, g_think_count
    ldr     x9, [x8]
    add     x9, x9, #1
    str     x9, [x8]
    cmp     x9, x10
    b.hs    .Ldone
.Lafter_think:
    /* stop on think block close already handled above */
    .ifdef TEXT
    cbz     x28, .Lids
    mov     x0, x20
    mov     x1, x27
    bl      text_write
    b       .Lwritten
.Lids:
    .endif
    cbz     x26, .Lemit
    mov     x0, #2
    address x1, comma
    bl      write_cstr
    cbnz    x0, .Lio
.Lemit:
    mov     x0, #2
    mov     x1, x27
    bl      write_u64
    .ifdef TEXT
.Lwritten:
    .endif
    cbnz    x0, .Lio
    add     x26, x26, #1
    cmp     x26, x22
    b.hs    .Ldone
    .ifdef PREFILL
    sub     x0, x26, #1
    add     x0, x23, x0
    add     x0, x19, x0, lsl #2         /* generated token already stored */
    mov     x3, #1
    .else
    mov     x0, x27
    .endif
    mov     x1, x25
    mov     x2, #1
    bl      transformer_forward
    address x9, g_model_err
    ldr     x9, [x9]
    cbnz    x9, .Lmodel_error
    add     x25, x25, #1
    b       .Lpredict
.Lstop_token:
    add     x26, x26, #1
.Ldone:
    mrs     x0, cntvct_el0
    address x1, time_t2
    str     x0, [x1]
    /* print timing to stderr */
    mov     x0, #2
    address x1, newline
    bl      write_cstr
    mov     x0, #2
    address x1, prefill_ms_lbl
    bl      write_cstr
    address x1, time_t1
    ldr     x2, [x1]
    address x1, time_t0
    ldr     x3, [x1]
    sub     x2, x2, x3
    mov     x3, #1000
    mul     x2, x2, x3
    address x1, time_freq
    ldr     x3, [x1]
    udiv    x1, x2, x3
    mov     x0, #2
    bl      write_u64
    mov     x0, #2
    address x1, decode_ms_lbl
    bl      write_cstr
    address x1, time_t2
    ldr     x2, [x1]
    address x1, time_t1
    ldr     x3, [x1]
    sub     x2, x2, x3
    mov     x3, #1000
    mul     x2, x2, x3
    address x1, time_freq
    ldr     x3, [x1]
    udiv    x1, x2, x3
    mov     x0, #2
    bl      write_u64
    mov     x0, #2
    address x1, decode_tok_lbl
    bl      write_cstr
    mov     x0, #2
    mov     x1, x26
    bl      write_u64
    mov     x0, #2
    address x1, prompt_tok_lbl
    bl      write_cstr
    mov     x0, #2
    mov     x1, x23
    bl      write_u64
    mov     x0, #2
    address x1, newline
    bl      write_cstr
    /* server loop */
    address x8, g_server
    ldr     x9, [x8]
    cbz     x9, .Lnot_server
    mov     x0, #1
    address x1, server_eor
    bl      write_cstr
    b       .Lserver_wait
.Lnot_server:
    /* chat loop */
    address x8, g_chat
    ldr     x9, [x8]
    cbz     x9, .Lchat_done
    /* prompt */
.Lchat_prompt:
    mov     x0, #2
    address x1, chat_prompt
    bl      write_cstr
    /* read one line (byte by byte) */
    address x1, chat_in
    mov     x10, x1
    add     x11, x1, #4095
    mov     x12, xzr                  /* overflow flag */
.Lread_ch:
    mov     x0, #0
    cmp     x10, x11
    b.lo    .Lread_dst
    address x1, chat_in
    add     x1, x1, #4094             /* drain into last byte */
    mov     x12, #1
.Lread_dst:
    mov     x1, x10
    cmp     x12, #0
    b.eq    .Lread_do
    address x1, chat_in
    add     x1, x1, #4094
.Lread_do:
    mov     x2, #1
    bl      sys_read
    cmp     x0, #0
    b.eq    .Lread_eof
    b.lt    .Lread_err
    b       .Lread_got
.Lread_err:
    cmn     x0, #4
    b.eq    .Lread_ch
    b       .Lread_eof
.Lread_got:
    address x13, chat_in
    cmp     x12, #0
    b.eq    .Lread_loaded
    add     x13, x13, #4094
    b       .Lread_have
.Lread_loaded:
    mov     x13, x10
.Lread_have:
    ldrb    w3, [x13]
    cmp     w3, #10
    b.eq    .Lread_done
    cmp     w3, #13
    b.eq    .Lread_ch
    cmp     x12, #0
    b.ne    .Lread_ch
    add     x10, x10, #1
    b       .Lread_ch
.Lread_eof:
    address x1, chat_in
    cmp     x10, x1
    b.eq    .Lchat_done
.Lread_done:
    address x1, chat_in
    strb    wzr, [x10]
    /* empty or /exit? */
    address x1, chat_in
    ldrb    w3, [x1]
    cbz     w3, .Lchat_prompt

    adr     x4, chat_exit
    mov     x5, x1
.Lchk_exit:
    ldrb    w6, [x4], #1
    cbz     w6, .Lchat_done
    ldrb    w7, [x5], #1
    cmp     w6, w7
    b.ne    .Lchk_reset
    b       .Lchk_exit
.Lchk_reset:
    adr     x4, chat_reset
    address x5, chat_in
.Lchk_reset_loop:
    ldrb    w6, [x4], #1
    cbz     w6, .Ldo_reset
    ldrb    w7, [x5], #1
    cmp     w6, w7
    b.ne    .Lchk_stats
    b       .Lchk_reset_loop
.Lchk_stats:
    adr     x4, chat_stats
    address x5, chat_in
.Lchk_stats_loop:
    ldrb    w6, [x4], #1
    cbz     w6, .Ldo_stats
    ldrb    w7, [x5], #1
    cmp     w6, w7
    b.ne    .Lbuild_turn
    b       .Lchk_stats_loop
.Ldo_reset:
    address x8, g_init_prompt_len
    ldr     x23, [x8]
    mov     x25, xzr
    mov     x26, xzr
    address x8, g_in_think
    str     xzr, [x8]
    address x8, g_think_count
    str     xzr, [x8]
    address x20, g_ctx
    ldr     x24, [x20, #CTX_VOCAB_SIZE]
    /* re-prefill initial prompt */
    .ifdef PREFILL
.Lreset_prefill:
    cmp     x25, x23
    b.hs    .Lreset_done
    address x19, prompt
    add     x0, x19, x25, lsl #2
    mov     x1, x25
    sub     x3, x23, x25
    mov     x4, #PREFILL_WIDTH
    cmp     x3, x4
    csel    x3, x3, x4, lo
    add     x25, x25, x3
    cmp     x25, x23
    cset    x2, eq
    bl      transformer_forward
    address x9, g_model_err
    ldr     x9, [x9]
    cbnz    x9, .Lmodel_error
    b       .Lreset_prefill
.Lreset_done:
    .else
.Lreset_prefill:
    cmp     x25, x23
    b.hs    .Lreset_done
    address x19, prompt
    ldr     w0, [x19, x25, lsl #2]
    mov     x1, x25
    add     x25, x25, #1
    cmp     x25, x23
    cset    x2, eq
    bl      transformer_forward
    address x9, g_model_err
    ldr     x9, [x9]
    cbnz    x9, .Lmodel_error
    b       .Lreset_prefill
.Lreset_done:
    .endif
    mov     x0, #1
    address x1, chat_reset_msg
    bl      write_cstr
    b       .Lchat_prompt
.Ldo_stats:
    mov     x0, #2
    address x1, stats_lbl
    bl      write_cstr
    mov     x0, #2
    add     x1, x23, x26
    bl      write_u64
    mov     x0, #2
    address x1, stats_pos_lbl
    bl      write_cstr
    mov     x0, #2
    mov     x1, x25
    bl      write_u64
    mov     x0, #2
    address x1, stats_max_lbl
    bl      write_cstr
    mov     x0, #2
    mov     x1, #MAX_PROMPT_TOKENS
    sub     x1, x1, #64
    bl      write_u64
    mov     x0, #2
    address x1, newline
    bl      write_cstr
    b       .Lchat_prompt
.Lbuild_turn:
    /* x25 = KV position (fed). x23+x26 = buffer end (includes unfed stop token).
     * Append next turn tokens after buffer end; prefill from x25. */
    add     x9, x23, x26              /* buffer end */
    address x19, prompt
    add     x2, x19, x9, lsl #2       /* out buf */
    address x0, g_ctx
    address x1, chat_in
    address x8, g_model_arch
    ldr     w3, [x8]
    mov     x4, #MAX_PROMPT_TOKENS
    sub     x4, x4, x9                /* remaining capacity */
    bl      text_chat_turn
    cbz     x0, .Lchat_ctx_full
    /* x0 = new token count */
    add     x10, x23, x26             /* buffer end */
    add     x11, x10, x0              /* new total */
    /* guard: prompt buffer / context */
    mov     x12, #MAX_PROMPT_TOKENS
    sub     x12, x12, #64
    cmp     x11, x12
    b.hs    .Lchat_ctx_full
    address x20, g_ctx
    ldr     x12, [x20, #CTX_MAX_SEQ]
    add     x13, x11, x22
    sub     x13, x13, #1
    cmp     x13, x12
    b.hi    .Lchat_ctx_full
    mov     x23, x11
    mov     x26, xzr                  /* reset gen count */
    address x8, g_in_think
    str     xzr, [x8]
    address x8, g_think_count
    str     xzr, [x8]
    ldr     x24, [x20, #CTX_VOCAB_SIZE]
    /* reset per-turn timers/stats */
    mrs     x0, cntvct_el0
    address x1, time_t0
    str     x0, [x1]
    /* prefill new turn only (x25 unchanged) */
    .ifdef PREFILL
.Lchat_prefill:
    cmp     x25, x23
    b.hs    .Lchat_prefill_done
    address x19, prompt
    add     x0, x19, x25, lsl #2
    mov     x1, x25
    sub     x3, x23, x25
    mov     x4, #PREFILL_WIDTH
    cmp     x3, x4
    csel    x3, x3, x4, lo
    add     x25, x25, x3
    cmp     x25, x23
    cset    x2, eq
    bl      transformer_forward
    address x9, g_model_err
    ldr     x9, [x9]
    cbnz    x9, .Lmodel_error
    b       .Lchat_prefill
.Lchat_prefill_done:
    .else
.Lchat_prefill:
    cmp     x25, x23
    b.hs    .Lchat_prefill_done
    address x19, prompt
    ldr     w0, [x19, x25, lsl #2]
    mov     x1, x25
    add     x25, x25, #1
    cmp     x25, x23
    cset    x2, eq
    bl      transformer_forward
    address x9, g_model_err
    ldr     x9, [x9]
    cbnz    x9, .Lmodel_error
    b       .Lchat_prefill
.Lchat_prefill_done:
    .endif
    mrs     x0, cntvct_el0
    address x1, time_t1
    str     x0, [x1]
    address x1, time_t2
    str     x0, [x1]
    b       .Lpredict
.Lchat_ctx_full:
    mov     x0, #2
    address x1, chat_ctx_full
    bl      write_cstr
    /* fall through to done */
.Lserver_wait:
    /* header: "max_tokens temp sys_len prompt_len\n" */
    address x1, server_hdrbuf
    mov     x10, x1
    add     x11, x1, #127
.Lsrv_hdr_ch:
    mov     x0, #0
    mov     x1, x10
    cmp     x10, x11
    b.lo    1f
    sub     x1, x11, #1
1:  mov     x2, #1
    bl      sys_read
    cmp     x0, #0
    b.le    .Lchat_done
    ldrb    w3, [x10]
    cmp     w3, #10
    b.eq    .Lsrv_hdr_done
    cmp     w3, #13
    b.eq    .Lsrv_hdr_ch
    add     x10, x10, #1
    b       .Lsrv_hdr_ch
.Lsrv_hdr_done:
    strb    wzr, [x10]
    address x0, server_hdrbuf
    bl      decimal
    mov     x22, x1                 /* max_tokens */
    cbz     x22, .Lsrv_bad
    cmp     w2, #' '
    b.ne    .Lsrv_bad
    bl      decimal
    address x8, g_temp
    str     x1, [x8]
    cmp     w2, #' '
    b.ne    .Lsrv_bad
    bl      decimal
    mov     x23, x1                 /* sys_len */
    cmp     w2, #' '
    b.ne    .Lsrv_bad
    bl      decimal
    mov     x24, x1                 /* prompt_len */
    /* read system bytes */
    address x10, server_sysbuf
    mov     x25, x23
.Lsrv_read_sys:
    cbz     x25, .Lsrv_sys_done
    mov     x0, #0
    mov     x1, x10
    mov     x2, x25
    bl      sys_read
    cmp     x0, #0
    b.le    .Lchat_done
    add     x10, x10, x0
    sub     x25, x25, x0
    b       .Lsrv_read_sys
.Lsrv_sys_done:
    address x9, server_sysbuf
    strb    wzr, [x9, x23]
    /* read prompt bytes */
    address x10, server_prmbuf
    mov     x25, x24
.Lsrv_read_prm:
    cbz     x25, .Lsrv_prm_done
    mov     x0, #0
    mov     x1, x10
    mov     x2, x25
    bl      sys_read
    cmp     x0, #0
    b.le    .Lchat_done
    add     x10, x10, x0
    sub     x25, x25, x0
    b       .Lsrv_read_prm
.Lsrv_prm_done:
    address x9, server_prmbuf
    strb    wzr, [x9, x24]
    /* setup globals */
    address x8, g_system
    cbz     x23, .Lsrv_nosys
    address x9, server_sysbuf
    str     x9, [x8]
    b       .Lsrv_sys_set
.Lsrv_nosys:
    str     xzr, [x8]
.Lsrv_sys_set:
    address x8, g_in_think
    str     xzr, [x8]
    address x8, g_think_count
    str     xzr, [x8]
    /* tokenize prompt */
    address x20, g_ctx
    address x21, server_prmbuf
    address x19, prompt
    mov     x0, x20
    mov     x1, x21
    mov     x2, x19
    mov     x3, xzr
    bl      text_prompt
    cbz     x0, .Lsrv_bad
    mov     x23, x0                 /* prompt_len */
    address x8, g_init_prompt_len
    str     x23, [x8]
    add     x21, x23, x22
    sub     x21, x21, #1
    /* validate context */
    ldr     x8, [x20, #CTX_MAX_SEQ]
    cmp     x21, x8
    b.hi    .Lsrv_bad
    ldr     x24, [x20, #CTX_VOCAB_SIZE]
    mov     x25, xzr
.Lsrv_validate:
    cmp     x25, x23
    b.hs    .Lsrv_val_done
    ldr     w0, [x19, x25, lsl #2]
    cmp     x0, x24
    b.hs    .Lsrv_bad
    add     x25, x25, #1
    b       .Lsrv_validate
.Lsrv_val_done:
    /* prefix reuse: find LCP with previous prompt, pick best checkpoint */
    mov     x25, xzr                   /* default: prefill from 0 */
    address x8, srv_prev_len
    ldr     x10, [x8]
    cbz     x10, .Lsrv_full_reset
    cmp     x23, x10
    b.ls    .Lsrv_full_reset           /* must extend */
    /* LCP */
    address x11, srv_prev_ids
    mov     x12, xzr
.Lsrv_lcp:
    cmp     x12, x10
    b.hs    .Lsrv_lcp_done
    ldr     w13, [x19, x12, lsl #2]
    ldr     w14, [x11, x12, lsl #2]
    cmp     w13, w14
    b.ne    .Lsrv_lcp_done
    add     x12, x12, #1
    b       .Lsrv_lcp
.Lsrv_lcp_done:
    /* x12 = lcp */
    /* try slot 0: end-of-prefill (exact extension) */
    address x8, srv_ckpt_valid
    ldr     x13, [x8]                  /* slot 0 valid */
    cbz     x13, .Lsrv_try_stride
    address x8, srv_ckpt_pos
    ldr     x13, [x8]                  /* slot 0 pos */
    cmp     x13, x10
    b.ne    .Lsrv_try_stride           /* slot 0 must be prev_len */
    cmp     x13, x12
    b.hi    .Lsrv_try_stride           /* pos > lcp */
    cmp     x13, x23
    b.hs    .Lsrv_try_stride
    mov     x14, xzr                   /* slot 0 */
    mov     x25, x13
    b       .Lsrv_restore
.Lsrv_try_stride:
    /* try slot 1: stride checkpoint */
    address x8, srv_ckpt_valid
    ldr     x13, [x8, #8]
    cbz     x13, .Lsrv_full_reset
    address x8, srv_ckpt_pos
    ldr     x13, [x8, #8]
    cmp     x13, x12
    b.hi    .Lsrv_full_reset
    cmp     x13, x23
    b.hs    .Lsrv_full_reset
    cbz     x13, .Lsrv_full_reset
    mov     x14, #1
    mov     x25, x13
    b       .Lsrv_restore
.Lsrv_restore:
    /* restore S/conv from checkpoint; invalidate stale checkpoints */
    address x20, g_ctx
    mov     x0, x20
    mov     x1, x14
    bl      qwen35_restore_slot
    /* invalidate slot 0 (end checkpoint) - will be regenerated */
    address x8, srv_ckpt_valid
    str     xzr, [x8]
    address x8, srv_ckpt_pos
    str     xzr, [x8]
    /* invalidate slot 1 if its pos > restored pos */
    address x8, srv_ckpt_pos
    ldr     x9, [x8, #8]
    cmp     x9, x25
    b.ls    .Lsrv_prefill_go
    address x8, srv_ckpt_valid
    str     xzr, [x8, #8]
    address x8, srv_ckpt_pos
    str     xzr, [x8, #8]
    b       .Lsrv_prefill_go
.Lsrv_full_reset:
    address x20, g_ctx
    mov     x0, x20
    bl      qwen35_reset_state
    /* invalidate all checkpoints */
    address x8, srv_ckpt_valid
    str     xzr, [x8]
    str     xzr, [x8, #8]
    address x8, srv_ckpt_pos
    str     xzr, [x8]
    str     xzr, [x8, #8]
    mov     x25, xzr
.Lsrv_prefill_go:
    address x8, g_init_prompt_len
    ldr     x23, [x8]                  /* reload prompt_len */
    mrs     x0, cntvct_el0
    address x1, time_t0
    str     x0, [x1]
    mrs     x0, cntfrq_el0
    address x1, time_freq
    str     x0, [x1]
    mov     x26, xzr
    b       .Lprefill
.Lsrv_bad:
    mov     x0, #1
    address x1, server_eor
    bl      write_cstr
    b       .Lserver_wait

.Lchat_done:
    bl      model_free
    mov     x0, xzr
    b       .Lexit

/* Read one unsigned decimal. On return x1 is a uint32, w2 is the
 * delimiter and x0 points one byte beyond it. Reject empty fields. */
decimal:
    mov     x1, xzr
    mov     x4, #10
    ldrb    w2, [x0], #1
    sub     w3, w2, #'0'
    cmp     w3, #9
    b.hi    .Lusage
.Ldigit:
    madd    x1, x1, x4, x3
    lsr     x5, x1, #32
    cbnz    x5, .Lusage
    ldrb    w2, [x0], #1
    sub     w3, w2, #'0'
    cmp     w3, #9
    b.ls    .Ldigit
    ret

.Lload_error:
    address x1, g_model_err
    ldr     x1, [x1]
    cbnz    x1, .Lreport
    address x1, load_error
    b       .Lreport
.Lmodel_error:
    address x1, g_model_err
    ldr     x1, [x1]
    cbnz    x1, .Lreport
    address x1, load_error
    b       .Lreport
.Lbounds:
    address x1, bounds
    b       .Lreport
/* apply_repeat_penalty(logits=x0, vocab=x1, tokens=x2, ntok=x3, pen_x100=x4) */
apply_repeat_penalty:
    cbz     x4, .arp_ret
    cmp     x4, #100
    b.eq    .arp_ret
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0                 /* logits */
    mov     x9, x3
    cmp     x9, #64
    b.ls    1f
    mov     x9, #64
1:  /* start = ntok - window */
    sub     x10, x3, x9
    add     x2, x2, x10, lsl #2     /* ptr to window start */
    scvtf   s1, w4                  /* penalty */
    mov     w11, #100
    scvtf   s2, w11
    fdiv    s1, s1, s2              /* penalty factor */
.arp_loop:
    cbz     x9, .arp_done
    ldr     w11, [x2], #4
    cmp     w11, w1
    b.hs    .arp_next
    lsl     x12, x11, #2
    ldr     s0, [x19, x12]
    fcmp    s0, #0.0
    b.le    .arp_neg
    fdiv    s0, s0, s1
    b       .arp_store
.arp_neg:
    fmul    s0, s0, s1
.arp_store:
    str     s0, [x19, x12]
.arp_next:
    sub     x9, x9, #1
    b       .arp_loop
.arp_done:
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
.arp_ret:
    ret

/* sample_token(logits=x0, vocab=x1) -> x0 token id
 * Uses g_temp (hundredths), g_top_k, g_seed. Greedy if temp==0.
 */
sample_token:
    stp     x29, x30, [sp, #-176]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     d8, d9, [sp, #80]
    stp     d10, d11, [sp, #96]
    stp     d12, d13, [sp, #112]
    stp     d14, d15, [sp, #128]
    mov     x19, x0                 /* logits */
    mov     x20, x1                 /* vocab */
    address x8, g_temp
    ldr     x21, [x8]               /* temp*100 */
    cbz     x21, .samp_argmax

    /* find max for numerical stability */
    ldr     s8, [x19]
    mov     x22, #1
.samp_max:
    cmp     x22, x20
    b.hs    .samp_max_done
    lsl     x9, x22, #2
    ldr     s0, [x19, x9]
    fcmp    s0, s8
    b.le    1f
    fmov    s8, s0
1:  add     x22, x22, #1
    b       .samp_max
.samp_max_done:

    /* top-k threshold: find kth largest (simple k-pass) */
    address x8, g_top_k
    ldr     x23, [x8]               /* k */
    fmov    s14, s8                 /* threshold = max */
    cbz     x23, .samp_no_topk
    cmp     x23, #1
    b.ls    .samp_no_topk
    /* clamp k */
    cmp     x23, x20
    b.lo    2f
    mov     x23, x20
2:  /* find kth largest by repeated max-below-threshold */
    fmov    s14, s8                 /* current threshold */
    mov     x24, #1                 /* found count */
.samp_topk_outer:
    cmp     x24, x23
    b.hs    .samp_no_topk
    /* find max < s14 */
    mov     x22, #0
    movi    v15.4s, #0
    fmov    s15, wzr
    /* init s15 to -inf */
    mov     w9, #0xFF800000         /* -inf */
    fmov    s15, w9
    mov     x26, #0                 /* found any */
.samp_topk_scan:
    cmp     x22, x20
    b.hs    .samp_topk_scan_done
    lsl     x9, x22, #2
    ldr     s0, [x19, x9]
    fcmp    s0, s14
    b.ge    3f
    fcmp    s0, s15
    b.le    3f
    fmov    s15, s0
    mov     x26, #1
3:  add     x22, x22, #1
    b       .samp_topk_scan
.samp_topk_scan_done:
    cbz     x26, .samp_no_topk
    fmov    s14, s15
    add     x24, x24, #1
    b       .samp_topk_outer
.samp_no_topk:

    /* temperature scale: inv_temp = 100 / temp */
    mov     x9, #100
    scvtf   s9, x9
    scvtf   s10, x21
    fdiv    s9, s9, s10           /* 1/temp */

    /* compute exp((logit-max)*inv_temp) in place into a scratch? no scratch.
     * We'll do two passes: sum exp, then pick.
     * Use reservoir via cdf sampling with running sum.
     */
    /* pass 1: sum */
    movi    v11.4s, #0              /* sum (scalar in s11) */
    mov     x22, #0
.samp_sum:
    cmp     x22, x20
    b.hs    .samp_sum_done
    lsl     x9, x22, #2
    ldr     s0, [x19, x9]
    /* top-k filter */
    fcmp    s0, s14
    b.lt    .samp_sum_skip
    fsub    s0, s0, s8
    fmul    s0, s0, s9
    mov     x25, x30
    bl      .samp_exp
    mov     x30, x25
    fadd    s11, s11, s0
.samp_sum_skip:
    add     x22, x22, #1
    b       .samp_sum
.samp_sum_done:
    /* random threshold = rand01() * sum */
    mov     x25, x30
    bl      .samp_rand01
    mov     x30, x25
    fmul    s0, s0, s11
    fmov    s12, s0                 /* threshold */

    /* pass 2: select */
    mov     x22, #0
    movi    v13.4s, #0              /* cumsum */
.samp_pick:
    cmp     x22, x20
    b.hs    .samp_last
    lsl     x9, x22, #2
    ldr     s0, [x19, x9]
    fcmp    s0, s14
    b.lt    .samp_pick_skip
    fsub    s0, s0, s8
    fmul    s0, s0, s9
    mov     x25, x30
    bl      .samp_exp
    mov     x30, x25
    fadd    s13, s13, s0
    fcmp    s13, s12
    b.ge    .samp_ret
.samp_pick_skip:
    add     x22, x22, #1
    b       .samp_pick
.samp_last:
    sub     x22, x20, #1
.samp_ret:
    mov     x0, x22
    ldp     d14, d15, [sp, #128]
    ldp     d12, d13, [sp, #112]
    ldp     d10, d11, [sp, #96]
    ldp     d8, d9, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #176
    ret

.samp_argmax:
    mov     x0, x19
    mov     x1, x20
    bl      argmax_f32
    ldp     d14, d15, [sp, #128]
    ldp     d12, d13, [sp, #112]
    ldp     d10, d11, [sp, #96]
    ldp     d8, d9, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #176
    ret

/* exp(s0) -> s0 (approx). clobbers s1-s7, x9-x10 */
.samp_exp:
    /* clamp to [-20, 20] */
    fmov    s1, #-20.0
    fcmp    s0, s1
    b.gt    1f
    movi    v0.4s, #0
    ret
1:  fmov    s1, #20.0
    fcmp    s0, s1
    b.lt    2f
    fmov    s0, s1
2:  /* exp(x) = 2^(x*log2e) ; use polynomial approx for 2^frac */
    /* log2(e) = 1.4426950408889634 */
    adr     x9, .Llog2e
    ldr     s1, [x9]
    fmul    s0, s0, s1              /* x * log2e */
    /* n = floor(s0) */
    frintm  s2, s0                  /* floor */
    fsub    s3, s0, s2              /* frac [0,1) */
    fcvtzs  w9, s2                  /* n */
    /* 2^frac approx: 1 + frac*(ln2 + frac*(...)) using Horner */
    adr     x10, .Lexp_c
    ldr     s4, [x10]               /* c0 */
    ldr     s5, [x10, #4]           /* c1 */
    ldr     s6, [x10, #8]           /* c2 */
    ldr     s7, [x10, #12]          /* c3 */
    fmadd   s6, s3, s7, s6
    fmadd   s5, s3, s6, s5
    fmadd   s4, s3, s5, s4          /* 2^frac approx */
    /* scale by 2^n via IEEE754 exponent manipulation */
    add     w9, w9, #127
    cmp     w9, #0
    b.gt    3f
    movi    v0.4s, #0
    ret
3:  cmp     w9, #255
    b.lt    4f
    mov     w9, #254
4:  lsl     w9, w9, #23
    fmov    s1, w9
    fmul    s0, s4, s1
    ret

/* rand01() -> s0 in [0,1). uses g_seed */
.samp_rand01:
    address x9, g_seed
    ldr     x10, [x9]
    cbnz    x10, 1f
    mov     x10, #1
1:
    /* xorshift64* style mix (4 rounds for small seeds) */
    mov     x11, #4
2:  eor     x10, x10, x10, lsl #13
    eor     x10, x10, x10, lsr #7
    eor     x10, x10, x10, lsl #17
    subs    x11, x11, #1
    b.ne    2b
    str     x10, [x9]
    /* to float [0,1) */
    lsr     x10, x10, #40           /* 24 bits */
    scvtf   s0, x10
    adr     x9, .Lrand_scale
    ldr     s1, [x9]
    fmul    s0, s0, s1
    ret

    .balign 4
.Llog2e:     .float 1.4426950216293335
.Lexp_c:     .float 1.0
             .float 0.6931471824645996
             .float 0.24022650718688965
             .float 0.05550410830974579
.Lrand_scale: .float 5.960464477539063e-8  /* 1/2^24 */

.Lusage:
    address x1, usage
.Lreport:
    mov     x0, #2
    bl      write_cstr
.Lio:
    mov     x0, #2
.Lexit:
    .ifdef BAREMETAL
    b       poweroff
    .else
    .ifdef DARWIN
    mov     x16, #SYS_exit
    svc     #0x80
    .else
    mov     x8, #SYS_exit
    svc     #0
    .endif
    .endif

    .ifdef DARWIN
    .const
    .else
    .section .rodata
    .endif
    .ifndef BAREMETAL
model_opt:  .asciz "-m"
token_opt:  .asciz "--tokens"
count_opt:  .asciz "-n"
print_opt:  .asciz "--print-tokens"
temp_opt:   .asciz "--temp"
topk_opt:   .asciz "--top-k"
seed_opt:   .asciz "--seed"
rep_opt:    .asciz "--repeat-penalty"
system_opt: .asciz "--system"
max_think_opt: .asciz "--max-think-tokens"
no_think_opt: .asciz "--no-think"
think_opt:    .asciz "--think"
chat_opt:     .asciz "--chat"
server_opt:   .asciz "--server"
    .ifdef TEXT
prompt_opt: .asciz "-p"
raw_opt:    .asciz "--raw"
    .endif
    .endif
prefix:     .asciz "GEN_TOKENS:"
comma:      .asciz ","
newline:    .asciz "\n"
prefill_ms_lbl: .asciz "PREFILL_MS:"
decode_ms_lbl:  .asciz " DECODE_MS:"
decode_tok_lbl: .asciz " DECODE_TOKENS:"
prompt_tok_lbl: .asciz " PROMPT_TOKENS:"
chat_prompt: .asciz "\n> "
chat_exit: .asciz "/exit"
chat_reset: .asciz "/reset"
chat_stats: .asciz "/stats"
chat_reset_msg: .asciz "[reset]\n"
chat_ctx_full: .asciz "\n[chat] context full, exiting\n"
server_eor: .asciz "\n@@EOR\n"
stats_lbl: .asciz "[stats] tokens="
stats_pos_lbl: .asciz " pos="
stats_max_lbl: .asciz " max_prompt="

    .ifdef BAREMETAL
usage:      .asciz "error: invalid token CSV or generation count\n"
    .else
    .ifdef THREADS
threads_opt: .asciz "-t"
worker_error: .asciz "error: cannot create worker thread\n"
    .endif
    .ifdef TEXT
usage:      .asciz "usage: asm-llm -m MODEL (-p TEXT [--raw] [--chat] | --tokens ID[,ID...] --print-tokens) -n COUNT [-t N] [--temp N] [--top-k N] [--seed N] [--repeat-penalty N] [--system TEXT] [--think|--no-think] [--max-think-tokens N]\n"
    .else
    .ifdef THREADS
usage:      .asciz "usage: asm-llm [-t 1..16] -m MODEL --tokens ID[,ID...] -n COUNT --print-tokens\n"
    .else
usage:      .asciz "usage: asm-llm -m MODEL --tokens ID[,ID...] -n COUNT --print-tokens\n"
    .endif
    .endif
    .endif
bounds:     .asciz "error: token or context outside model bounds\n"
load_error: .asciz "error: failed to load .asmbin model\n"

    .bss
    .balign 16
prompt:
    .space MAX_PROMPT_TOKENS * 4
chat_in:
    .space 4096
server_hdrbuf:
    .space 128
server_sysbuf:
    .space 8192
server_prmbuf:
    .space 16384
srv_prev_ids:
    .space MAX_PROMPT_TOKENS * 4
    .balign 8
srv_prev_len: .quad 0
srv_ckpt_pos:
    .quad 0, 0
srv_ckpt_valid:
    .quad 0, 0
time_t0: .quad 0
time_t1: .quad 0
time_t2: .quad 0
time_freq: .quad 0
g_temp:    .quad 0          /* temperature * 100, 0=greedy */
g_top_k:   .quad 0          /* 0=disabled */
g_seed:    .quad 0
g_rep_pen: .quad 0          /* repeat penalty * 100, 0=disabled */
g_max_think: .quad 0        /* max tokens inside think block, 0=disabled */
g_think_count: .quad 0      /* counter */
g_in_think: .quad 0         /* state */
    .globl g_chat
g_chat: .quad 0             /* multi-turn chat mode */
    .globl g_server
g_server: .quad 0           /* persistent server mode */
g_init_prompt_len: .quad 0
    .globl g_think
g_think: .quad 0            /* opt-in: allow thinking */
    .globl g_system
g_system:  .quad 0          /* optional system prompt ptr */
