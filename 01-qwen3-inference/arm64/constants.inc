/* Linux AArch64 syscall numbers, .asmbin fields and local context. */

    .ifdef DARWIN
/* Darwin arm64 BSD trap numbers from the macOS SDK. fstat64 writes
 * 144 bytes, within model_init's 160-byte stat buffer. */
.equ SYS_write,             4
.equ SYS_close,             6
.equ SYS_fstat,             339
.equ SYS_mmap,              197
.equ SYS_munmap,            73
.equ SYS_exit,              1
.equ SYS_open,              5
    .ifdef THREADS
.equ MAX_THREADS,           16
    .endif
.equ PROT_READ,             1
.equ PROT_RW,               3
.equ MAP_PRIVATE,           2
.equ MAP_PRIV_ANON,         0x1002
.equ STAT_ST_SIZE,          96
    .else
.equ SYS_write,             64
.equ SYS_close,             57
.equ SYS_fstat,             80
.equ SYS_mmap,              222
.equ SYS_munmap,            215
    .ifdef THREADS
.equ MAX_THREADS,           16
.equ SYS_exit,              94         /* exit_group */
    .else
.equ SYS_exit,              93
    .endif
.equ SYS_openat,            56

.equ PROT_READ,             1
.equ PROT_RW,               3
.equ MAP_PRIVATE,           2
.equ MAP_PRIV_ANON,         0x22
.equ STAT_ST_SIZE,          48

    .endif

.equ ASMBIN_MAGIC,          0x4C4D5341
.equ ASMBIN_VERSION,        1
.equ ASMBIN_VERSION_V2,     2
.equ ASMBIN_VERSION_V3,     3
.equ HDR_FLAG_TIED_EMB,     1
.equ HDR_FLAG_QK_NORM,      2
.equ HDR_FLAG_FP16_SCALES,  4

.equ ASMBIN_VERSION_V4,     4
.equ HDR_FLAG_Q4_LAYERS,    8
.equ HDR_FLAG_Q4_EMBED,     16
.equ HDR_Q4_MASK,           120
.equ CTX_Q4_MASK,           344

.equ HDR_MAGIC,             0
.equ HDR_VERSION,           4
.equ HDR_DIM,               8
.equ HDR_HIDDEN_DIM,        12
.equ HDR_N_LAYERS,          16
.equ HDR_N_HEADS,           20
.equ HDR_N_KV_HEADS,        24
.equ HDR_HEAD_DIM,          28
.equ HDR_VOCAB_SIZE,        32
.equ HDR_MAX_SEQ_LEN,       36
.equ HDR_RMS_EPS,           40
.equ HDR_ROPE_THETA,        44
.equ HDR_EOS_1,             48
.equ HDR_EOS_2,             52
.equ HDR_HT_MASK,           56
.equ HDR_FLAGS,             60
.equ HDR_OFF_TOKENIZER,     64
.equ HDR_OFF_EMBED,         72
.equ HDR_OFF_LAYERS,        80
.equ HDR_LAYER_STRIDE,      88
.equ HDR_OFF_FINAL_NORM,    96
.equ HDR_FILE_SIZE,         104

.equ TOKH_OFF_B2T,          0
.equ TOKH_OFF_OFFSETS,      8
.equ TOKH_OFF_BYTES,        16
.equ TOKH_OFF_HT,           24

.equ TOK_THINK_END,         151668
.equ MODEL_MAX_K,         16384
.equ MODEL_MAX_LAYERS,    255         /* sanity bound; Qwen3-32B has 64 */
.equ MODEL_HT_MASK,       0x7FFFF     /* 2^19 slots */
.equ TOK_HEADER_BYTES,    64          /* tokenizer section fixed header */
.equ TOK_B2T_BYTES,       1024        /* uint32 byte_to_tok[256] */
.equ TOK_HT_BYTES,        8388608     /* (0x7FFFF+1) * 16 */
.equ HDR_OFF_LM_HEAD,     112
.equ MAX_PROMPT_TOKENS,     65536
.equ MAX_GEN_TOKENS,        65536

.equ CTX_MMAP_BASE,         0
.equ CTX_MMAP_SIZE,         8
.equ CTX_ARENA_BASE,        16
.equ CTX_ARENA_SIZE,        24
.equ CTX_LM_HEAD_PTR,       32
.equ CTX_EMB_PTR,           64
.equ CTX_LAYERS_PTR,        72
.equ CTX_FINAL_NORM_PTR,    80
.equ CTX_DIM,               88
.equ CTX_HIDDEN_DIM,        96
.equ CTX_N_LAYERS,          104
.equ CTX_N_HEADS,           112
.equ CTX_N_KV_HEADS,        120
.equ CTX_HEAD_DIM,          128
.equ CTX_Q_DIM,             136
.equ CTX_KV_DIM,            144
.equ CTX_VOCAB_SIZE,        152
.equ CTX_MAX_SEQ,           160
.equ CTX_LAYER_STRIDE,      168
.equ CTX_EOS_1,             184
.equ CTX_EOS_2,             192
.equ CTX_RMS_EPS,           200
.equ CTX_ROPE_THETA,        204

.equ CTX_BUF_X,             208
.equ CTX_BUF_XB,            216
.equ CTX_BUF_Q,             224
.equ CTX_BUF_K,             232
.equ CTX_BUF_V,             240
.equ CTX_BUF_ATT_OUT,       248
.equ CTX_BUF_ATT_SCR,       256
.equ CTX_BUF_GATE,          264
.equ CTX_BUF_UP,            272
.equ CTX_BUF_LOGITS,        280
.equ CTX_BUF_XQ,            288
.equ CTX_BUF_INV_FREQ,      296
.equ CTX_BUF_COS,           304
.equ CTX_BUF_SIN,           312
.equ CTX_BUF_K_CACHE,       320
.equ CTX_BUF_V_CACHE,       328
.equ CTX_FP16_SCALES,       368
.equ CTX_SCALE_SHIFT,       372
    .ifdef PREFILL
.equ PREFILL_WIDTH,         4
.equ CTX_LANE_STRIDE,       336
    .endif
.equ CTX_SIZE,              384

/* --- LFM3 (v7 .asmbin) additions (M2.1) --- */
/* Version/flags follow pi5 reference (d11cc7e). */
.equ ASMBIN_VERSION_V7,     7
.equ HDR_FLAG_Q4_LAYERS_V7, 64         /* v7: Q4 layers bit in flags (reference FLAGS=79 includes this) */
.equ HDR_OFF_ROT,           88          /* v7 reuses v2 layer_stride slot for rotations offset */
.equ HDR_OFF_HEAD,          120         /* v15 MTP head offset slot (0 for plain v7) */

/* LFM3 layer kinds (first u32 of each layer block, followed by 60B zero pad) */
.equ KIND_CONV,             0
.equ KIND_FULL,             1           /* full attention */
.equ KIND_NEAR,             2           /* sliding-window attention */
.equ LFM3_WINDOW,           256
.equ LFM3_TAPS,             7

/* LFM3 tokenizer extra table offsets (v6-style tokenizer section) */
.equ TOKH_OFF_CLS,          32          /* codepoint class table offset */
.equ TOKH_OFF_VT,           40          /* whole-piece FNV-1a table offset */
.equ LFM3_CLS_PAGES,        0x2200
.equ LFM3_VT_MASK,          0x3FFFF
.equ LFM3_C_OTHER,          0
.equ LFM3_C_LETTER,         1
.equ LFM3_C_NUMBER,         2
.equ LFM3_C_WHITE,          3
.equ LFM3_C_NEWLINE,        4

/* LFM3 special token ids (from config/model card) */
.equ LFM3_TOK_BOS,          124894
.equ LFM3_TOK_EOS,          124900      /* <|im_end|> / generation stop */
.equ LFM3_TOK_PAD,          124893
.equ LFM3_TOK_IM_START,     124899
.equ LFM3_TOK_IM_END,       124900
.equ LFM3_TOK_THINK_START,  124901
.equ LFM3_TOK_THINK_END,    124902
.equ LFM3_TOK_USER,         5922
.equ LFM3_TOK_ASSISTANT,    63514
.equ LFM3_TOK_NL,           207

/* LFM3 context extensions (appended after Phase 1 CTX block; used by lfm3_forward.S).
 * Phase 1 Qwen3 CTX_SIZE remains 384. LFM3 uses a larger context; lfm3 init
 * allocates LFM3_CTX_SIZE. Offsets >= 384 are LFM3-only. */
.equ LFM3_CTX_MODEL_BASE,   384         /* pointer to mapped .asmbin base */
.equ LFM3_CTX_MODEL_BYTES,  392
.equ LFM3_CTX_OFF_ROT,      400         /* u64 offset/pointer to rotations */
.equ LFM3_CTX_COS_FULL,     408         /* ptr: FULL rotation cos table */
.equ LFM3_CTX_SIN_FULL,     416
.equ LFM3_CTX_COS_NEAR,     424         /* ptr: NEAR (sliding) rotation cos table */
.equ LFM3_CTX_SIN_NEAR,     432
.equ LFM3_CTX_LAYER_META,   440         /* ptr: per-layer metadata array */
.equ LFM3_CTX_CONV_STATE,   448         /* ptr: conv state ring buffers */
.equ LFM3_CTX_KV_STATE,     456         /* ptr: KV cache base (full+sliding layout decided in M3) */
.equ LFM3_CTX_TOK_CLS,      464         /* ptr: tokenizer class table */
.equ LFM3_CTX_TOK_VT,       472         /* ptr: tokenizer whole-token table */
.equ LFM3_CTX_WORK_A,       480         /* scratch ptr */
.equ LFM3_CTX_WORK_B,       488         /* scratch ptr */
.equ LFM3_CTX_SEQ_POS,      496         /* current sequence position (u64) */
.equ LFM3_CTX_MAX_GEN,      504         /* runtime max generation cap */
.equ LFM3_CTX_ARCH,         512         /* u32 arch id: 0=qwen3, 1=lfm3 */
.equ LFM3_CTX_PAD0,         516
.equ LFM3_CTX_SIZE,         1024        /* BSS allocation for LFM3 context */

.equ ARCH_QWEN3,            0
.equ ARCH_LFM3,             1
.equ ARCH_QWEN35,           2

/* --- Qwen3.5 v3 (.asmbin) additions --- */
/* Header (256 bytes). Base offsets 0..120 match v1/v2/v4. */
.equ V3_HDR_OFF_LAYER_TABLE,    128    /* u64 */
.equ V3_HDR_LAYER_TYPE_MASK,    136    /* u64: bit l set => DeltaNet (type 1) */
.equ V3_HDR_N_LIN_K_HEADS,      144    /* u32 */
.equ V3_HDR_N_LIN_V_HEADS,      148    /* u32 */
.equ V3_HDR_LIN_K_DIM,          152    /* u32 */
.equ V3_HDR_LIN_V_DIM,          156    /* u32 */
.equ V3_HDR_CONV_K,             160    /* u32 */
.equ V3_HDR_ROT_DIM,            164    /* u32 (partial rope dim; 0/full => head_dim) */
.equ V3_HDR_FLAGS2,             168    /* u32 */
.equ V3_HDR_RESERVED172,        172    /* u32 */
.equ V3_HDR_TOK_ENDOFTEXT,      176    /* u32 */
.equ V3_HDR_TOK_IM_START,       180
.equ V3_HDR_TOK_IM_END,         184
.equ V3_HDR_TOK_THINK_START,    188
.equ V3_HDR_TOK_THINK_END,      192
.equ V3_HDR_TOK_USER,           196
.equ V3_HDR_TOK_ASSISTANT,      200
.equ V3_HDR_TOK_NL,             204
.equ V3_HDR_TOK_NL2,            208
.equ V3_HDR_ARGMAX_LIMIT,       212    /* u32: valid token ids < this */
.equ V3_HDR_OFF_SIGNS,          216    /* u64 (TERNARY only) */
.equ V3_HDR_SIZE,               256

/* v3 flags2 bits */
.equ V3_FLAG2_ATTN_OUT_GATE,    1
.equ V3_FLAG2_NORMS_1PW_BAKED,  2
.equ V3_FLAG2_EXT_QUANT,        4
.equ V3_FLAG2_TERNARY,          8

/* v3 descriptor: u32 type, u32 qtypes, u64 slot[16] = 136 bytes */
.equ V3_DESC_TYPE,              0
.equ V3_DESC_QTYPES,            4
.equ V3_DESC_SLOTS,             8
.equ V3_DESC_STRIDE,            136
.equ V3_DESC_NSLOTS,            16

/* v3 layer types */
.equ V3_LAYER_FULL_ATTN,        0
.equ V3_LAYER_LINEAR_ATTN,      1
