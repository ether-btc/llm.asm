/* LFM3 v7 (.asmbin) structures for llm.asm ARM64 Phase 1 Linux port.
 * Additive to constants.inc (include constants.inc first).
 * Reference: llm.asm-pi5 d11cc7e (engine/lfm3.s, engine/constants.inc, tools/lfm3_export.py).
 *
 * On-disk layout is v7-compatible (see docs/LFM3_ASMBIN.md).
 * Runtime layout is Linux-port specific and may evolve in M3; keep this file
 * as the single place documenting LFM3 offsets/structs.
 */

/* --- v7 header (128 bytes) --- */
/* Base fields same offsets as v2 (HDR_MAGIC..HDR_FILE_SIZE, HDR_OFF_LM_HEAD). */
.equ LFM3_HDR_MAGIC,            HDR_MAGIC          /* u32 "ASML" */
.equ LFM3_HDR_VERSION,          HDR_VERSION        /* u32 = 7 */
.equ LFM3_HDR_DIM,              HDR_DIM            /* u32 */
.equ LFM3_HDR_HIDDEN_DIM,       HDR_HIDDEN_DIM     /* u32 */
.equ LFM3_HDR_N_LAYERS,         HDR_N_LAYERS       /* u32 */
.equ LFM3_HDR_N_HEADS,          HDR_N_HEADS        /* u32 */
.equ LFM3_HDR_N_KV_HEADS,       HDR_N_KV_HEADS     /* u32 */
.equ LFM3_HDR_HEAD_DIM,         HDR_HEAD_DIM       /* u32 */
.equ LFM3_HDR_VOCAB_SIZE,       HDR_VOCAB_SIZE     /* u32 */
.equ LFM3_HDR_MAX_SEQ,          HDR_MAX_SEQ_LEN    /* u32 positions exported */
.equ LFM3_HDR_RMS_EPS,          HDR_RMS_EPS        /* f32 */
.equ LFM3_HDR_ROPE_THETA,       HDR_ROPE_THETA     /* f32 (full-attention base) */
.equ LFM3_HDR_EOS_1,            HDR_EOS_1          /* u32 */
.equ LFM3_HDR_EOS_2,            HDR_EOS_2          /* u32 */
.equ LFM3_HDR_HT_MASK,          HDR_HT_MASK        /* u32 */
.equ LFM3_HDR_FLAGS,            HDR_FLAGS          /* u32 */
.equ LFM3_HDR_OFF_TOKENIZER,    HDR_OFF_TOKENIZER  /* u64 */
.equ LFM3_HDR_OFF_EMBED,        HDR_OFF_EMBED      /* u64 */
.equ LFM3_HDR_OFF_LAYERS,       HDR_OFF_LAYERS     /* u64 */
.equ LFM3_HDR_OFF_ROT,          HDR_OFF_ROT        /* u64 (v7: rotations; v2 slot was layer_stride) */
.equ LFM3_HDR_OFF_FINAL_NORM,   HDR_OFF_FINAL_NORM /* u64 */
.equ LFM3_HDR_FILE_SIZE,        HDR_FILE_SIZE      /* u64 */
.equ LFM3_HDR_OFF_LM_HEAD,      HDR_OFF_LM_HEAD   /* u64 (0=tied) */
.equ LFM3_HDR_RESERVED120,      120                /* u64 reserved / off_head slot in v15 */

/* --- On-disk layer block (variable size, 64B-aligned start) --- */
/* Common prefix: */
.equ LFM3_L_KIND,               0                  /* u32 KIND_CONV/FULL/NEAR */
.equ LFM3_L_PAD,                4                  /* 60 bytes zero */
.equ LFM3_L_NORMS,              64                 /* 4 x f32[dim]: attn_norm, post_attention_norm, ffn_norm, post_ffw_norm */

/* Conv block (kind==KIND_CONV), after norms: */
.equ LFM3_C_IN_PROJ,            0                  /* (align64) Q4 rows [3*dim, dim] */
  /* then (align64) taps f32[TAPS, dim] stored as taps.T contiguous */
  /* then (align64) out_proj Q4 rows [dim, dim] */

/* Attention block (kind==KIND_FULL/KIND_NEAR), after norms: */
.equ LFM3_A_Q_NORM,             0                  /* f32[head_dim] */
.equ LFM3_A_K_NORM,             128                /* f32[head_dim] (for head_dim=128 => 512B) */
  /* then (align64) Q4 projections: q [dim,dim], k [n_kv*hd,dim], v [n_kv*hd,dim], gate [n_heads,dim] */
  /* then (align64) attn_output Q4 [dim,dim] */

/* FFN tail (both kinds), after kind-specific payload: */
  /* (align64) ffn_gate Q4 [hidden,dim] */
  /* ffn_up Q4 [hidden,dim] */
  /* (align64) ffn_down Q4 [dim,hidden] */

/* --- Runtime per-layer metadata (Linux port, M3-owned) --- */
/* One record per layer, filled during model_init_lfm3 by walking the file.
 * Pointers are absolute addresses into mapped model / arena as appropriate. */
.equ LFM3_LM_KIND,              0                  /* u32 */
.equ LFM3_LM_FLAGS,             4                  /* u32 reserved */
.equ LFM3_LM_NORM0,             8                  /* ptr f32[dim] attn_norm */
.equ LFM3_LM_NORM1,             16                 /* ptr post_attention_norm */
.equ LFM3_LM_NORM2,             24                 /* ptr ffn_norm */
.equ LFM3_LM_NORM3,             32                 /* ptr post_ffw_norm */
.equ LFM3_LM_W0,                40                 /* ptr kind-specific weights start */
.equ LFM3_LM_W1,                48                 /* ptr */
.equ LFM3_LM_W2,                56                 /* ptr */
.equ LFM3_LM_W3,                64                 /* ptr */
.equ LFM3_LM_W4,                72                 /* ptr (attn out_proj / conv out_proj) */
.equ LFM3_LM_FFN_GATE,          80                 /* ptr Q4 */
.equ LFM3_LM_FFN_UP,            88                 /* ptr Q4 */
.equ LFM3_LM_FFN_DOWN,          96                 /* ptr Q4 */
.equ LFM3_LM_NEXT,              104                /* ptr to next layer block (64B-aligned) */
.equ LFM3_LM_CONV_STATE,        112                /* ptr runtime conv state (conv) / gate_proj (attn) */
.equ LFM3_LM_OUT_PROJ,          120                /* ptr out_proj (attn) */
.equ LFM3_LM_K_CACHE,           128                /* ptr K cache base (attn only) */
.equ LFM3_LM_V_CACHE,           136                /* ptr V cache base (attn only) */
.equ LFM3_LM_KV_CAP,            144                /* u64 KV capacity (max positions) for this layer */
.equ LFM3_LM_SIZE,              160

/* --- Tokenizer v6/v7 section header --- */
/* 6*u64 offsets from tokenizer section start: b2t, offsets, bytes, ht, cls, vt */
.equ LFM3_TOKH_B2T,             0
.equ LFM3_TOKH_OFFSETS,         8
.equ LFM3_TOKH_BYTES,           16
.equ LFM3_TOKH_HT,              24
.equ LFM3_TOKH_CLS,             32
.equ LFM3_TOKH_VT,              40
.equ LFM3_TOKH_SIZE,            48

/* Sanity: Q4_0 block is 18 bytes per 32 weights (2B fp16 scale + 16B nibbles).
 * Q6_K block is 210 bytes per 256 weights (used for embeddings in QAD-Q4_0). */
.equ Q4_0_BLOCK_BYTES,          18
.equ Q4_0_BLOCK_WEIGHTS,        32
.equ Q6_K_BLOCK_BYTES,          210
.equ Q6_K_BLOCK_WEIGHTS,        256
