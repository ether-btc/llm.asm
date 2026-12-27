/* Qwen3.5 v3 (.asmbin) structures for llm.asm ARM64 Linux port.
 * Include constants.inc first. v3 spec: scripts/ASMBIN_V3.md.
 */

/* Runtime per-layer metadata (filled by qwen35_model_init). */
.equ Q35_LM_TYPE,           0   /* u32: 0 full attn, 1 delta net */
.equ Q35_LM_QTYPES,         4   /* u32 */
.equ Q35_LM_SLOTS,          8   /* 16 x u64 absolute file offsets */
.equ Q35_LM_KV_BASE,        136 /* ptr: full-attn KV base (or 0) */
.equ Q35_LM_STATE_BASE,     144 /* ptr: delta-net S+conv state (or 0) */
.equ Q35_LM_SIZE,           160

/* Qwen3.5 context extension (lives in g_ctx BSS, after shared CTX fields). */
.equ Q35_CTX_LAYER_META,    512 /* ptr to per-layer meta array */
.equ Q35_CTX_LAYER_MASK,    520 /* u64 layer_type_mask */
.equ Q35_CTX_OFF_LAYER_TBL, 528 /* u64 */
.equ Q35_CTX_N_LIN_K,       536 /* u32 */
.equ Q35_CTX_N_LIN_V,       540 /* u32 */
.equ Q35_CTX_LIN_K_DIM,     544 /* u32 */
.equ Q35_CTX_LIN_V_DIM,     548 /* u32 */
.equ Q35_CTX_CONV_K,        552 /* u32 */
.equ Q35_CTX_ROT_DIM,       556 /* u32 */
.equ Q35_CTX_FLAGS2,        560 /* u32 */
.equ Q35_CTX_ARGMAX_LIMIT,  564 /* u32 */
.equ Q35_CTX_TOK_EOT,       568 /* u32 */
.equ Q35_CTX_TOK_IM_START,  572 /* u32 */
.equ Q35_CTX_TOK_IM_END,    576 /* u32 */
.equ Q35_CTX_TOK_THINK_S,   580 /* u32 */
.equ Q35_CTX_TOK_THINK_E,   584 /* u32 */
.equ Q35_CTX_BUF_X,         592 /* ptr f32[dim] */
.equ Q35_CTX_BUF_XN,        600 /* ptr f32[dim] */
.equ Q35_CTX_BUF_Q,         608 /* ptr */
.equ Q35_CTX_BUF_K,         616 /* ptr */
.equ Q35_CTX_BUF_V,         624 /* ptr */
.equ Q35_CTX_BUF_GATE,      632 /* ptr */
.equ Q35_CTX_BUF_ATT,       640 /* ptr */
.equ Q35_CTX_BUF_UP,        648 /* ptr */
.equ Q35_CTX_BUF_TMP,       656 /* ptr */
.equ Q35_CTX_WORK_A,        664 /* ptr q8 scratch */
.equ Q35_CTX_WORK_B,        672 /* ptr q8 scratch */
.equ Q35_CTX_BUF_MIXED,     680 /* ptr delta qkv mixed [conv_channels] */
.equ Q35_CTX_BUF_Z,         688 /* ptr delta z [n_lv*lv_dim] */
.equ Q35_CTX_BUF_A,         696 /* ptr delta a [n_lv] */
.equ Q35_CTX_BUF_B,         704 /* ptr delta b [n_lv] */
.equ Q35_CTX_BUF_COS,       712 /* ptr rope cos [rot_dim/2] */
.equ Q35_CTX_BUF_SIN,       720 /* ptr rope sin [rot_dim/2] */
.equ Q35_CTX_BUF_INV_FREQ,  728 /* ptr rope inv_freq [rot_dim/2] */
.equ Q35_CTX_Q_DIM,         736 /* u32 */
.equ Q35_CTX_KV_DIM,        740 /* u32 */
.equ Q35_CTX_CONV_CH,       744 /* u32 conv_channels */
.equ Q35_CTX_Z_DIM,         748 /* u32 */
.equ Q35_CTX_SIZE,          1024
