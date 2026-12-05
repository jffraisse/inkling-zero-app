#ifndef INK_FORWARD_H
#define INK_FORWARD_H

#include "ink_abi.h"
#include "ink_arena.h"
#include "ink_kv.h"
#include "ink_pack.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_forward_stats {
  int visits_ok;     /* should be 48 */
  int layers_with_sconv;
  int layers_with_sink;
  int layers_with_rel;
  int layers_with_attn; /* QKV+GQA applied */
  int layers_with_ctrl; /* loop controllers applied */
  int moe_layers_run;
  double l2_out;
  int ok;
} ink_forward_stats;

/* Bytes for persistent K/V short-conv state: [layer][pass][k|v][3*KV_DIM]. */
size_t ink_kv_sconv_bytes(void);

/* Persistent post-attn / post-MLP sconv: [layer][pass][attn|mlp][3*HIDDEN]. */
size_t ink_post_sconv_bytes(void);

/* 48 layer visits over a bound SQ-15 pack.
 * MoE + optional QKV/GQA when trunk attn weights present.
 * kv: if non-NULL, append one token per (layer,pass); persists across calls.
 */
int ink_forward_48(const ink_pack *pack, const char *manifest_json, size_t man_n,
                   ink_arena *arena, const float *x_in, float *x_out,
                   ink_forward_stats *st);

/* pos: absolute token index (for relative bias / sink).
 * kv_sconv / post_sconv: optional persistent states, or NULL.
 */
int ink_forward_48_kv(const ink_pack *pack, const char *manifest_json,
                      size_t man_n, ink_arena *arena, ink_kv_store *kv,
                      float *kv_sconv, float *post_sconv, int pos,
                      const float *x_in, float *x_out, ink_forward_stats *st);

/* Embed one token id via trunk Q8_ROW model.llm.embed.weight. */
int ink_embed_token(const ink_pack *pack, const char *manifest_json, size_t man_n,
                    int token_id, float *x_out /* INK_HIDDEN */);

/* Unembed rows via trunk S6_K model.llm.unembed.weight (+ softcap). */
int ink_unembed_logits(const ink_pack *pack, const char *manifest_json,
                       size_t man_n, const float *x, int row0, int n_rows,
                       float *logits_out, float *scratch_row /* INK_HIDDEN */);

#ifdef __cplusplus
}
#endif
#endif
