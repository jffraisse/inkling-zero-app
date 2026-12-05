#ifndef INK_ATTN_H
#define INK_ATTN_H

#include "ink_abi.h"
#include "ink_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { INK_LOCAL_WINDOW = 1024 };

/* Naive f32 attention over KV slot (GQA: 24 Q heads, 8 KV, head_dim=128).
 * q: [n_q * INK_Q_DIM]  (n_q usually 1 for decode)
 * Writes y: [n_q * INK_Q_DIM]
 * window: if >0, only attend last `window` positions (Inkling local=1024).
 */
int ink_attn_gqa(const float *q, int n_q, const ink_kv_slot *slot, int window,
                 float *y);

/* GQA + Inkling relative bias + per-head sink (extra softmax logit).
 * pos: absolute position of current query token.
 * rel_proj: [INK_D_REL, INK_REL_EXTENT] or NULL.
 * r_all: [INK_N_HEAD_Q * INK_D_REL] or NULL.
 * sink: [INK_N_HEAD_Q] or NULL — used as the extra sink logit.
 */
int ink_attn_gqa_ex(const float *q, int n_q, const ink_kv_slot *slot, int window,
                    int pos, const float *rel_proj, const float *r_all,
                    const float *sink, float *y);

#ifdef __cplusplus
}
#endif
#endif
