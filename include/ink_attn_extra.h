#ifndef INK_ATTN_EXTRA_H
#define INK_ATTN_EXTRA_H

#include "ink_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { INK_SCONV_TAPS = 4, INK_D_REL = 16, INK_REL_EXTENT = 1024 };

/* 4-tap causal short conv: w[C,1,4] or w[C,4], state holds last 3 vectors.
 * x_cur[C], y[C]; state is [3*C] (oldest..newest-1). Updates state in place.
 * force_reverse > 0 overrides env to read tap0=current (HF order).
 */
int ink_sconv_step_ex(const float *w, int channels, const float *x_cur,
                      float *state, float *y, int force_reverse);

int ink_sconv_step(const float *w, int channels, const float *x_cur, float *state,
                   float *y);

/* Add relative bias into scores[n_kv] for one head.
 * rel_proj: [d_rel, rel_extent]=[16,1024]; r_states: [d_rel] for this head.
 * pos = current absolute position; attends keys at positions [0, n_kv).
 */
int ink_attn_add_rel_bias(float *scores, int n_kv, int pos,
                          const float *rel_proj, const float *r_states);

/* Add sink logit (one float per head) to attention as an extra score before
 * softmax — caller appends sink as scores[n_kv] then softaxes n_kv+1, drops.
 * Here we just compute sink = dot(sink_proj_row, x) for convenience.
 */
float ink_attn_sink_logit(const float *sink_proj_row, const float *x, int hidden);

/* Apply per-head L2 clip: q[h*hd + :] *= min(1, thresh / ||q_h||). */
void ink_attn_l2_clip(float *q, int n_head, int head_dim, float thresh);

/* Optional per-dim scale then L2 clip (Inkling q_l2_clip / rel_l2_clip). */
void ink_attn_scale_l2_clip(float *v, const float *scale, int n_head,
                            int head_dim, float thresh);

/* Per-head RMSNorm without gamma (value norm). */
void ink_value_rms_norm(float *v, int n_head, int head_dim, float eps);

#ifdef __cplusplus
}
#endif
#endif
