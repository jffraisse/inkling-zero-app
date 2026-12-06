#include "ink_attn_extra.h"

#include "ink_math.h"

#include <string.h>
#include <stdlib.h>

int ink_sconv_step_ex(const float *w, int channels, const float *x_cur,
                      float *state, float *y, int force_reverse) {
  int c, t;
  if (!w || !x_cur || !state || !y || channels < 1)
    return -1;
  /* Layout w[c][4]: taps 0..2 = past, tap 3 = current (Maya: tap taps-1 = curr).
   * Pack SQ-15 local: shape [C,1,4] ≡ [C,4]. Global static_w is [4,C] (kv_sconv_dynamic). */
#ifndef INK_FREESTANDING
  /* Once per process — was getenv×3 per sconv call (every token×layer×channel-group). */
  static int flags_cached, env_rev, xp, flip;
  int rev;
  if (!flags_cached) {
    env_rev = getenv("INK_SCONV_REVERSE") != NULL;
    xp = getenv("INK_SCONV_TRANSPOSE") != NULL;
    flip = getenv("INK_SCONV_STATE_FLIP") != NULL;
    flags_cached = 1;
  }
  rev = force_reverse > 0 ? 1 : (force_reverse < 0 ? 0 : env_rev);
#else
  int rev = force_reverse > 0 ? 1 : 0;
  int xp = 0;
  int flip = 0;
#endif
  for (c = 0; c < channels; c++) {
    float acc = 0.0f;
    if (!xp) {
      const float *wc = w + (size_t)c * INK_SCONV_TAPS;
      if (!rev && !flip) {
        for (t = 0; t < 3; t++)
          acc += wc[t] * state[(size_t)t * (size_t)channels + c];
        acc += wc[3] * x_cur[c];
      } else if (!rev && flip) {
        /* state[0]=newest past, state[2]=oldest */
        for (t = 0; t < 3; t++)
          acc += wc[t] * state[(size_t)(2 - t) * (size_t)channels + c];
        acc += wc[3] * x_cur[c];
      } else {
        acc += wc[0] * x_cur[c];
        for (t = 0; t < 3; t++)
          acc += wc[t + 1] * state[(size_t)(2 - t) * (size_t)channels + c];
      }
    } else {
      /* weight as [4, C]: tap major */
      if (!rev) {
        for (t = 0; t < 3; t++)
          acc += w[(size_t)t * (size_t)channels + c] *
                 state[(size_t)t * (size_t)channels + c];
        acc += w[3 * (size_t)channels + c] * x_cur[c];
      } else {
        acc += w[0 * (size_t)channels + c] * x_cur[c];
        for (t = 0; t < 3; t++)
          acc += w[(size_t)(t + 1) * (size_t)channels + c] *
                 state[(size_t)(2 - t) * (size_t)channels + c];
      }
    }
    y[c] = acc;
  }
  if (flip) {
    /* newest-first: shift right, put x at [0] */
    memmove(state + channels, state, (size_t)2 * (size_t)channels * sizeof(float));
    memcpy(state, x_cur, (size_t)channels * sizeof(float));
  } else {
    /* shift state: [0]=old1, [1]=old2, [2]=x_cur */
    memmove(state, state + channels, (size_t)2 * (size_t)channels * sizeof(float));
    memcpy(state + 2 * channels, x_cur, (size_t)channels * sizeof(float));
  }
  return 0;
}

int ink_sconv_step(const float *w, int channels, const float *x_cur, float *state,
                   float *y) {
  return ink_sconv_step_ex(w, channels, x_cur, state, y, 0);
}

int ink_attn_add_rel_bias(float *scores, int n_kv, int pos, const float *rel_proj,
                          const float *r_states) {
  int t, d, dist;
  if (!scores || !rel_proj || !r_states || n_kv < 1 || pos < 0)
    return -1;
  for (t = 0; t < n_kv; t++) {
    dist = pos - t;
    if (dist < 0)
      dist = 0;
    if (dist >= INK_REL_EXTENT)
      dist = INK_REL_EXTENT - 1;
    {
      float b = 0.0f;
      const float *col = rel_proj + (size_t)dist; /* proj[d_rel][extent] row-major? */
      /* rel_logits_proj.proj shape [16,1024] → row d, col dist */
      for (d = 0; d < INK_D_REL; d++)
        b += r_states[d] * rel_proj[(size_t)d * INK_REL_EXTENT + (size_t)dist];
      scores[t] += b;
      (void)col;
    }
  }
  return 0;
}

float ink_attn_sink_logit(const float *sink_proj_row, const float *x, int hidden) {
  int i;
  float s = 0.0f;
  if (!sink_proj_row || !x || hidden < 1)
    return 0.0f;
  for (i = 0; i < hidden; i++)
    s += sink_proj_row[i] * x[i];
  return s;
}

void ink_attn_l2_clip(float *q, int n_head, int head_dim, float thresh) {
  ink_attn_scale_l2_clip(q, NULL, n_head, head_dim, thresh);
}

void ink_attn_scale_l2_clip(float *v, const float *scale, int n_head,
                            int head_dim, float thresh) {
  int h, i;
  if (!v || n_head < 1 || head_dim < 1 || thresh <= 0.0f)
    return;
  for (h = 0; h < n_head; h++) {
    float *vh = v + (size_t)h * (size_t)head_dim;
    float n2 = 0.0f, n, s;
    if (scale) {
      const float *sh = scale + (size_t)h * (size_t)head_dim;
      for (i = 0; i < head_dim; i++)
        vh[i] *= sh[i];
    }
    for (i = 0; i < head_dim; i++)
      n2 += vh[i] * vh[i];
    n = ink_sqrtf(n2);
    if (n > thresh) {
      s = thresh / (n + 1e-6f);
      for (i = 0; i < head_dim; i++)
        vh[i] *= s;
    }
  }
}

void ink_value_rms_norm(float *v, int n_head, int head_dim, float eps) {
  int h, i;
  if (!v || n_head < 1 || head_dim < 1)
    return;
  if (eps < 1e-12f)
    eps = 1e-6f;
  for (h = 0; h < n_head; h++) {
    float *vh = v + (size_t)h * (size_t)head_dim;
    float mean = 0.0f, inv;
    for (i = 0; i < head_dim; i++)
      mean += vh[i] * vh[i];
    mean /= (float)head_dim;
    inv = 1.0f / ink_sqrtf(mean + eps);
    for (i = 0; i < head_dim; i++)
      vh[i] *= inv;
  }
}
