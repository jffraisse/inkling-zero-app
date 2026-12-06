#include "ink_attn.h"

#include "ink_attn_extra.h"
#include "ink_math.h"
#include <string.h>
#include <stdlib.h>
#ifndef INK_FREESTANDING
#include <stdio.h>
#endif

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

int ink_attn_gqa(const float *q, int n_q, const ink_kv_slot *slot, int window,
                 float *y) {
  return ink_attn_gqa_ex(q, n_q, slot, window, /*pos=*/0, NULL, NULL, NULL, y);
}

int ink_attn_gqa_ex(const float *q, int n_q, const ink_kv_slot *slot, int window,
                    int pos, const float *rel_proj, const float *r_all,
                    const float *sink, float *y) {
  int iq, h, t, d;
  int t0, t1;
  float scale;

  if (!q || !slot || !y || n_q < 1 || slot->n < 1)
    return -1;

  scale = 1.0f / ink_sqrtf((float)INK_HEAD_DIM);
#ifndef INK_FREESTANDING
  /* Ablation: INK_ATTN_SCALE=inv_sqrt|inv_d|float — HF uses 1/d after q/k RMS;
   * SQ-15 pack/flint use 1/√d. Do not land inv_d without Strata match. */
  {
    static int scale_cached;
    static float scale_override;
    if (!scale_cached) {
      const char *as = getenv("INK_ATTN_SCALE");
      scale_override = 0.0f;
      if (as && as[0]) {
        if (!strcmp(as, "inv_d") || !strcmp(as, "1/d") || !strcmp(as, "hf"))
          scale_override = 1.0f / (float)INK_HEAD_DIM;
        else if (!strcmp(as, "inv_sqrt") || !strcmp(as, "1/sqrt"))
          scale_override = 1.0f / ink_sqrtf((float)INK_HEAD_DIM);
        else
          scale_override = (float)atof(as);
      }
      scale_cached = 1;
    }
    if (scale_override > 0.0f)
      scale = scale_override;
  }
#endif
  t1 = slot->n;
  t0 = 0;
  if (window > 0 && t1 > window)
    t0 = t1 - window;

  memset(y, 0, (size_t)n_q * (size_t)INK_Q_DIM * sizeof(float));

  for (iq = 0; iq < n_q; iq++) {
    const float *q_tok = q + (size_t)iq * INK_Q_DIM;
    float *y_tok = y + (size_t)iq * INK_Q_DIM;
    int q_pos = pos + iq;

#ifndef INK_FREESTANDING
    /* Host ablation flags — once per process (was: every query token). */
    static int flags_cached, gqa_inter, sink_sub, rel_xp;
    if (!flags_cached) {
      gqa_inter = getenv("INK_GQA_INTERLEAVED") != NULL;
      /* Quartz/llama: score = qk+rel - sink_logit, extra softmax logit = 0.
       * Default: equivalent form score=qk+rel, extra=sink. */
      sink_sub = getenv("INK_SINK_SUB") != NULL;
      /* SQ-15 pack rel_logits_proj.proj is [16,1024]=[d_rel,extent] — default OK.
       * INK_REL_TRANSPOSE = [extent,d_rel] (GGUF orientation). */
      rel_xp = getenv("INK_REL_TRANSPOSE") != NULL;
      flags_cached = 1;
    }
#else
    int gqa_inter = 0;
    int sink_sub = 0;
    int rel_xp = 0;
#endif
    for (h = 0; h < INK_N_HEAD_Q; h++) {
      /* GQA: contiguous Q heads share a KV head (not interleaved %). */
      int kv_h = gqa_inter ? (h % INK_N_HEAD_KV)
                           : (h / (INK_N_HEAD_Q / INK_N_HEAD_KV));
      const float *qh = q_tok + (size_t)h * INK_HEAD_DIM;
      float scores[4097]; /* n_att + optional sink */
      float max_s, sum;
      int n_att = t1 - t0;
      int n_soft;
      float *oh = y_tok + (size_t)h * INK_HEAD_DIM;
      const float *rh =
          r_all ? (r_all + (size_t)h * (size_t)INK_D_REL) : NULL;

      if (n_att > 4096)
        return -2;

      max_s = -INFINITY;
      for (t = t0; t < t1; t++) {
        const float *kh =
            slot->k + (size_t)t * INK_KV_DIM + (size_t)kv_h * INK_HEAD_DIM;
        float s = 0.0f;
        int dist;
        for (d = 0; d < INK_HEAD_DIM; d++)
          s += qh[d] * kh[d];
        s *= scale;
        if (rel_proj && rh) {
          dist = q_pos - t;
          if (dist >= 0 && dist < INK_REL_EXTENT) {
            float b = 0.0f;
            for (d = 0; d < INK_D_REL; d++)
              b += rh[d] *
                   (rel_xp ? rel_proj[(size_t)dist * INK_D_REL + (size_t)d]
                           : rel_proj[(size_t)d * INK_REL_EXTENT + (size_t)dist]);
            s += b;
          }
        }
        if (sink_sub && sink)
          s -= sink[h];
        scores[t - t0] = s;
        if (s > max_s)
          max_s = s;
      }

      n_soft = n_att;
      if (sink) {
        scores[n_att] = sink_sub ? 0.0f : sink[h];
        if (scores[n_att] > max_s)
          max_s = scores[n_att];
        n_soft = n_att + 1;
      }

      sum = 0.0f;
      for (t = 0; t < n_soft; t++) {
        scores[t] = ink_expf(scores[t] - max_s);
        sum += scores[t];
      }
      if (sum < 1e-20f)
        sum = 1e-20f;

#ifndef INK_FREESTANDING
      /* INK_DUMP_SINK_MASS=<pos> : mean sink softmax mass over Q-heads at that pos.
       * INK_DUMP_SINK_HEADS=1 : also print per-head masses (compare Strata probe). */
      if (sink && n_soft > n_att) {
        const char *dsm = getenv("INK_DUMP_SINK_MASS");
        if (dsm && dsm[0] && atoi(dsm) == q_pos) {
          static double mass_sum;
          static int mass_n, calls;
          static float head_m[64];
          float sm = scores[n_att] / sum;
          if (h < 64)
            head_m[h] = sm;
          mass_sum += (double)sm;
          mass_n++;
          if (h == INK_N_HEAD_Q - 1) {
            calls++;
            fprintf(stderr,
                    "sink_mass pos=%d call=%d mean_heads=%.4f n_att=%d\n",
                    q_pos, calls, mass_sum / (double)mass_n, n_att);
            if (getenv("INK_DUMP_SINK_HEADS")) {
              int hh;
              fprintf(stderr, "sink_heads call=%d", calls);
              for (hh = 0; hh < INK_N_HEAD_Q; hh++)
                fprintf(stderr, " %.4f", head_m[hh]);
              fprintf(stderr, "\n");
            }
            mass_sum = 0.0;
            mass_n = 0;
          }
        }
      }
#endif

      for (d = 0; d < INK_HEAD_DIM; d++)
        oh[d] = 0.0f;
      for (t = 0; t < n_att; t++) {
        float w = scores[t] / sum;
        const float *vh = slot->v + (size_t)(t0 + t) * INK_KV_DIM +
                          (size_t)kv_h * INK_HEAD_DIM;
        for (d = 0; d < INK_HEAD_DIM; d++)
          oh[d] += w * vh[d];
      }
      /* sink contributes zero value — mass only. */
    }
  }
  return 0;
}
