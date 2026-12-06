#include "ink_abi.h"
#include "ink_sk.h"
#include "ink_kv.h"

#include "ink_math.h"
#include <string.h>
#include <stdlib.h>
#ifndef INK_FREESTANDING
#include <omp.h>
#endif

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

void ink_model_init_defaults(ink_model *m) {
  if (!m)
    return;
  memset(m, 0, sizeof(*m));
  m->hidden = INK_HIDDEN;
  m->n_layer = INK_N_LAYER;
  m->n_expert = INK_N_EXPERT;
  m->top_k = INK_TOP_K;
  m->expert_inter = INK_EXPERT_INTER;
  m->loop_passes = INK_LOOP_PASSES;
}

int ink_ctx_init(ink_ctx *c, int n_ctx, void *arena, size_t arena_bytes) {
  if (!c || n_ctx < 1)
    return -1;
  memset(c, 0, sizeof(*c));
  c->n_ctx = n_ctx;
  c->arena = arena;
  c->arena_bytes = arena_bytes;
  return 0;
}

void ink_ctx_reset(ink_ctx *c) {
  if (!c)
    return;
  c->pass = 0;
  c->layer = 0;
  c->n_past = 0;
}

static float silu(float x) { return x / (1.0f + expf(-x)); }

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

static float tanhf_local(float x) {
  float e2;
  if (x > 5.0f)
    return 1.0f;
  if (x < -5.0f)
    return -1.0f;
  e2 = expf(2.0f * x);
  return (e2 - 1.0f) / (e2 + 1.0f);
}

/* Inkling situ: softcap(gate)*sigmoid(gate)*softcap(up). */
static float situ_act(float g, float u, float gate_cap, float up_cap) {
  float gs = gate_cap * tanhf_local(g / gate_cap);
  float us = up_cap * tanhf_local(u / up_cap);
  return gs * sigmoidf(g) * us;
}

void ink_router_topk(const float *router_logits, int n_expert, int top_k,
                     ink_router_out *out) {
  /* Stable partial selection: O(n_expert * top_k), fine for 128×8. */
  float score[INK_N_EXPERT];
  int used[INK_N_EXPERT];
  int i, k;

  if (!router_logits || !out || n_expert < 1 || top_k < 1)
    return;
  if (n_expert > INK_N_EXPERT)
    n_expert = INK_N_EXPERT;
  if (top_k > INK_TOP_K)
    top_k = INK_TOP_K;
  if (top_k > n_expert)
    top_k = n_expert;

  memcpy(score, router_logits, (size_t)n_expert * sizeof(float));
  memset(used, 0, (size_t)n_expert * sizeof(int));
  memset(out, 0, sizeof(*out));

  for (k = 0; k < top_k; k++) {
    int best = -1;
    float best_v = -INFINITY;
    for (i = 0; i < n_expert; i++) {
      if (used[i])
        continue;
      if (score[i] > best_v) {
        best_v = score[i];
        best = i;
      }
    }
    out->idx[k] = best;
    out->weight[k] = best_v; /* logits; softmax below */
    used[best] = 1;
  }

  /* Softmax over selected logits, then × top_k (Inkling card). */
  {
    float m = out->weight[0];
    float sum = 0.0f;
    for (k = 1; k < top_k; k++)
      if (out->weight[k] > m)
        m = out->weight[k];
    for (k = 0; k < top_k; k++) {
      out->weight[k] = expf(out->weight[k] - m);
      sum += out->weight[k];
    }
    if (sum < 1e-20f)
      sum = 1e-20f;
    for (k = 0; k < top_k; k++)
      out->weight[k] = (out->weight[k] / sum) * (float)top_k;
  }
}

void ink_expert_swiglu(const float *x, int hidden, int inter,
                       const float *gate_up, const float *down, float scale,
                       float *y_accum) {
  /* Legacy SwiGLU (fixture / MVP). Prefer ink_expert_situ for SQ-15. */
  float mid[INK_EXPERT_INTER];
  int i, j;

  if (!x || !gate_up || !down || !y_accum || hidden < 1 || inter < 1)
    return;
  if (inter > INK_EXPERT_INTER)
    inter = INK_EXPERT_INTER;

  for (i = 0; i < inter; i++) {
    float g = 0.0f, u = 0.0f;
    const float *grow = gate_up + (size_t)i * (size_t)hidden;
    const float *urow = gate_up + (size_t)(i + inter) * (size_t)hidden;
    for (j = 0; j < hidden; j++) {
      g += grow[j] * x[j];
      u += urow[j] * x[j];
    }
    mid[i] = silu(g) * u;
  }

  for (i = 0; i < hidden; i++) {
    float acc = 0.0f;
    const float *drow = down + (size_t)i * (size_t)inter;
    for (j = 0; j < inter; j++)
      acc += drow[j] * mid[j];
    y_accum[i] += scale * acc;
  }
}

void ink_expert_situ(const float *x, int hidden, int inter,
                     const float *gate_up, const float *down, float scale,
                     float gate_cap, float up_cap, float *y_accum) {
  float mid[INK_EXPERT_INTER];
  int i;
  if (!x || !gate_up || !down || !y_accum || hidden < 1 || inter < 1)
    return;
  if (inter > INK_EXPERT_INTER)
    inter = INK_EXPERT_INTER;
  if (gate_cap < 1e-3f)
    gate_cap = 4.0f;
  if (up_cap < 1e-3f)
    up_cap = 25.0f;

#ifndef INK_FREESTANDING
#pragma omp parallel for schedule(static)
#endif
  for (i = 0; i < inter; i++) {
    const float *grow = gate_up + (size_t)i * (size_t)hidden;
    const float *urow = gate_up + (size_t)(i + inter) * (size_t)hidden;
    float g = ink_dot_f32(grow, x, (size_t)hidden);
    float u = ink_dot_f32(urow, x, (size_t)hidden);
    mid[i] = situ_act(g, u, gate_cap, up_cap);
  }

#ifndef INK_FREESTANDING
  if (getenv("INK_MOE_MID_FWHT")) {
    float mh[INK_EXPERT_INTER];
    /* FWHT on mid in 64-blocks; pad rem with 0. */
    {
      int n = (inter / 64) * 64;
      float z[64];
      int k;
      if (n > 0)
        ink_fwht64_f32(mid, mh, (size_t)n);
      for (k = n; k < inter; k++)
        mh[k] = mid[k];
      if (inter > n) {
        /* leave rem untransformed (inter=1152=18*64 exact) */
        (void)z;
      }
    }
#ifndef INK_FREESTANDING
#pragma omp parallel for schedule(static)
#endif
    for (i = 0; i < hidden; i++) {
      const float *drow = down + (size_t)i * (size_t)inter;
      y_accum[i] += scale * ink_dot_f32(drow, mh, (size_t)inter);
    }
  } else
#endif
#ifndef INK_FREESTANDING
#pragma omp parallel for schedule(static)
#endif
  for (i = 0; i < hidden; i++) {
    const float *drow = down + (size_t)i * (size_t)inter;
    y_accum[i] += scale * ink_dot_f32(drow, mid, (size_t)inter);
  }
}

void ink_router_topk_sigmoid_ex(const float *router_logits,
                                const float *sel_bias, int n_expert, int top_k,
                                float route_scale, ink_router_out *out) {
  float prob[INK_N_EXPERT];
  int used[INK_N_EXPERT];
  int i, k;
  float sum = 0.0f;

  if (!router_logits || !out || n_expert < 1 || top_k < 1)
    return;
  if (n_expert > INK_N_EXPERT)
    n_expert = INK_N_EXPERT;
  if (top_k > INK_TOP_K)
    top_k = INK_TOP_K;
  if (top_k > n_expert)
    top_k = n_expert;
  if (route_scale <= 0.0f)
    route_scale = (float)top_k;

  for (i = 0; i < n_expert; i++)
    prob[i] = sigmoidf(router_logits[i]);
  memset(used, 0, (size_t)n_expert * sizeof(int));
  memset(out, 0, sizeof(*out));

  for (k = 0; k < top_k; k++) {
    int best = -1;
    float best_v = -INFINITY;
    for (i = 0; i < n_expert; i++) {
      float score;
      if (used[i])
        continue;
      /* Selection uses p (+ optional exp_probs_b); weights stay bare p. */
      score = prob[i] + (sel_bias ? sel_bias[i] : 0.0f);
      if (score > best_v) {
        best_v = score;
        best = i;
      }
    }
    out->idx[k] = best;
    out->weight[k] = prob[best];
    used[best] = 1;
  }
  for (k = 0; k < top_k; k++)
    sum += out->weight[k];
  if (sum < 1e-20f)
    sum = 1e-20f;
  for (k = 0; k < top_k; k++)
    out->weight[k] = (out->weight[k] / sum) * route_scale;
}

void ink_router_topk_sigmoid(const float *router_logits, int n_expert, int top_k,
                             float route_scale, ink_router_out *out) {
  ink_router_topk_sigmoid_ex(router_logits, NULL, n_expert, top_k, route_scale,
                             out);
}

void ink_expert_batch(const float *x, const ink_model *m,
                      const ink_router_out *route,
                      const ink_expert_view *experts, float *y_out) {
  int k;
  int hidden, inter, top_k;

  if (!x || !m || !route || !experts || !y_out)
    return;
  hidden = m->hidden;
  inter = m->expert_inter;
  top_k = m->top_k;
  memset(y_out, 0, (size_t)hidden * sizeof(float));

  for (k = 0; k < top_k; k++) {
    const ink_expert_view *ev = &experts[k];
    if (!ev->gate_up || !ev->down)
      continue;
    /* tier is recorded for future faulting; spike treats all as RAM. */
    (void)ev->tier;
    ink_expert_swiglu(x, hidden, inter, ev->gate_up, ev->down, route->weight[k],
                      y_out);
  }
}

int ink_loop_pass(const ink_model *m, ink_ctx *c, int pass, const float *x_in,
                  float *x_out) {
  (void)m;
  if (!c || !x_in || !x_out || pass < 0 || pass >= INK_LOOP_PASSES)
    return -1;
  c->pass = pass;
  /* Stub: identity until attn/MoE layers are wired per layer. */
  memcpy(x_out, x_in, (size_t)INK_HIDDEN * sizeof(float));
  return 0;
}

int ink_kv_append(ink_ctx *c, int layer, int pass, const float *k,
                  const float *v, int n_tok) {
  int rc;
  if (!c || layer < 0 || layer >= INK_N_LAYER || pass < 0 ||
      pass >= INK_LOOP_PASSES || n_tok < 0)
    return -1;
  if (c->kv) {
    rc = ink_kv_append_slot((ink_kv_store *)c->kv, layer, pass, k, v, n_tok);
    if (rc != 0)
      return rc;
  } else if (c->n_past + n_tok > c->n_ctx) {
    return -2;
  }
  /* Timeline cursor: bump once per append call (caller appends per layer). */
  return 0;
}

int ink_draft_propose(const ink_model *m, ink_ctx *c, int max_draft,
                      int *draft_ids, int *n_draft) {
  int i, n;
  if (!m || !c || !draft_ids || !n_draft || max_draft < 1)
    return -1;
  /* Interface réelle : propose jusqu'à 4 tokens « speculative » déterministes
   * (placeholder DFlash) à partir du curseur n_past — verify accepte le préfixe. */
  n = max_draft > 4 ? 4 : max_draft;
  for (i = 0; i < n; i++)
    draft_ids[i] = (c->n_past * 131 + i * 17 + 3) & 0xffff;
  *n_draft = n;
  return 0;
}

int ink_draft_verify(const ink_model *m, ink_ctx *c, const int *draft_ids,
                     int n_draft, int *n_accepted) {
  int i, acc = 0;
  int expect[8];
  int nprop = 0;
  if (!m || !c || !draft_ids || !n_accepted || n_draft < 0)
    return -1;
  if (ink_draft_propose(m, c, n_draft > 8 ? 8 : n_draft, expect, &nprop) != 0)
    return -2;
  for (i = 0; i < n_draft && i < nprop; i++) {
    if (draft_ids[i] != expect[i])
      break;
    acc++;
  }
  *n_accepted = acc;
  return 0;
}

int ink_forward_step(const ink_model *m, ink_ctx *c, const float *x_in,
                     float *x_out) {
  /* Spike path: one synthetic MoE layer using caller-provided nothing —
   * real wiring lives in tests/spike_moe.c. Keep ABI symbol for link. */
  if (!m || !c || !x_in || !x_out)
    return -1;
  memcpy(x_out, x_in, (size_t)m->hidden * sizeof(float));
  return 0;
}
