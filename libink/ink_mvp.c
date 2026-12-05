#include "ink_mvp.h"
#include "ink_attn.h"

#include <stdlib.h>
#include <string.h>

static void fill01(float *p, size_t n, unsigned *rng) {
  size_t i;
  for (i = 0; i < n; i++) {
    *rng = *rng * 1664525u + 1013904223u;
    p[i] = ((*rng >> 8) / 16777216.0f) * 0.04f - 0.02f;
  }
}

static void gemm_y_eq_W_x(const float *W, const float *x, int rows, int cols,
                          float *y) {
  int i, j;
  for (i = 0; i < rows; i++) {
    float a = 0.0f;
    const float *row = W + (size_t)i * (size_t)cols;
    for (j = 0; j < cols; j++)
      a += row[j] * x[j];
    y[i] = a;
  }
}

static int layer_slot(int physical) {
  if (physical < INK_PRELUDE_END)
    return 0;
  if (physical < INK_CORE_END)
    return 1;
  return 2;
}

static int visit(ink_mvp *m, int physical, int pass, float *x) {
  int slot = layer_slot(physical);
  float q[INK_Q_DIM];
  float k[INK_KV_DIM];
  float v[INK_KV_DIM];
  float attn_y[INK_Q_DIM];
  float attn_h[INK_HIDDEN];
  float moe_y[INK_HIDDEN];
  float logits[INK_N_EXPERT];
  ink_router_out route;
  ink_expert_view views[INK_TOP_K];
  ink_kv_slot *ks;
  int e, i, rc;

  m->ctx.layer = physical;
  m->ctx.pass = pass;

  gemm_y_eq_W_x(m->wq[slot], x, INK_Q_DIM, INK_HIDDEN, q);
  gemm_y_eq_W_x(m->wk[slot], x, INK_KV_DIM, INK_HIDDEN, k);
  gemm_y_eq_W_x(m->wv[slot], x, INK_KV_DIM, INK_HIDDEN, v);

  rc = ink_kv_append_slot(&m->kv, physical, pass, k, v, 1);
  if (rc != 0)
    return rc;
  ks = ink_kv_get(&m->kv, physical, pass);
  rc = ink_attn_gqa(q, 1, ks, INK_LOCAL_WINDOW, attn_y);
  if (rc != 0)
    return rc;

  gemm_y_eq_W_x(m->wo[slot], attn_y, INK_HIDDEN, INK_Q_DIM, attn_h);
  for (i = 0; i < INK_HIDDEN; i++)
    x[i] += attn_h[i];

  gemm_y_eq_W_x(m->router[slot], x, INK_N_EXPERT, INK_HIDDEN, logits);
  ink_router_topk(logits, INK_N_EXPERT, INK_TOP_K, &route);
  for (e = 0; e < INK_TOP_K; e++) {
    int bank = route.idx[e] % INK_MVP_EXPERT_BANK;
    views[e].gate_up = m->gate_up[bank];
    views[e].down = m->down[bank];
    views[e].tier = INK_TIER_RAM;
  }
  ink_expert_batch(x, &m->model, &route, views, moe_y);
  for (i = 0; i < INK_HIDDEN; i++)
    x[i] += moe_y[i];
  return 0;
}

int ink_mvp_init(ink_mvp *m, int n_ctx) {
  unsigned rng = 0xC0FFEEu;
  size_t kv_need, gu_n, dn_n;
  int i;

  if (!m || n_ctx < 1)
    return -1;
  memset(m, 0, sizeof(*m));
  ink_model_init_defaults(&m->model);

  kv_need = ink_kv_bytes(n_ctx);
  m->arena = malloc(kv_need);
  if (!m->arena)
    return -2;
  m->arena_bytes = kv_need;
  if (ink_kv_init(&m->kv, n_ctx, m->arena, kv_need) != 0)
    return -3;
  ink_ctx_init(&m->ctx, n_ctx, m->arena, kv_need);
  m->ctx.kv = &m->kv;

  gu_n = (size_t)(2 * INK_EXPERT_INTER) * (size_t)INK_HIDDEN;
  dn_n = (size_t)INK_HIDDEN * (size_t)INK_EXPERT_INTER;

  for (i = 0; i < INK_MVP_N_LAYER_IDS; i++) {
    m->wq[i] = calloc((size_t)INK_Q_DIM * INK_HIDDEN, sizeof(float));
    m->wk[i] = calloc((size_t)INK_KV_DIM * INK_HIDDEN, sizeof(float));
    m->wv[i] = calloc((size_t)INK_KV_DIM * INK_HIDDEN, sizeof(float));
    m->wo[i] = calloc((size_t)INK_HIDDEN * INK_Q_DIM, sizeof(float));
    m->router[i] = calloc((size_t)INK_N_EXPERT * INK_HIDDEN, sizeof(float));
    if (!m->wq[i] || !m->wk[i] || !m->wv[i] || !m->wo[i] || !m->router[i])
      return -4;
    fill01(m->wq[i], (size_t)INK_Q_DIM * INK_HIDDEN, &rng);
    fill01(m->wk[i], (size_t)INK_KV_DIM * INK_HIDDEN, &rng);
    fill01(m->wv[i], (size_t)INK_KV_DIM * INK_HIDDEN, &rng);
    fill01(m->wo[i], (size_t)INK_HIDDEN * INK_Q_DIM, &rng);
    fill01(m->router[i], (size_t)INK_N_EXPERT * INK_HIDDEN, &rng);
  }
  for (i = 0; i < INK_MVP_EXPERT_BANK; i++) {
    m->gate_up[i] = calloc(gu_n, sizeof(float));
    m->down[i] = calloc(dn_n, sizeof(float));
    if (!m->gate_up[i] || !m->down[i])
      return -5;
    fill01(m->gate_up[i], gu_n, &rng);
    fill01(m->down[i], dn_n, &rng);
  }
  m->ready = 1;
  return 0;
}

void ink_mvp_free(ink_mvp *m) {
  int i;
  if (!m)
    return;
  for (i = 0; i < INK_MVP_N_LAYER_IDS; i++) {
    free(m->wq[i]);
    free(m->wk[i]);
    free(m->wv[i]);
    free(m->wo[i]);
    free(m->router[i]);
  }
  for (i = 0; i < INK_MVP_EXPERT_BANK; i++) {
    free(m->gate_up[i]);
    free(m->down[i]);
  }
  free(m->arena);
  memset(m, 0, sizeof(*m));
}

int ink_mvp_forward_token(ink_mvp *m, const float *x_in, float *x_out) {
  float x[INK_HIDDEN];
  int pass, rc;

  if (!m || !m->ready || !x_in || !x_out)
    return -1;
  memcpy(x, x_in, sizeof(x));

  /* Prelude layer 0, pass 0 */
  rc = visit(m, 0, 0, x);
  if (rc)
    return rc;

  /* Core layer 6 × LOOP_PASSES (shared weights, isolated KV per pass) */
  for (pass = 0; pass < INK_LOOP_PASSES; pass++) {
    rc = visit(m, 6, pass, x);
    if (rc)
      return rc;
  }

  /* Coda layer 18 */
  rc = visit(m, 18, 0, x);
  if (rc)
    return rc;

  memcpy(x_out, x, sizeof(x));
  m->ctx.n_past += 1;
  return 0;
}
