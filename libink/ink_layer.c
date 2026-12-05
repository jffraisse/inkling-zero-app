#include "ink_layer.h"

#include "ink_attn.h"
#include "ink_kv.h"
#include "ink_math.h"
#include "ink_sk.h"
#include "ink_trunk_codec.h"

#include <string.h>

int ink_layer0_from_fixture(const ink_fixture *fx, ink_arena *arena,
                            ink_layer0_stats *st) {
  size_t sz = 0, wq_n = 0, wo_n = 0, wk_n = 0, wv_n = 0, body_n = 0;
  const float *attn_norm, *mlp_norm, *gate_w, *gate_b;
  const unsigned char *wq, *wo, *wk, *wv, *body;
  float *x, *xn, *q, *k, *v, *attn_y, *attn_h, *moe_y, *logits;
  float *gate_up[INK_TOP_K];
  float *down[INK_TOP_K];
  ink_router_out route;
  ink_expert_view views[INK_TOP_K];
  ink_model model;
  ink_kv_store *store;
  ink_kv_slot *ks;
  ink_expert_body_layout lay;
  ink_sf4_header hdr;
  void *kv_mem;
  size_t kv_need, gu_w, dn_w;
  int i, e, bank;
  double l2_in = 0.0, l2_out = 0.0;
  const int expert_ids[INK_TOP_K] = {21, 18, 32, 70, 62, 116, 41, 78};
  const float eps = 1e-6f;
  char name[16];

  if (!fx || !arena || !st)
    return -1;
  memset(st, 0, sizeof(*st));

  attn_norm = (const float *)ink_fixture_get(fx, "attn_norm", &sz);
  if (!attn_norm || sz != (size_t)INK_HIDDEN * 4)
    return -2;
  mlp_norm = (const float *)ink_fixture_get(fx, "mlp_norm", &sz);
  if (!mlp_norm || sz != (size_t)INK_HIDDEN * 4)
    return -3;
  gate_w = (const float *)ink_fixture_get(fx, "gate_w", &sz);
  if (!gate_w || sz != (size_t)INK_N_EXPERT * INK_HIDDEN * 4)
    return -4;
  gate_b = (const float *)ink_fixture_get(fx, "gate_b", &sz);
  if (!gate_b || sz != (size_t)INK_N_EXPERT * 4)
    return -5;
  wq = (const unsigned char *)ink_fixture_get(fx, "wq", &wq_n);
  wo = (const unsigned char *)ink_fixture_get(fx, "wo", &wo_n);
  wk = (const unsigned char *)ink_fixture_get(fx, "wk", &wk_n);
  wv = (const unsigned char *)ink_fixture_get(fx, "wv", &wv_n);
  if (!wq || !wo || !wk || !wv)
    return -6;

  x = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  xn = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  q = (float *)ink_arena_alloc(arena, INK_Q_DIM * sizeof(float), 64);
  k = (float *)ink_arena_alloc(arena, INK_KV_DIM * sizeof(float), 64);
  v = (float *)ink_arena_alloc(arena, INK_KV_DIM * sizeof(float), 64);
  attn_y = (float *)ink_arena_alloc(arena, INK_Q_DIM * sizeof(float), 64);
  attn_h = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  moe_y = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  logits = (float *)ink_arena_alloc(arena, INK_N_EXPERT * sizeof(float), 64);
  store = (ink_kv_store *)ink_arena_alloc(arena, sizeof(ink_kv_store), 64);
  if (!x || !store)
    return -7;

  kv_need = ink_kv_bytes(8);
  kv_mem = ink_arena_alloc(arena, kv_need, 64);
  if (!kv_mem || ink_kv_init(store, 8, kv_mem, kv_need) != 0)
    return -8;

  for (i = 0; i < INK_HIDDEN; i++) {
    x[i] = 0.02f * (float)((i % 19) - 9);
    l2_in += (double)x[i] * (double)x[i];
  }

  ink_rmsnorm(x, attn_norm, INK_HIDDEN, eps, xn);
  if (ink_q8row_gemv(wq, wq_n, INK_Q_DIM, INK_HIDDEN, xn, q) != 0)
    return -9;
  if (ink_bf16_gemv(wk, wk_n, INK_KV_DIM, INK_HIDDEN, xn, k) != 0)
    return -10;
  if (ink_bf16_gemv(wv, wv_n, INK_KV_DIM, INK_HIDDEN, xn, v) != 0)
    return -11;
  if (ink_kv_append_slot(store, 0, 0, k, v, 1) != 0)
    return -12;
  ks = ink_kv_get(store, 0, 0);
  if (ink_attn_gqa(q, 1, ks, 1024, attn_y) != 0)
    return -13;
  if (ink_q8row_gemv(wo, wo_n, INK_HIDDEN, INK_Q_DIM, attn_y, attn_h) != 0)
    return -14;
  for (i = 0; i < INK_HIDDEN; i++)
    x[i] += attn_h[i];

  ink_rmsnorm(x, mlp_norm, INK_HIDDEN, eps, xn);
  for (e = 0; e < INK_N_EXPERT; e++) {
    float a = gate_b[e];
    for (i = 0; i < INK_HIDDEN; i++)
      a += gate_w[(size_t)e * INK_HIDDEN + i] * xn[i];
    logits[e] = a;
  }
  ink_model_init_defaults(&model);
  ink_router_topk(logits, INK_N_EXPERT, INK_TOP_K, &route);
  for (e = 0; e < INK_TOP_K; e++)
    st->router_ids[e] = route.idx[e];

  if (ink_expert_body_compute(INK_SK_SF4, INK_SK_SF4, INK_HIDDEN, INK_EXPERT_INTER,
                              &lay) != 0)
    return -15;
  gu_w = (size_t)(2 * INK_EXPERT_INTER * INK_HIDDEN);
  dn_w = (size_t)(INK_HIDDEN * INK_EXPERT_INTER);
  for (e = 0; e < INK_TOP_K; e++) {
    bank = -1;
    for (i = 0; i < INK_TOP_K; i++) {
      if (expert_ids[i] == route.idx[e]) {
        bank = i;
        break;
      }
    }
    if (bank < 0)
      bank = e;
    /* name sf4_eN */
    name[0] = 's';
    name[1] = 'f';
    name[2] = '4';
    name[3] = '_';
    name[4] = 'e';
    name[5] = (char)('0' + bank);
    name[6] = 0;
    body = (const unsigned char *)ink_fixture_get(fx, name, &body_n);
    if (!body)
      return -16;
    if (ink_sf4_header_parse(body, &hdr) != 0)
      return -17;
    gate_up[e] = (float *)ink_arena_alloc(arena, gu_w * sizeof(float), 64);
    down[e] = (float *)ink_arena_alloc(arena, dn_w * sizeof(float), 64);
    if (!gate_up[e] || !down[e])
      return -18;
    if (ink_sf4_dequant(body + lay.gu_offset, lay.n_blk_gu * lay.blk_bytes_gu,
                        hdr.amax_gu, hdr.denom_gu, gate_up[e], gu_w) != 0)
      return -19;
    if (ink_sf4_dequant(body + lay.dn_offset, lay.n_blk_dn * lay.blk_bytes_dn,
                        hdr.amax_dn, hdr.denom_dn, down[e], dn_w) != 0)
      return -20;
    views[e].gate_up = gate_up[e];
    views[e].down = down[e];
    views[e].tier = INK_TIER_FILE;
  }
  memset(moe_y, 0, INK_HIDDEN * sizeof(float));
  ink_expert_batch(xn, &model, &route, views, moe_y);
  for (i = 0; i < INK_HIDDEN; i++) {
    x[i] += moe_y[i];
    if (!ink_isfinitef(x[i]))
      return -21;
    l2_out += (double)x[i] * (double)x[i];
  }
  st->l2_in = l2_in;
  st->l2_out = l2_out;
  st->ok = (l2_out > 0.0 && ink_fabsf((float)(l2_out - l2_in)) > 1e-8f) ? 1 : 0;
  return st->ok ? 0 : -22;
}
