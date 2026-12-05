#include "ink_kv.h"

#include <string.h>

size_t ink_kv_bytes(int n_ctx) {
  if (n_ctx < 1)
    return 0;
  /* Each slot: 2 * n_ctx * KV_DIM floats */
  size_t per = 2ull * (size_t)n_ctx * (size_t)INK_KV_DIM * sizeof(float);
  return per * (size_t)INK_N_LAYER * (size_t)INK_LOOP_PASSES;
}

int ink_kv_init(ink_kv_store *store, int n_ctx, void *arena,
                size_t arena_bytes) {
  size_t need;
  unsigned char *p;
  int layer, pass;

  if (!store || n_ctx < 1 || !arena)
    return -1;
  need = ink_kv_bytes(n_ctx);
  if (arena_bytes < need)
    return -2;

  memset(store, 0, sizeof(*store));
  store->n_ctx = n_ctx;
  p = (unsigned char *)arena;

  for (layer = 0; layer < INK_N_LAYER; layer++) {
    for (pass = 0; pass < INK_LOOP_PASSES; pass++) {
      ink_kv_slot *s = &store->slot[layer][pass];
      size_t nfloat = (size_t)n_ctx * (size_t)INK_KV_DIM;
      s->k = (float *)p;
      p += nfloat * sizeof(float);
      s->v = (float *)p;
      p += nfloat * sizeof(float);
      s->n = 0;
    }
  }
  return 0;
}

void ink_kv_clear(ink_kv_store *store) {
  int layer, pass;
  if (!store)
    return;
  for (layer = 0; layer < INK_N_LAYER; layer++)
    for (pass = 0; pass < INK_LOOP_PASSES; pass++)
      store->slot[layer][pass].n = 0;
}

int ink_kv_append_slot(ink_kv_store *store, int layer, int pass, const float *k,
                       const float *v, int n_tok) {
  ink_kv_slot *s;
  int t;
  if (!store || !k || !v || n_tok < 1)
    return -1;
  if (layer < 0 || layer >= INK_N_LAYER || pass < 0 || pass >= INK_LOOP_PASSES)
    return -1;
  s = &store->slot[layer][pass];
  if (s->n + n_tok > store->n_ctx)
    return -2;
  for (t = 0; t < n_tok; t++) {
    memcpy(s->k + (size_t)(s->n + t) * INK_KV_DIM,
           k + (size_t)t * INK_KV_DIM, (size_t)INK_KV_DIM * sizeof(float));
    memcpy(s->v + (size_t)(s->n + t) * INK_KV_DIM,
           v + (size_t)t * INK_KV_DIM, (size_t)INK_KV_DIM * sizeof(float));
  }
  s->n += n_tok;
  return 0;
}

ink_kv_slot *ink_kv_get(ink_kv_store *store, int layer, int pass) {
  if (!store || layer < 0 || layer >= INK_N_LAYER || pass < 0 ||
      pass >= INK_LOOP_PASSES)
    return NULL;
  return &store->slot[layer][pass];
}
