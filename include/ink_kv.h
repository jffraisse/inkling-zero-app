/* KV Inkling : un slot par (layer physique, pass de loop). */
#ifndef INK_KV_H
#define INK_KV_H

#include "ink_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  /* text_config.head_dim / swa_head_dim = 128 (Q proj 24×128=3072 ≠ hidden). */
  INK_HEAD_DIM = 128,
  INK_Q_DIM = INK_N_HEAD_Q * INK_HEAD_DIM,   /* 3072 */
  INK_KV_DIM = INK_N_HEAD_KV * INK_HEAD_DIM /* 1024 */
};

typedef struct ink_kv_slot {
  float *k; /* [n_ctx * INK_KV_DIM] */
  float *v;
  int n; /* tokens stored */
} ink_kv_slot;

typedef struct ink_kv_store {
  int n_ctx;
  /* [layer][pass] — prelude/coda use pass 0 only. */
  ink_kv_slot slot[INK_N_LAYER][INK_LOOP_PASSES];
} ink_kv_store;

/* Bytes needed for full store (all layer×pass). */
size_t ink_kv_bytes(int n_ctx);

/* Place store in arena; returns 0 or -1 if arena too small. */
int ink_kv_init(ink_kv_store *store, int n_ctx, void *arena, size_t arena_bytes);

void ink_kv_clear(ink_kv_store *store);

int ink_kv_append_slot(ink_kv_store *store, int layer, int pass, const float *k,
                       const float *v, int n_tok);

ink_kv_slot *ink_kv_get(ink_kv_store *store, int layer, int pass);

#ifdef __cplusplus
}
#endif
#endif
