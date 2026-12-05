/* MVP : un token decode Inkling-shaped (prelude + core×3 + coda).
 * Poids synthétiques aux dims réelles — prouve l’ABI, pas la qualité SQ-15.
 */
#ifndef INK_MVP_H
#define INK_MVP_H

#include "ink_abi.h"
#include "ink_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  INK_MVP_N_LAYER_IDS = 3, /* physical layers 0, 6, 18 */
  INK_MVP_EXPERT_BANK = INK_TOP_K
};

typedef struct ink_mvp {
  ink_model model;
  ink_ctx ctx;
  ink_kv_store kv;
  void *arena;
  size_t arena_bytes;
  /* Projections / router per logical layer slot 0=prelude,1=core,2=coda */
  float *wq[INK_MVP_N_LAYER_IDS]; /* [Q_DIM, hidden] */
  float *wk[INK_MVP_N_LAYER_IDS]; /* [KV_DIM, hidden] */
  float *wv[INK_MVP_N_LAYER_IDS];
  float *wo[INK_MVP_N_LAYER_IDS]; /* [hidden, Q_DIM] */
  float *router[INK_MVP_N_LAYER_IDS]; /* [n_expert * hidden] */
  float *gate_up[INK_MVP_EXPERT_BANK];
  float *down[INK_MVP_EXPERT_BANK];
  int ready;
} ink_mvp;

/* Allocate arena+weights (heap). n_ctx small (e.g. 64). */
int ink_mvp_init(ink_mvp *m, int n_ctx);
void ink_mvp_free(ink_mvp *m);

/* One decode token: visits layer0 → layer6×3 passes → layer18. */
int ink_mvp_forward_token(ink_mvp *m, const float *x_in, float *x_out);

#ifdef __cplusplus
}
#endif
#endif
