/* Inkling 2 Mini — ABI interne (pas MiniCPM / pas dense générique).
 * Dims figées d’après Thinking Machines + pack Strata SQ-15 local.
 */
#ifndef INK_ABI_H
#define INK_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  INK_N_LAYER = 24,
  INK_N_LOOP_LAYER = 12, /* physical 6..17 */
  INK_LOOP_PASSES = 3,
  INK_LAYER_VISITS = 48, /* 6 + 12*3 + 6 */
  INK_HIDDEN = 2304,
  INK_N_EXPERT = 128,
  INK_TOP_K = 8,
  INK_EXPERT_INTER = 1152, /* SwiGLU intermediate */
  INK_N_HEAD_Q = 24,
  INK_N_HEAD_KV = 8,
  INK_PRELUDE_END = 6,   /* layers [0,6) */
  INK_CORE_BEGIN = 6,    /* layers [6,18) looped */
  INK_CORE_END = 18,
  INK_CODA_BEGIN = 18    /* layers [18,24) */
};

typedef enum ink_expert_tier {
  INK_TIER_VRAM = 0,
  INK_TIER_RAM = 1,
  INK_TIER_FILE = 2
} ink_expert_tier;

typedef struct ink_model {
  int hidden;       /* INK_HIDDEN */
  int n_layer;      /* INK_N_LAYER */
  int n_expert;     /* INK_N_EXPERT */
  int top_k;        /* INK_TOP_K */
  int expert_inter; /* INK_EXPERT_INTER */
  int loop_passes;  /* INK_LOOP_PASSES */
  /* Opaque pack mapping (.strata / GGUF) — NULL until loader exists. */
  const void *pack;
  size_t pack_bytes;
} ink_model;

typedef struct ink_ctx {
  int pass;     /* 0..LOOP_PASSES-1 inside core */
  int layer;    /* physical layer id 0..23 */
  int n_ctx;    /* max positions */
  int n_past;   /* tokens already in KV */
  void *arena;
  size_t arena_bytes;
  /* Per (layer, pass) KV — opaque for now. */
  void *kv;
} ink_ctx;

typedef struct ink_router_out {
  int idx[INK_TOP_K];
  float weight[INK_TOP_K]; /* normalized * scale (× top_k in paper) */
} ink_router_out;

/* --- Lifecycle --- */
void ink_model_init_defaults(ink_model *m);
int ink_ctx_init(ink_ctx *c, int n_ctx, void *arena, size_t arena_bytes);
void ink_ctx_reset(ink_ctx *c);

/* --- MoE (spike) --- */
/* router_logits: length n_expert. Writes top-k indices + weights. */
void ink_router_topk(const float *router_logits, int n_expert, int top_k,
                     ink_router_out *out);

/* Inkling sigmoid router: top-k on σ(logits), weights = norm(p)*route_scale. */
void ink_router_topk_sigmoid(const float *router_logits, int n_expert, int top_k,
                             float route_scale, ink_router_out *out);

/* Same, but top-k on (p + sel_bias); weights still from bare p (exp_probs_b). */
void ink_router_topk_sigmoid_ex(const float *router_logits,
                                const float *sel_bias, int n_expert, int top_k,
                                float route_scale, ink_router_out *out);

/* Single SwiGLU expert: y += w * down(silu(gate)*up) with x[hidden].
 * gate_up is [2*inter, hidden] row-major (gate then up), down is [hidden, inter].
 */
void ink_expert_swiglu(const float *x, int hidden, int inter,
                       const float *gate_up, const float *down, float scale,
                       float *y_accum);

/* Inkling situ expert: softcap(gate)*σ(gate)*softcap(up). */
void ink_expert_situ(const float *x, int hidden, int inter,
                     const float *gate_up, const float *down, float scale,
                     float gate_cap, float up_cap, float *y_accum);

/* Apply top-k experts; each expert supplies gate_up/down pointers + tier hint. */
typedef struct ink_expert_view {
  const float *gate_up; /* [2*inter, hidden] */
  const float *down;    /* [hidden, inter] */
  ink_expert_tier tier;
} ink_expert_view;

void ink_expert_batch(const float *x, const ink_model *m,
                      const ink_router_out *route,
                      const ink_expert_view *experts /* length top_k */,
                      float *y_out);

/* --- Loop / KV / draft (stubs for ABI shape) --- */
int ink_loop_pass(const ink_model *m, ink_ctx *c, int pass,
                  const float *x_in, float *x_out);
int ink_kv_append(ink_ctx *c, int layer, int pass, const float *k,
                  const float *v, int n_tok);
int ink_draft_propose(const ink_model *m, ink_ctx *c, int max_draft,
                      int *draft_ids, int *n_draft);
int ink_draft_verify(const ink_model *m, ink_ctx *c, const int *draft_ids,
                     int n_draft, int *n_accepted);

/* Full step orchestration — MoE path wired in spike; rest stub. */
int ink_forward_step(const ink_model *m, ink_ctx *c, const float *x_in,
                     float *x_out);

#ifdef __cplusplus
}
#endif
#endif /* INK_ABI_H */
