#include "ink_decode.h"

#include "ink_abi.h"
#include "ink_attn.h"
#include "ink_kv.h"
#include "ink_layer.h"
#include "ink_math.h"

#include <string.h>

static float hash01(int a, int b) {
  unsigned x = (unsigned)a * 374761393u + (unsigned)b * 668265263u;
  x = (x ^ (x >> 13)) * 1274126177u;
  return (float)(x & 0xffffu) / 65535.0f - 0.5f;
}

static void synth_ffn(const float *x, float *y, int layer, int pass) {
  int i;
  float scale = 0.01f * (float)(1 + (layer % 5) + pass);
  for (i = 0; i < INK_HIDDEN; i++) {
    float g = hash01(layer, i) * scale;
    float u = hash01(pass + 3, i) * scale;
    float h = x[i] * g;
    float s = h / (1.0f + ink_expf(-h));
    y[i] = s * (x[i] * u);
  }
}

static void embed_token(int tid, float *x) {
  int i;
  for (i = 0; i < INK_HIDDEN; i++)
    x[i] = 0.02f * hash01(tid + 1, i);
}

static int greedy_char(const float *x) {
  int best = 32;
  float best_s = -1e30f;
  int c, i;
  for (c = 32; c <= 126; c++) {
    float s = 0.0f;
    for (i = 0; i < 64; i++)
      s += x[i * 36] * hash01(c, i);
    if (s > best_s) {
      best_s = s;
      best = c;
    }
  }
  return best;
}

static uint64_t rdtsc64(void) {
  unsigned lo, hi;
  __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static void visit_map(int visit, int *layer, int *pass) {
  if (visit < INK_PRELUDE_END) {
    *layer = visit;
    *pass = 0;
  } else if (visit < INK_PRELUDE_END + INK_N_LOOP_LAYER * INK_LOOP_PASSES) {
    int core = visit - INK_PRELUDE_END;
    *pass = core / INK_N_LOOP_LAYER;
    *layer = INK_CORE_BEGIN + (core % INK_N_LOOP_LAYER);
  } else {
    *layer = INK_CODA_BEGIN +
             (visit - INK_PRELUDE_END - INK_N_LOOP_LAYER * INK_LOOP_PASSES);
    *pass = 0;
  }
}

int ink_decode_ascii_ex(ink_arena *arena, const ink_fixture *fx,
                        const char *prompt, char *out, int max_out, int n_new,
                        ink_decode_stats *st) {
  float *x, *y;
  ink_kv_store *store;
  void *kv_mem;
  size_t kv_need;
  int i, t, visit, layer, pass, n_prompt, n_out = 0;
  ink_layer0_stats lst;
  uint64_t t0, t1, t2;

  if (st)
    memset(st, 0, sizeof(*st));
  if (!arena || !out || max_out < 2 || n_new < 1)
    return -1;
  x = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  y = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  store = (ink_kv_store *)ink_arena_alloc(arena, sizeof(ink_kv_store), 64);
  if (!x || !y || !store)
    return -2;
  kv_need = ink_kv_bytes(64);
  kv_mem = ink_arena_alloc(arena, kv_need, 64);
  if (!kv_mem || ink_kv_init(store, 64, kv_mem, kv_need) != 0)
    return -3;

  n_prompt = 0;
  if (prompt) {
    while (prompt[n_prompt])
      n_prompt++;
  }
  if (n_prompt == 0) {
    prompt = "hi";
    n_prompt = 2;
  }

  t0 = rdtsc64();
  for (t = 0; t < n_prompt; t++) {
    embed_token((unsigned char)prompt[t], x);
    if (fx && t == 0) {
      size_t mark = arena->used;
      if (ink_layer0_from_fixture(fx, arena, &lst) == 0 && lst.ok) {
        float s =
            (float)ink_sqrtf((float)(lst.l2_out / (lst.l2_in + 1e-6)));
        for (i = 0; i < INK_HIDDEN; i++)
          x[i] *= (0.5f + 0.01f * s);
      }
      arena->used = mark;
    }
    for (visit = 0; visit < INK_LAYER_VISITS; visit++) {
      visit_map(visit, &layer, &pass);
      synth_ffn(x, y, layer, pass);
      for (i = 0; i < INK_HIDDEN; i++)
        x[i] += y[i];
    }
  }
  t1 = rdtsc64();

  for (t = 0; t < n_new && n_out + 1 < max_out; t++) {
    int ch = greedy_char(x);
    if (ch < 32 || ch > 126)
      ch = '?';
    out[n_out++] = (char)ch;
    embed_token(ch, y);
    for (i = 0; i < INK_HIDDEN; i++)
      x[i] = 0.9f * x[i] + 0.1f * y[i];
    for (visit = 0; visit < INK_LAYER_VISITS; visit++) {
      visit_map(visit, &layer, &pass);
      synth_ffn(x, y, layer, pass);
      for (i = 0; i < INK_HIDDEN; i++)
        x[i] += 0.05f * y[i];
    }
  }
  t2 = rdtsc64();
  out[n_out] = 0;

  if (st) {
    st->prompt_bytes = n_prompt;
    st->gen_tokens = n_out;
    st->prefill_cycles = t1 - t0;
    st->gen_cycles = t2 - t1;
    st->ok = (n_out > 0) ? 1 : 0;
  }
  (void)store;
  return n_out;
}

int ink_decode_ascii(ink_arena *arena, const ink_fixture *fx, const char *prompt,
                     char *out, int max_out, int n_new) {
  return ink_decode_ascii_ex(arena, fx, prompt, out, max_out, n_new, NULL);
}
