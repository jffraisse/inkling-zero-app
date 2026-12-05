#include "ink_decode.h"

#include "ink_forward.h"
#include "ink_kv.h"
#include "ink_logits.h"
#include "ink_math.h"
#include "ink_tok.h"

#include <string.h>

#ifdef INK_FREESTANDING
void ink_fs_set_arena(ink_arena *a);
/* Guest: chat-framed compact prompt (~134 toks) must fit entirely. */
enum { PACK_PREFILL_MAX = 160 };
#else
#include <stdio.h>
#include <stdlib.h>
/* Host: chat-framed compact prompt must include <|message_model|> opener. */
enum { PACK_PREFILL_MAX = 160 };
#endif

enum {
  UNEMB_BLOCK = 2048,
  EOS_ID = 200006,
  UNPADDED_VOCAB = 200058 /* logits cut after softcap */
};

static uint64_t rdtsc64(void) {
  unsigned lo, hi;
  __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | (uint64_t)lo;
}

#ifndef INK_FREESTANDING
static int g_dump_top = -1; /* -1 = unread env; 0 = off; >0 = dump once */
static int g_dump_done = 0;
#endif

static int greedy_vocab(const ink_pack *pack, const char *man, size_t man_n,
                        const float *x, float *logits, float *scratch,
                        int vocab_n) {
  int best = 0, row0, n, i;
  float best_s = -1e30f;
#ifndef INK_FREESTANDING
  /* Optional one-shot top-K dump after prefill (INK_DUMP_TOP=16). */
  struct {
    int id;
    float s;
  } top[32];
  int ntop = 0, dump = 0;
  const int probe_ids[] = {2140, 150195, 1374, 198, 200006, -1};
  float probe_s[8];
  int p;
  if (g_dump_top < 0) {
    const char *e = getenv("INK_DUMP_TOP");
    g_dump_top = e ? atoi(e) : 0;
    if (g_dump_top > 32)
      g_dump_top = 32;
  }
  dump = (g_dump_top > 0 && !g_dump_done);
  if (dump) {
    ntop = g_dump_top;
    for (i = 0; i < ntop; i++) {
      top[i].id = -1;
      top[i].s = -1e30f;
    }
    for (p = 0; probe_ids[p] >= 0; p++)
      probe_s[p] = -1e30f;
  }
#endif
  for (row0 = 0; row0 < vocab_n; row0 += UNEMB_BLOCK) {
    n = vocab_n - row0;
    if (n > UNEMB_BLOCK)
      n = UNEMB_BLOCK;
    if (ink_unembed_logits(pack, man, man_n, x, row0, n, logits, scratch) != 0)
      return -1;
    for (i = 0; i < n; i++) {
      int id = row0 + i;
      float s = logits[i];
      if (s > best_s) {
        best_s = s;
        best = id;
      }
#ifndef INK_FREESTANDING
      if (dump) {
        int k, slot = -1;
        for (p = 0; probe_ids[p] >= 0; p++)
          if (probe_ids[p] == id)
            probe_s[p] = s;
        for (k = 0; k < ntop; k++) {
          if (s > top[k].s) {
            slot = k;
            break;
          }
        }
        if (slot >= 0) {
          for (k = ntop - 1; k > slot; k--)
            top[k] = top[k - 1];
          top[slot].id = id;
          top[slot].s = s;
        }
      }
#endif
    }
  }
#ifndef INK_FREESTANDING
  if (dump) {
    fprintf(stderr, "PARITY top%d best=%d score=%.6g\n", ntop, best, best_s);
    for (i = 0; i < ntop; i++)
      fprintf(stderr, "  #%d id=%d score=%.6g\n", i, top[i].id, top[i].s);
    for (p = 0; probe_ids[p] >= 0; p++)
      fprintf(stderr, "  probe id=%d score=%.6g\n", probe_ids[p], probe_s[p]);
    fflush(stderr);
    g_dump_done = 1;
  }
#endif
  return best;
}

int ink_decode_pack_ex(ink_arena *arena, const ink_pack *pack, const char *man,
                       size_t man_n, const char *prompt, char *out, int max_out,
                       int n_new, ink_decode_stats *st) {
  /* Legacy ASCII-byte path kept for smoke without tok tables. */
  float *x, *y, *logits, *scratch;
  ink_forward_stats fst;
  int i, t, n_prompt = 0, n_out = 0, rc;
  uint64_t t0, t1, t2;
  size_t mark;

  if (st)
    memset(st, 0, sizeof(*st));
  if (!arena || !pack || !man || !out || max_out < 2 || n_new < 1)
    return -1;
#ifdef INK_FREESTANDING
  ink_fs_set_arena(arena);
#endif
  x = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  y = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  logits = (float *)ink_arena_alloc(arena, 95 * sizeof(float), 64);
  scratch = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  if (!x || !y || !logits || !scratch)
    return -2;
  memset(x, 0, INK_HIDDEN * sizeof(float));
  if (prompt) {
    while (prompt[n_prompt])
      n_prompt++;
  }
  if (!n_prompt) {
    prompt = "hi";
    n_prompt = 2;
  }
  t0 = rdtsc64();
  for (t = 0; t < n_prompt; t++) {
    int tid = (unsigned char)prompt[t];
    if (tid < 32 || tid > 126)
      tid = 1;
    if (ink_embed_token(pack, man, man_n, tid, y) != 0)
      return -3;
    for (i = 0; i < INK_HIDDEN; i++)
      x[i] = 0.97f * x[i] + 0.03f * y[i];
  }
  mark = arena->used;
  rc = ink_forward_48(pack, man, man_n, arena, x, y, &fst);
  arena->used = mark;
  if (rc != 0 || !fst.ok)
    return -4;
  memcpy(x, y, INK_HIDDEN * sizeof(float));
  t1 = rdtsc64();
  for (t = 0; t < n_new && n_out + 1 < max_out; t++) {
    int best, ch;
    if (ink_unembed_logits(pack, man, man_n, x, 32, 95, logits, scratch) != 0)
      return -5;
    best = ink_argmax_f32(logits, 95);
    ch = 32 + best;
    out[n_out++] = (char)ch;
    if (ink_embed_token(pack, man, man_n, ch, y) != 0)
      return -6;
    for (i = 0; i < INK_HIDDEN; i++)
      x[i] = 0.9f * x[i] + 0.1f * y[i];
    mark = arena->used;
    rc = ink_forward_48(pack, man, man_n, arena, x, y, &fst);
    arena->used = mark;
    if (rc != 0)
      return -7;
    memcpy(x, y, INK_HIDDEN * sizeof(float));
  }
  t2 = rdtsc64();
  out[n_out] = 0;
  if (st) {
    st->prompt_bytes = n_prompt;
    st->gen_tokens = n_out;
    st->prefill_cycles = t1 - t0;
    st->gen_cycles = t2 - t1;
    st->ok = n_out > 0;
  }
  return n_out;
}

int ink_decode_pack_tok_ex(ink_arena *arena, const ink_pack *pack, const char *man,
                           size_t man_n, const ink_tok_ids *prompt_ids,
                           const ink_tok_table *tok, char *out, int max_out,
                           int n_new, ink_decode_stats *st) {
  float *x, *y, *logits, *scratch;
  ink_forward_stats fst;
  ink_kv_store kv;
  void *kv_mem, *kv_sconv, *post_sconv;
  int t, n_out = 0, rc, out_used = 0, n_ctx, pref0, pref_n, attn_hits = 0;
  uint64_t t0, t1, t2;
  size_t mark, kv_need, sc_need, post_need;
  uint32_t n_prompt;

  if (st)
    memset(st, 0, sizeof(*st));
  if (!arena || !pack || !man || !prompt_ids || !prompt_ids->ok || !tok ||
      !tok->ok || !out || max_out < 8 || n_new < 1)
    return -1;
#ifdef INK_FREESTANDING
  ink_fs_set_arena(arena);
#endif

  n_prompt = prompt_ids->n;
  /* Keep prompt head (instructions). Suffix truncation dropped Three.js ask. */
  pref0 = 0;
  pref_n = (int)n_prompt;
  if (pref_n > PACK_PREFILL_MAX)
    pref_n = PACK_PREFILL_MAX;
  n_ctx = pref_n + n_new + 1;
  if (n_ctx < 2)
    n_ctx = 2;

  kv_need = ink_kv_bytes(n_ctx);
  sc_need = ink_kv_sconv_bytes();
  post_need = ink_post_sconv_bytes();
  kv_mem = ink_arena_alloc(arena, kv_need, 64);
  kv_sconv = ink_arena_alloc(arena, sc_need, 64);
  post_sconv = ink_arena_alloc(arena, post_need, 64);
  if (!kv_mem || !kv_sconv || !post_sconv ||
      ink_kv_init(&kv, n_ctx, kv_mem, kv_need) != 0)
    return -2;
  memset(kv_sconv, 0, sc_need);
  memset(post_sconv, 0, post_need);

  x = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  y = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  logits =
      (float *)ink_arena_alloc(arena, UNEMB_BLOCK * sizeof(float), 64);
  scratch = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  if (!x || !y || !logits || !scratch)
    return -2;

  /* Causal prefill: last pref_n prompt tokens, persistent KV. */
  t0 = rdtsc64();
  for (t = 0; t < pref_n; t++) {
    if (ink_embed_token(pack, man, man_n, (int)prompt_ids->ids[pref0 + t],
                        x) != 0)
      return -3;
    mark = arena->used;
    rc = ink_forward_48_kv(pack, man, man_n, arena, &kv, kv_sconv, post_sconv, t,
                           x, y, &fst);
    arena->used = mark;
    if (rc != 0 || !fst.ok)
      return -4;
    attn_hits += fst.layers_with_attn;
    memcpy(x, y, INK_HIDDEN * sizeof(float));
#ifndef INK_FREESTANDING
    fprintf(stderr, "prefill %d/%d attn=%d rel=%d sink=%d ctrl=%d\n", t + 1,
            pref_n, fst.layers_with_attn, fst.layers_with_rel,
            fst.layers_with_sink, fst.layers_with_ctrl);
    fflush(stderr);
#endif
  }
  t1 = rdtsc64();

  for (t = 0; t < n_new; t++) {
    int tid = greedy_vocab(pack, man, man_n, x, logits, scratch, UNPADDED_VOCAB);
    int gen_pos = pref_n + t;
    if (tid < 0)
      return -5;
    if (tid == EOS_ID)
      break;
    out_used = ink_tok_append_id(tok, (uint32_t)tid, out, max_out, out_used);
    if (out_used < 0)
      break;
    n_out++;
#ifndef INK_FREESTANDING
    fprintf(stderr, "gen %d tid=%d\n", n_out, tid);
    fflush(stderr);
#endif
    if (ink_embed_token(pack, man, man_n, tid, x) != 0)
      return -6;
    mark = arena->used;
    rc = ink_forward_48_kv(pack, man, man_n, arena, &kv, kv_sconv, post_sconv,
                           gen_pos, x, y, &fst);
    arena->used = mark;
    if (rc != 0)
      return -7;
    attn_hits += fst.layers_with_attn;
    memcpy(x, y, INK_HIDDEN * sizeof(float));
  }
  t2 = rdtsc64();
  if (out_used >= 0 && out_used < max_out)
    out[out_used] = 0;
  else if (max_out > 0)
    out[max_out - 1] = 0;

  if (st) {
    st->prompt_bytes = pref_n; /* tokens actually prefilled */
    st->gen_tokens = n_out;
    st->prefill_cycles = t1 - t0;
    st->gen_cycles = t2 - t1;
    st->ok = n_out > 0 && attn_hits > 0;
  }
  (void)attn_hits;
  return n_out;
}
