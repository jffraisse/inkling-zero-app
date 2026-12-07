#include "ink_forward.h"

#include "ink_attn.h"
#include "ink_attn_extra.h"
#include "ink_logits.h"
#include "ink_math.h"
#include "ink_sk.h"
#include "ink_trunk.h"
#include "ink_trunk_codec.h"

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#include <pmmintrin.h>
static void ink_enable_ftz_daz(void) {
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
}
#else
static void ink_enable_ftz_daz(void) {}
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef INK_FREESTANDING
/* Bump allocator installed by guest before forward (see ink_mem.c). */
extern void *ink_fs_malloc(size_t n);
extern void ink_fs_free(void *p);
#define malloc ink_fs_malloc
#define free ink_fs_free
#endif

static void fmt_layer_tensor(char *buf, size_t cap, int layer, const char *suffix) {
  /* model.llm.layers.<n>.<suffix> — no snprintf (freestanding). */
  static const char pref[] = "model.llm.layers.";
  size_t i = 0, j;
  char num[16];
  int n = layer, nd = 0;
  if (cap < 8)
    return;
  for (j = 0; pref[j] && i + 1 < cap; j++)
    buf[i++] = pref[j];
  if (n == 0)
    num[nd++] = '0';
  else {
    int t = n;
    char rev[16];
    int r = 0;
    if (t < 0)
      t = -t;
    while (t && r < 15) {
      rev[r++] = (char)('0' + (t % 10));
      t /= 10;
    }
    while (r)
      num[nd++] = rev[--r];
  }
  for (j = 0; j < (size_t)nd && i + 1 < cap; j++)
    buf[i++] = num[j];
  buf[i++] = '.';
  for (j = 0; suffix[j] && i + 1 < cap; j++)
    buf[i++] = suffix[j];
  buf[i] = 0;
}

static int visit_to_layer_pass(int visit, int *layer, int *pass) {
  if (visit < 0 || visit >= INK_LAYER_VISITS)
    return -1;
  if (visit < INK_PRELUDE_END) {
    *layer = visit;
    *pass = 0;
  } else if (visit < INK_PRELUDE_END + INK_N_LOOP_LAYER * INK_LOOP_PASSES) {
    int core = visit - INK_PRELUDE_END;
    *pass = core / INK_N_LOOP_LAYER;
    *layer = INK_CORE_BEGIN + (core % INK_N_LOOP_LAYER);
  } else {
    *layer =
        INK_CODA_BEGIN +
        (visit - INK_PRELUDE_END - INK_N_LOOP_LAYER * INK_LOOP_PASSES);
    *pass = 0;
  }
  return 0;
}

static const void *trunk_blob(const ink_pack *pack, const char *man, size_t man_n,
                              const char *name, size_t *out_n) {
  ink_trunk_tensor t;
  const ink_pack_section *sec;
  if (ink_trunk_find(man, man_n, name, &t) != 0)
    return NULL;
  sec = ink_pack_get_section(pack, INK_SEC_TRUNK);
  if (!sec || !pack->map)
    return NULL;
  if (t.offset + t.bytes > sec->byte_length)
    return NULL;
  if (out_n)
    *out_n = (size_t)t.bytes;
  return (const unsigned char *)pack->map + sec->file_offset + t.offset;
}

static int find_expert(const ink_expert_entry *ents, int layer, int expert_id,
                       ink_expert_entry *out) {
  int base = layer * INK_N_EXPERT;
  int i;
  for (i = 0; i < INK_N_EXPERT; i++) {
    if (ents[base + i].expert_id == (uint16_t)expert_id) {
      *out = ents[base + i];
      return 0;
    }
  }
  return -1;
}

/* Parse rank_map once per pack (was: every moe_layer_from_pack call). */
static ink_expert_entry *g_rank_ents;
static const ink_pack *g_rank_pack;

static int ensure_rank_ents(const ink_pack *pack) {
  const ink_pack_section *s3;
  if (g_rank_ents && g_rank_pack == pack)
    return 0;
  if (g_rank_ents) {
    free(g_rank_ents);
    g_rank_ents = NULL;
    g_rank_pack = NULL;
  }
  s3 = ink_pack_get_section(pack, INK_SEC_RANK_MAP);
  if (!s3 || !pack->map)
    return -1;
  g_rank_ents = (ink_expert_entry *)malloc(sizeof(ink_expert_entry) *
                                          (size_t)INK_STRATA_N_PHYSICAL_EXPERT);
  if (!g_rank_ents)
    return -2;
  if (ink_pack_parse_rank_map((const unsigned char *)pack->map + s3->file_offset,
                              (size_t)s3->byte_length,
                              INK_STRATA_N_PHYSICAL_EXPERT, g_rank_ents,
                              NULL) != 0) {
    free(g_rank_ents);
    g_rank_ents = NULL;
    return -3;
  }
  g_rank_pack = pack;
  return 0;
}

/* Dequant one SF4 or S3 expert body into gu/dn float buffers. */
static int dequant_expert_body(const uint8_t *body, size_t body_n,
                               const ink_expert_entry *e, float *gu, float *dn,
                               size_t gu_w, size_t dn_w) {
  ink_expert_body_layout lay;
  ink_sk_code gu_c = (ink_sk_code)e->gu_code_id;
  ink_sk_code dn_c = (ink_sk_code)e->dn_code_id;

  if (ink_expert_body_compute(gu_c, dn_c, INK_HIDDEN, INK_EXPERT_INTER, &lay) !=
      0)
    return -1;
  if (lay.aligned_bytes > body_n || lay.dn_offset != e->dn_offset)
    return -2;

  if (gu_c == INK_SK_SF4 && dn_c == INK_SK_SF4) {
    ink_sf4_header hdr;
    if (ink_sf4_header_parse(body, &hdr) != 0)
      return -3;
    {
      float agu = hdr.amax_gu, dgu = hdr.denom_gu, adn = hdr.amax_dn, ddn = hdr.denom_dn;
      /* Pack hdr denom=2688. Sweep vs SKIP_MOE: 4032 is the stable sweet spot
       * (n1≈14.1, n8≈10.0, n32≈15.3 ≥ SKIP_MOE). 4800 wins short-n but collapses
       * @32; 5376 worse @32. Override INK_MOE_SF4_DENOM to experiment. */
      if (dgu == 2688.0f)
        dgu = 4032.0f;
      if (ddn == 2688.0f)
        ddn = 4032.0f;
#ifndef INK_FREESTANDING
      if (getenv("INK_MOE_SF4_NOSCALE")) {
        agu = 1.0f; dgu = 1.0f; adn = 1.0f; ddn = 1.0f;
      } else if (getenv("INK_MOE_SF4_DENOM")) {
        float d = (float)atof(getenv("INK_MOE_SF4_DENOM"));
        if (d > 0.0f) { dgu = d; ddn = d; }
      }
#endif
      if (ink_sf4_dequant(body + lay.gu_offset, lay.n_blk_gu * lay.blk_bytes_gu,
                          agu, dgu, gu, gu_w) != 0)
        return -4;
      if (ink_sf4_dequant(body + lay.dn_offset, lay.n_blk_dn * lay.blk_bytes_dn,
                          adn, ddn, dn, dn_w) != 0)
        return -5;
    }
    return 0;
  }

  if ((gu_c == INK_SK_S3_K || gu_c == INK_SK_S4_K || gu_c == INK_SK_S5_K) &&
      (dn_c == INK_SK_S3_K || dn_c == INK_SK_S4_K || dn_c == INK_SK_S5_K)) {
    size_t j, o;
    if (ink_sk_dequant(body + lay.gu_offset, lay.n_blk_gu * lay.blk_bytes_gu,
                       gu_c, gu, gu_w) != 0)
      return -6;
    if (ink_sk_dequant(body + lay.dn_offset, lay.n_blk_dn * lay.blk_bytes_dn,
                       dn_c, dn, dn_w) != 0)
      return -7;
    /* S*_K body prefix = fp16 sq_xd_dn[inter]; Strata applies down as
     * W_dn @ (mid / sq_xd). Fold into columns of dn. */
    if (lay.sq_xd_bytes >= (size_t)INK_EXPERT_INTER * 2u
#ifndef INK_FREESTANDING
        && !getenv("INK_MOE_NO_SQ_XD")
#endif
    ) {
      const uint16_t *xd = (const uint16_t *)body;
      for (j = 0; j < (size_t)INK_EXPERT_INTER; j++) {
        float s = ink_fp16_to_f32(xd[j]);
        if (!(s > 1e-12f) || !ink_isfinitef(s))
          continue;
        s = 1.0f / s;
        for (o = 0; o < (size_t)INK_HIDDEN; o++)
          dn[o * (size_t)INK_EXPERT_INTER + j] *= s;
      }
    }
    return 0;
  }
  return -8;
}

static int moe_layer_from_pack(const ink_pack *pack, const char *man,
                               size_t man_n, int layer, const float *xn,
                               float *moe_y) {
  const ink_pack_section *s4;
  ink_expert_entry *ents = NULL;
  float *gate_w = NULL, *gate_b = NULL, *logits = NULL;
  float *gu = NULL, *dn = NULL;
  size_t gu_w, dn_w;
  char name[128];
  ink_router_out route;
  int e, i, rc = -1;

  s4 = ink_pack_get_section(pack, INK_SEC_BODIES);
  if (!s4 || !pack->map)
    return -1;
  if (ensure_rank_ents(pack) != 0)
    return -3;
  ents = g_rank_ents;

  {
    size_t gw_n = 0, gb_n = 0;
    fmt_layer_tensor(name, sizeof(name), layer, "mlp.gate.weight");
    gate_w = (float *)trunk_blob(pack, man, man_n, name, &gw_n);
    fmt_layer_tensor(name, sizeof(name), layer, "mlp.gate.bias");
    gate_b = (float *)trunk_blob(pack, man, man_n, name, &gb_n);
    if (gate_b && gb_n < (size_t)INK_N_EXPERT * sizeof(float))
      gate_b = NULL;

    logits = (float *)malloc((size_t)INK_N_EXPERT * sizeof(float));
    gu_w = (size_t)(2 * INK_EXPERT_INTER * INK_HIDDEN);
    dn_w = (size_t)(INK_HIDDEN * INK_EXPERT_INTER);
    /* gu/dn allocated lazily — fused SF4/S*_K paths need no FP32 buffers. */
    gu = NULL;
    dn = NULL;
    if (!logits) {
      rc = -4;
      goto done;
    }

    /* llama.cpp sigmoid MoE: logits = x·W; top-k on σ(logits)+bias;
     * route weights from bare σ(logits) (exp_probs_b is selection-only). */
    if (gate_w && gw_n >= (size_t)INK_N_EXPERT * INK_HIDDEN * sizeof(float)) {
      for (e = 0; e < INK_N_EXPERT; e++) {
        float a = 0.0f;
        for (i = 0; i < INK_HIDDEN; i++)
          a += gate_w[(size_t)e * INK_HIDDEN + i] * xn[i];
        logits[e] = a;
      }
    } else {
      for (e = 0; e < INK_N_EXPERT; e++)
        logits[e] = -((float)((e * 17 + layer * 3) % 128));
    }

    {
      float route_scale = 8.0f;
#ifndef INK_FREESTANDING
      static int rs_cached;
      static float rs_val;
      if (!rs_cached) {
        const char *rs = getenv("INK_MOE_ROUTE_SCALE");
        rs_val = (rs && rs[0]) ? (float)atof(rs) : 8.0f;
        rs_cached = 1;
      }
      route_scale = rs_val;
#endif
      ink_router_topk_sigmoid_ex(logits, gate_b, INK_N_EXPERT, INK_TOP_K,
                                 route_scale, &route);
    }
  }
  memset(moe_y, 0, (size_t)INK_HIDDEN * sizeof(float));

#ifndef INK_FREESTANDING
  if (getenv("INK_MOE_SF4_STATS")) {
    int nsf4 = 0, nsk = 0, nother = 0;
    for (e = 0; e < INK_TOP_K; e++) {
      ink_expert_entry ent2;
      if (find_expert(ents, layer, route.idx[e], &ent2) != 0) continue;
      if (ent2.gu_code_id == (uint8_t)INK_SK_SF4) nsf4++;
      else if (ent2.gu_code_id == (uint8_t)INK_SK_S3_K || ent2.gu_code_id == (uint8_t)INK_SK_S4_K ||
               ent2.gu_code_id == (uint8_t)INK_SK_S5_K) nsk++;
      else nother++;
    }
    fprintf(stderr, "moe L%d sf4=%d sk=%d other=%d ids=", layer, nsf4, nsk, nother);
    for (e = 0; e < INK_TOP_K; e++) fprintf(stderr, "%d%s", route.idx[e], e+1<INK_TOP_K?",":"");
    fprintf(stderr, "\n");
  }
#endif

#ifndef INK_FREESTANDING
  /* MoE ablation flags — once per process (was: getenv every expert). */
  static int moe_flags_cached;
  static int moe_sf4_only, moe_skip_sf4, moe_no_sf4_fwht, moe_no_sk_fwht;
  static int moe_force_fwht, moe_no_sf4_swap, moe_sf4_interleave;
  static int moe_sf4_transpose, moe_sf4_swiglu, moe_sk_swiglu, moe_sk_swap;
  static int moe_sf4_tr_dn, moe_sf4_tr_gu, moe_no_sq_xd;
  static float moe_scale_mul, moe_sf4_w_mul, moe_situ_gcap, moe_situ_ucap;
  if (!moe_flags_cached) {
    const char *sc, *sw, *gc, *uc;
    moe_sf4_only = getenv("INK_MOE_SF4_ONLY") != NULL;
    moe_skip_sf4 = getenv("INK_MOE_SKIP_SF4") != NULL;
    moe_no_sf4_fwht = getenv("INK_MOE_NO_SF4_FWHT") != NULL;
    moe_no_sk_fwht = getenv("INK_MOE_NO_SK_FWHT") != NULL;
    moe_force_fwht = getenv("INK_MOE_FWHT") != NULL;
    moe_no_sf4_swap = getenv("INK_MOE_NO_SF4_SWAP") != NULL;
    moe_sf4_interleave = getenv("INK_MOE_SF4_INTERLEAVE") != NULL;
    moe_sf4_transpose = getenv("INK_MOE_SF4_TRANSPOSE") != NULL;
    moe_sf4_tr_dn = getenv("INK_MOE_SF4_TRANSPOSE_DN") != NULL;
    moe_sf4_tr_gu = getenv("INK_MOE_SF4_TRANSPOSE_GU") != NULL;
    moe_sf4_swiglu = getenv("INK_MOE_SF4_SWIGLU") != NULL;
    moe_sk_swiglu = getenv("INK_MOE_SK_SWIGLU") != NULL;
    moe_sk_swap = getenv("INK_MOE_SK_SWAP") != NULL;
    moe_no_sq_xd = getenv("INK_MOE_NO_SQ_XD") != NULL;
    moe_scale_mul = 1.0f;
    moe_sf4_w_mul = 1.0f;
    sc = getenv("INK_MOE_SCALE");
    if (sc && sc[0])
      moe_scale_mul = (float)atof(sc);
    sw = getenv("INK_MOE_SF4_W");
    if (sw && sw[0])
      moe_sf4_w_mul = (float)atof(sw);
    moe_situ_gcap = 4.0f;
    moe_situ_ucap = 25.0f;
    gc = getenv("INK_SITU_GATE_CAP");
    uc = getenv("INK_SITU_UP_CAP");
    if (gc && gc[0])
      moe_situ_gcap = (float)atof(gc);
    if (uc && uc[0])
      moe_situ_ucap = (float)atof(uc);
    moe_flags_cached = 1;
  }
#define MOE_SF4_ONLY moe_sf4_only
#define MOE_SKIP_SF4 moe_skip_sf4
#define MOE_NO_SF4_FWHT moe_no_sf4_fwht
#define MOE_NO_SK_FWHT moe_no_sk_fwht
#define MOE_FORCE_FWHT moe_force_fwht
#define MOE_NO_SF4_SWAP moe_no_sf4_swap
#define MOE_SF4_INTERLEAVE moe_sf4_interleave
#define MOE_SF4_TRANSPOSE moe_sf4_transpose
#define MOE_SF4_TR_DN moe_sf4_tr_dn
#define MOE_SF4_TR_GU moe_sf4_tr_gu
#define MOE_SF4_SWIGLU moe_sf4_swiglu
#define MOE_SK_SWIGLU moe_sk_swiglu
#define MOE_SK_SWAP moe_sk_swap
#define MOE_NO_SQ_XD moe_no_sq_xd
#define MOE_SCALE_MUL moe_scale_mul
#define MOE_SF4_W_MUL moe_sf4_w_mul
#define MOE_SITU_GCAP moe_situ_gcap
#define MOE_SITU_UCAP moe_situ_ucap
#else
#define MOE_SF4_ONLY 0
#define MOE_SKIP_SF4 0
#define MOE_NO_SF4_FWHT 0
#define MOE_NO_SK_FWHT 0
#define MOE_FORCE_FWHT 0
#define MOE_NO_SF4_SWAP 0
#define MOE_SF4_INTERLEAVE 0
#define MOE_SF4_TRANSPOSE 0
#define MOE_SF4_TR_DN 0
#define MOE_SF4_TR_GU 0
#define MOE_SF4_SWIGLU 0
#define MOE_SK_SWIGLU 0
#define MOE_SK_SWAP 0
#define MOE_NO_SQ_XD 0
#define MOE_SCALE_MUL 1.0f
#define MOE_SF4_W_MUL 1.0f
#define MOE_SITU_GCAP 4.0f
#define MOE_SITU_UCAP 25.0f
#endif

  for (e = 0; e < INK_TOP_K; e++) {
    ink_expert_entry ent;
    const uint8_t *body;
    if (find_expert(ents, layer, route.idx[e], &ent) != 0) {
      rc = -5;
      goto done;
    }
    if (MOE_SF4_ONLY &&
        (ent.gu_code_id != (uint8_t)INK_SK_SF4 ||
         ent.dn_code_id != (uint8_t)INK_SK_SF4))
      continue;
    if (MOE_SKIP_SF4 && ent.gu_code_id == (uint8_t)INK_SK_SF4 &&
        ent.dn_code_id == (uint8_t)INK_SK_SF4)
      continue;
    if (ent.body_offset + ent.body_bytes > s4->byte_length) {
      rc = -6;
      goto done;
    }
    body = (const uint8_t *)pack->map + s4->file_offset + ent.body_offset;
    {
      const float *x_gu = xn;
      float xh[INK_HIDDEN];
      int sk = (ent.gu_code_id == (uint8_t)INK_SK_S3_K ||
                ent.gu_code_id == (uint8_t)INK_SK_S4_K ||
                ent.gu_code_id == (uint8_t)INK_SK_S5_K);
      float w = route.weight[e] * MOE_SCALE_MUL;
      int is_sf4 = (ent.gu_code_id == (uint8_t)INK_SK_SF4 &&
                    ent.dn_code_id == (uint8_t)INK_SK_SF4);
      if (is_sf4)
        w *= MOE_SF4_W_MUL;
      /* S*_K gate/up: s_xform=2 Hadamard. SQ-15 SF4 also needs FWHT on
       * activations (ablation: closes most of SKIP_SF4 gap @n=8). */
      {
        int do_fwht = sk || is_sf4;
        if (MOE_NO_SF4_FWHT && is_sf4)
          do_fwht = 0;
        if (MOE_NO_SK_FWHT && sk)
          do_fwht = 0;
        if (MOE_FORCE_FWHT)
          do_fwht = 1;
        if (do_fwht) {
          ink_fwht64_f32(xn, xh, (size_t)INK_HIDDEN);
          x_gu = xh;
        }
      }

      /* Fast path: fused SF4 dequant×gemv (no 30 Mo FP32 materialize / swap).
       * Fallback to full dequant when exotic ablations need the buffers. */
      if (is_sf4 && !MOE_SF4_INTERLEAVE && !MOE_SF4_TRANSPOSE &&
          !MOE_SF4_TR_DN && !MOE_SF4_TR_GU && !MOE_SF4_SWIGLU &&
          !MOE_NO_SF4_SWAP) {
        ink_expert_body_layout lay;
        ink_sf4_header hdr;
        float agu, dgu, adn, ddn;
        if (ink_expert_body_compute(INK_SK_SF4, INK_SK_SF4, INK_HIDDEN,
                                    INK_EXPERT_INTER, &lay) != 0 ||
            ink_sf4_header_parse(body, &hdr) != 0) {
          rc = -7;
          goto done;
        }
        agu = hdr.amax_gu;
        dgu = hdr.denom_gu;
        adn = hdr.amax_dn;
        ddn = hdr.denom_dn;
        if (dgu == 2688.0f)
          dgu = 4032.0f;
        if (ddn == 2688.0f)
          ddn = 4032.0f;
#ifndef INK_FREESTANDING
        if (getenv("INK_MOE_SF4_NOSCALE")) {
          agu = 1.0f;
          dgu = 1.0f;
          adn = 1.0f;
          ddn = 1.0f;
        } else if (getenv("INK_MOE_SF4_DENOM")) {
          float d = (float)atof(getenv("INK_MOE_SF4_DENOM"));
          if (d > 0.0f) {
            dgu = d;
            ddn = d;
          }
        }
#endif
        if (ink_sf4_expert_situ(body + lay.gu_offset,
                                lay.n_blk_gu * lay.blk_bytes_gu,
                                body + lay.dn_offset,
                                lay.n_blk_dn * lay.blk_bytes_dn, agu, dgu, adn,
                                ddn, x_gu, INK_HIDDEN, INK_EXPERT_INTER, w,
                                MOE_SITU_GCAP, MOE_SITU_UCAP, moe_y) != 0) {
          rc = -7;
          goto done;
        }
        continue;
      }

      /* Fast path S*_K: fused dequant×situ (gate||up + sq_xd on mid). */
      if (sk && !MOE_SK_SWAP && !MOE_SK_SWIGLU) {
        if (ink_sk_expert_situ(body, ent.body_bytes, (ink_sk_code)ent.gu_code_id,
                               (ink_sk_code)ent.dn_code_id, x_gu, INK_HIDDEN,
                               INK_EXPERT_INTER, w, MOE_SITU_GCAP, MOE_SITU_UCAP,
                               !MOE_NO_SQ_XD, moe_y) != 0) {
          rc = -7;
          goto done;
        }
        continue;
      }

      if (!gu || !dn) {
        gu = (float *)malloc(gu_w * sizeof(float));
        dn = (float *)malloc(dn_w * sizeof(float));
        if (!gu || !dn) {
          rc = -4;
          goto done;
        }
      }
      if (dequant_expert_body(body, ent.body_bytes, &ent, gu, dn, gu_w, dn_w) !=
          0) {
        rc = -7;
        goto done;
      }
      /* SF4 fused blob is up||gate (Strata/HF w13); S*_K stays gate||up.
       * INK_MOE_NO_SF4_SWAP skips the half-swap. INK_MOE_SF4_INTERLEAVE
       * rearranges blocked [gate|up] rows into [g0,u0,g1,u1,...]. */
#ifndef INK_FREESTANDING
      if (MOE_SK_SWAP && sk) {
        size_t half = (size_t)INK_EXPERT_INTER * (size_t)INK_HIDDEN;
        static float *swap_scratch;
        static size_t swap_n;
        if (!swap_scratch || swap_n < half) {
          free(swap_scratch);
          swap_scratch = (float *)malloc(half * sizeof(float));
          swap_n = swap_scratch ? half : 0;
        }
        if (swap_scratch) {
          memcpy(swap_scratch, gu, half * sizeof(float));
          memcpy(gu, gu + half, half * sizeof(float));
          memcpy(gu + half, swap_scratch, half * sizeof(float));
        }
      }
#endif
      if (ent.gu_code_id == (uint8_t)INK_SK_SF4) {
        size_t half = (size_t)INK_EXPERT_INTER * (size_t)INK_HIDDEN;
        if (!MOE_NO_SF4_SWAP) {
          static float *swap_scratch;
          static size_t swap_n;
          if (!swap_scratch || swap_n < half) {
            free(swap_scratch);
            swap_scratch = (float *)malloc(half * sizeof(float));
            swap_n = swap_scratch ? half : 0;
          }
          if (swap_scratch) {
            memcpy(swap_scratch, gu, half * sizeof(float));
            memcpy(gu, gu + half, half * sizeof(float));
            memcpy(gu + half, swap_scratch, half * sizeof(float));
          }
        }
        if (MOE_SF4_INTERLEAVE) {
          float *tmp = (float *)malloc(2 * half * sizeof(float));
          int ii;
          if (tmp) {
            for (ii = 0; ii < INK_EXPERT_INTER; ii++) {
              memcpy(tmp + (size_t)(2 * ii) * INK_HIDDEN,
                     gu + (size_t)ii * INK_HIDDEN,
                     (size_t)INK_HIDDEN * sizeof(float));
              memcpy(tmp + (size_t)(2 * ii + 1) * INK_HIDDEN,
                     gu + (size_t)(ii + INK_EXPERT_INTER) * INK_HIDDEN,
                     (size_t)INK_HIDDEN * sizeof(float));
            }
            memcpy(gu, tmp, 2 * half * sizeof(float));
            free(tmp);
          }
        }
        if (MOE_SF4_TRANSPOSE) {
          /* Interpret stored gu as [hidden, 2*inter] -> [2*inter, hidden]. */
          size_t rows = (size_t)(2 * INK_EXPERT_INTER);
          size_t cols = (size_t)INK_HIDDEN;
          float *tmp = (float *)malloc(rows * cols * sizeof(float));
          size_t r, c;
          if (tmp) {
            for (r = 0; r < rows; r++)
              for (c = 0; c < cols; c++)
                tmp[r * cols + c] = gu[c * rows + r];
            memcpy(gu, tmp, rows * cols * sizeof(float));
            free(tmp);
          }
          /* dn [inter, hidden] stored -> [hidden, inter] expected */
          rows = (size_t)INK_HIDDEN;
          cols = (size_t)INK_EXPERT_INTER;
          tmp = (float *)malloc(rows * cols * sizeof(float));
          if (tmp) {
            for (r = 0; r < rows; r++)
              for (c = 0; c < cols; c++)
                tmp[r * cols + c] = dn[c * rows + r];
            memcpy(dn, tmp, rows * cols * sizeof(float));
            free(tmp);
          }
        }
        if (MOE_SF4_TR_DN) {
          size_t rows = (size_t)INK_HIDDEN;
          size_t cols = (size_t)INK_EXPERT_INTER;
          size_t r, c;
          float *tmp = (float *)malloc(rows * cols * sizeof(float));
          if (tmp) {
            for (r = 0; r < rows; r++)
              for (c = 0; c < cols; c++)
                tmp[r * cols + c] = dn[c * rows + r];
            memcpy(dn, tmp, rows * cols * sizeof(float));
            free(tmp);
          }
        }
        if (MOE_SF4_TR_GU) {
          size_t rows = (size_t)(2 * INK_EXPERT_INTER);
          size_t cols = (size_t)INK_HIDDEN;
          size_t r, c;
          float *tmp = (float *)malloc(rows * cols * sizeof(float));
          if (tmp) {
            for (r = 0; r < rows; r++)
              for (c = 0; c < cols; c++)
                tmp[r * cols + c] = gu[c * rows + r];
            memcpy(gu, tmp, rows * cols * sizeof(float));
            free(tmp);
          }
        }
      }
      if (MOE_SF4_SWIGLU && ent.gu_code_id == (uint8_t)INK_SK_SF4)
        ink_expert_swiglu(x_gu, INK_HIDDEN, INK_EXPERT_INTER, gu, dn, w, moe_y);
      else if (MOE_SK_SWIGLU && sk)
        ink_expert_swiglu(x_gu, INK_HIDDEN, INK_EXPERT_INTER, gu, dn, w, moe_y);
      else {
        ink_expert_situ(x_gu, INK_HIDDEN, INK_EXPERT_INTER, gu, dn, w,
                        MOE_SITU_GCAP, MOE_SITU_UCAP, moe_y);
      }
    }
  }
  rc = 0;

done:
  /* Reverse alloc order — freestanding ink_fs_free is LIFO bump-only.
   * rank_map ents are process-cached (ensure_rank_ents); do not free here. */
  free(dn);
  free(gu);
  free(logits);
  return rc;
}

#undef MOE_SF4_ONLY
#undef MOE_SKIP_SF4
#undef MOE_NO_SF4_FWHT
#undef MOE_NO_SK_FWHT
#undef MOE_FORCE_FWHT
#undef MOE_NO_SF4_SWAP
#undef MOE_SF4_INTERLEAVE
#undef MOE_SF4_TRANSPOSE
#undef MOE_SF4_TR_DN
#undef MOE_SF4_TR_GU
#undef MOE_SF4_SWIGLU
#undef MOE_SK_SWIGLU
#undef MOE_SK_SWAP
#undef MOE_NO_SQ_XD
#undef MOE_SCALE_MUL
#undef MOE_SF4_W_MUL
#undef MOE_SITU_GCAP
#undef MOE_SITU_UCAP

int ink_embed_token(const ink_pack *pack, const char *manifest_json, size_t man_n,
                    int token_id, float *x_out) {
  size_t n = 0;
  const unsigned char *emb;
  const float *scales, *enorm;
  const int8_t *qs;
  float s, tmp[INK_HIDDEN];
  int i;
  if (!pack || !manifest_json || !x_out || token_id < 0)
    return -1;
  emb = (const unsigned char *)trunk_blob(pack, manifest_json, man_n,
                                          "model.llm.embed.weight", &n);
  if (!emb || n < (size_t)INK_VOCAB * 4u + (size_t)INK_VOCAB * INK_HIDDEN)
    return -2;
  scales = (const float *)emb;
  qs = (const int8_t *)(emb + (size_t)INK_VOCAB * 4u);
  if (token_id >= INK_VOCAB)
    return -3;
  s = scales[token_id];
  qs += (size_t)token_id * INK_HIDDEN;
  for (i = 0; i < INK_HIDDEN; i++)
    tmp[i] = (float)qs[i] * s;
  enorm = (const float *)trunk_blob(pack, manifest_json, man_n,
                                    "model.llm.embed_norm.weight", &n);
  if (enorm && n >= (size_t)INK_HIDDEN * sizeof(float))
    ink_rmsnorm(tmp, enorm, INK_HIDDEN, 1e-6f, x_out);
  else
    memcpy(x_out, tmp, (size_t)INK_HIDDEN * sizeof(float));
  return 0;
}

int ink_unembed_logits(const ink_pack *pack, const char *manifest_json,
                       size_t man_n, const float *x, int row0, int n_rows,
                       float *logits_out, float *scratch_row) {
  size_t n = 0;
  const uint8_t *W;
  const float *fnorm;
  float xn[INK_HIDDEN];
  const float *x_use = x;
  if (!pack || !manifest_json || !x || !logits_out || !scratch_row)
    return -1;
  fnorm = (const float *)trunk_blob(pack, manifest_json, man_n,
                                    "model.llm.norm.weight", &n);
#ifndef INK_FREESTANDING
  if (getenv("INK_SKIP_FINAL_NORM"))
    fnorm = NULL;
#endif
  if (fnorm && n >= (size_t)INK_HIDDEN * sizeof(float)) {
    ink_rmsnorm(x, fnorm, INK_HIDDEN, 1e-6f, xn);
    x_use = xn;
  }
  W = (const uint8_t *)trunk_blob(pack, manifest_json, man_n,
                                  "model.llm.unembed.weight", &n);
  if (!W)
    return -2;
  {
    float cap = (float)INK_LOGIT_SOFTCAP;
#ifndef INK_FREESTANDING
    if (getenv("INK_NO_SOFTCAP"))
      cap = 0.0f;
#endif
    return ink_unembed_s6_rows(W, n, INK_VOCAB, INK_HIDDEN, x_use, row0, n_rows,
                               logits_out, cap, scratch_row);
  }
}

#define INK_QK_CLIP 22.627417f
#define INK_REL_CLIP 8.0f
#define INK_ATTN_RES_BLOCK 6
#define INK_ATTN_RES_BANK 8
#define INK_LOOP_RANK 64
#define INK_SCONV_SCALE 0.4472136f /* 1/sqrt(5) */

size_t ink_kv_sconv_bytes(void) {
  return (size_t)INK_N_LAYER * (size_t)INK_LOOP_PASSES * 2ull * 3ull *
         (size_t)INK_KV_DIM * sizeof(float);
}

size_t ink_post_sconv_bytes(void) {
  return (size_t)INK_N_LAYER * (size_t)INK_LOOP_PASSES * 2ull * 3ull *
         (size_t)INK_HIDDEN * sizeof(float);
}

static float *post_sconv_slot(float *base, int layer, int pass, int is_mlp) {
  size_t stride = 3ull * (size_t)INK_HIDDEN;
  size_t idx =
      ((size_t)layer * (size_t)INK_LOOP_PASSES + (size_t)pass) * 2ull +
      (size_t)is_mlp;
  return base + idx * stride;
}

static int layer_is_local(int layer);

/* is_mlp: 0=attn_sconv, 1=mlp_sconv. layer for optional LOCAL mode.
 * Modes: INK_SCONV_MODE, or INK_ATTN_SCONV_MODE / INK_MLP_SCONV_MODE;
 * INK_SCONV_MODE_LOCAL=f applies only when layer_is_local(layer). */
static void hidden_sconv_res(const float *w, float *x, float *state, float *tmp,
                             int is_mlp, int layer) {
  int i;
  float scale = INK_SCONV_SCALE;
  int mode = 0; /* 0: (x+conv)*s  1: conv only *s  2: (x+conv)  3: x*s + conv */
  int force_rev = 0;
  if (!w || !x || !state || !tmp)
    return;
#ifndef INK_FREESTANDING
  {
    static int cached_mode = -1, cached_attn = -2, cached_mlp = -2;
    static int cached_local = -2;
    static float cached_scale = -1.0f;
    static int cached_rev = 0;
    if (cached_mode < 0) {
      const char *m = getenv("INK_SCONV_MODE");
      const char *ma = getenv("INK_ATTN_SCONV_MODE");
      const char *mm = getenv("INK_MLP_SCONV_MODE");
      const char *ml = getenv("INK_SCONV_MODE_LOCAL");
      cached_mode = (m && m[0]) ? atoi(m) : 0;
      cached_attn = (ma && ma[0]) ? atoi(ma) : -1;
      cached_mlp = (mm && mm[0]) ? atoi(mm) : -1;
      cached_local = (ml && ml[0]) ? atoi(ml) : -1;
      cached_scale = getenv("INK_SCONV_NOSCALE") ? 1.0f : INK_SCONV_SCALE;
      cached_rev = getenv("INK_POST_SCONV_REVERSE") ? 1 : 0;
    }
    if (is_mlp && cached_mlp >= 0)
      mode = cached_mlp;
    else if (!is_mlp && cached_attn >= 0)
      mode = cached_attn;
    else if (cached_local >= 0 && layer_is_local(layer))
      mode = cached_local;
    else
      mode = cached_mode;
    scale = cached_scale;
    force_rev = cached_rev;
  }
#endif
  (void)is_mlp;
  (void)layer;
  ink_sconv_step_ex(w, INK_HIDDEN, x, state, tmp, force_rev);
#ifndef INK_FREESTANDING
  /* Soft residual keep: x' = (a*x + conv)*s. a=1≡mode0, a=0≡mode1.
   * INK_SCONV_X_COEF=a ; optional INK_SCONV_X_COEF_LOCAL=1 (local only);
   * INK_SCONV_X_COEF_ATTN / _MLP override per path when set. */
  {
    const char *xc = NULL;
    int apply = 1;
    if (is_mlp && getenv("INK_SCONV_X_COEF_MLP"))
      xc = getenv("INK_SCONV_X_COEF_MLP");
    else if (!is_mlp && getenv("INK_SCONV_X_COEF_ATTN"))
      xc = getenv("INK_SCONV_X_COEF_ATTN");
    else if (getenv("INK_SCONV_X_COEF"))
      xc = getenv("INK_SCONV_X_COEF");
    else
      apply = 0;
    if (apply && getenv("INK_SCONV_X_COEF_LOCAL") && !layer_is_local(layer))
      apply = 0;
    if (apply && xc && xc[0]) {
      float a = (float)atof(xc);
      for (i = 0; i < INK_HIDDEN; i++)
        x[i] = (a * x[i] + tmp[i]) * scale;
      return;
    }
  }
#endif
  for (i = 0; i < INK_HIDDEN; i++) {
    if (mode == 1)
      x[i] = tmp[i] * scale;
    else if (mode == 2)
      x[i] = x[i] + tmp[i];
    else if (mode == 3)
      x[i] = x[i] * scale + tmp[i];
    else
      x[i] = (x[i] + tmp[i]) * scale;
  }
}

static int layer_is_local(int layer) {
  return !(layer == 5 || layer == 11 || layer == 17 || layer == 23);
}

#ifndef INK_FREESTANDING
/* Host dumps skip SWA by default; INK_DUMP_LOCAL=1 includes local layers. */
static int dump_attn_layer_ok(int layer) {
  return !layer_is_local(layer) || getenv("INK_DUMP_LOCAL") != NULL;
}
#endif

static float ink_tanhf(float x) {
  float e2;
  if (x > 5.0f)
    return 1.0f;
  if (x < -5.0f)
    return -1.0f;
  e2 = ink_expf(2.0f * x);
  return (e2 - 1.0f) / (e2 + 1.0f);
}

static void f32_gemv(const float *W, int rows, int cols, const float *x,
                     float *y) {
  int r;
  for (r = 0; r < rows; r++) {
    const float *row = W + (size_t)r * (size_t)cols;
    y[r] = ink_dot_f32(row, x, (size_t)cols);
  }
}

/* (1-forget)*cur + gain*msg ; down:[64,4608] gain/forget:[2304,64] */
static int loop_control(const float *cur, const float *msg, const float *down,
                        const float *gain_w, const float *forget_w, float *out,
                        float *scratch64, float *scratch_cat,
                        float *rn_cur, float *rn_msg) {
  int i;
  if (!cur || !msg || !down || !gain_w || !forget_w || !out)
    return -1;
#ifndef INK_FREESTANDING
  if (getenv("INK_CTRL_JOINT_NORM")) {
    memcpy(scratch_cat, cur, (size_t)INK_HIDDEN * sizeof(float));
    memcpy(scratch_cat + INK_HIDDEN, msg, (size_t)INK_HIDDEN * sizeof(float));
    ink_rmsnorm(scratch_cat, NULL, 2 * INK_HIDDEN, 1e-6f, scratch_cat);
  } else
#endif
  {
    ink_rmsnorm(cur, NULL, INK_HIDDEN, 1e-6f, rn_cur);
    ink_rmsnorm(msg, NULL, INK_HIDDEN, 1e-6f, rn_msg);
    memcpy(scratch_cat, rn_cur, (size_t)INK_HIDDEN * sizeof(float));
    memcpy(scratch_cat + INK_HIDDEN, rn_msg, (size_t)INK_HIDDEN * sizeof(float));
  }
  f32_gemv(down, INK_LOOP_RANK, 2 * INK_HIDDEN, scratch_cat, scratch64);
#ifndef INK_FREESTANDING
  int gain_t = getenv("INK_CTRL_GAIN_T") != NULL;
#else
  int gain_t = 0;
#endif
  for (i = 0; i < INK_HIDDEN; i++) {
    float g = 0.0f, f = 0.0f;
    int r;
    if (!gain_t) {
      const float *grow = gain_w + (size_t)i * INK_LOOP_RANK;
      const float *frow = forget_w + (size_t)i * INK_LOOP_RANK;
      for (r = 0; r < INK_LOOP_RANK; r++) {
        g += grow[r] * scratch64[r];
        f += frow[r] * scratch64[r];
      }
    } else {
      for (r = 0; r < INK_LOOP_RANK; r++) {
        g += gain_w[(size_t)r * INK_HIDDEN + i] * scratch64[r];
        f += forget_w[(size_t)r * INK_HIDDEN + i] * scratch64[r];
      }
    }
    g = ink_tanhf(g);
    f = ink_tanhf(f);
#ifndef INK_FREESTANDING
    {
      const char *cs = getenv("INK_CTRL_SCALE");
      if (cs && cs[0]) {
        float s = (float)atof(cs);
        g *= s;
        f *= s;
      }
    }
    if (getenv("INK_CTRL_SWAP_GF")) {
      float tmp = g;
      g = f;
      f = tmp;
    }
    if (getenv("INK_CTRL_NORM_OUT"))
      out[i] = (1.0f - f) * rn_cur[i] + g * rn_msg[i];
    else
#endif
      out[i] = (1.0f - f) * cur[i] + g * msg[i];
  }
  return 0;
}

static float *kv_sconv_slot(float *base, int layer, int pass, int is_v) {
  size_t stride = 3ull * (size_t)INK_KV_DIM;
  size_t idx =
      ((size_t)layer * (size_t)INK_LOOP_PASSES + (size_t)pass) * 2ull +
      (size_t)is_v;
  return base + idx * stride;
}

static void kv_sconv_apply(const float *w, float *x, float *state, float *tmp) {
  int i;
  int force_rev = 0;
  if (!w || !x || !state || !tmp)
    return;
#ifndef INK_FREESTANDING
  {
    static int cached_kv_rev = -1;
    if (cached_kv_rev < 0)
      cached_kv_rev = getenv("INK_KV_SCONV_REVERSE") ? 1 : 0;
    force_rev = cached_kv_rev;
  }
#endif
  ink_sconv_step_ex(w, INK_KV_DIM, x, state, tmp, force_rev);
  for (i = 0; i < INK_KV_DIM; i++)
    x[i] = (x[i] + tmp[i]) * INK_SCONV_SCALE;
}

/* Q8_ROW or BF16 (global layers use BF16 for wq/wo/gate).
 * Must discriminate by exact wire size: BF16 bytes (2*rows*cols) also satisfy
 * the Q8 minimum (4*rows+rows*cols), so trying Q8 first mis-decodes BF16. */
static int gemv_q_or_bf16(const uint8_t *W, size_t bytes, int rows, int cols,
                          const float *x, float *y) {
  size_t bf16_need = (size_t)rows * (size_t)cols * 2u;
  size_t q8_need = (size_t)rows * 4u + (size_t)rows * (size_t)cols;
  if (bytes == bf16_need)
    return ink_bf16_gemv(W, bytes, rows, cols, x, y);
  if (bytes == q8_need || (bytes >= q8_need && bytes != bf16_need))
    return ink_q8row_gemv(W, bytes, rows, cols, x, y);
  if (bytes >= bf16_need)
    return ink_bf16_gemv(W, bytes, rows, cols, x, y);
  return -1;
}

/* Global-layer dynamic K/V short conv: static_w[4,C] + dyn taps per KV head.
 * Quartz: (u+conv)/sqrt(9) with dyn; static [4,C] oldest-first (tap3=curr);
 * dyn from weight_proj is head-major [h][lag] with lag0=curr.
 *
 * Default = HF (lag0=curr on static_w[4,C] + head-major dyn). Pack SQ-15
 * static_w is lag0=current; hybrid (ggml tap3=curr) under-aligns K/V vs Strata.
 * Legacy tap-major dyn destroyed K heads 2/3/7 vs Strata at L5 pos0.
 * Ablations (host):
 *   INK_DYN_SCONV_OLD    — legacy tap-major dyn (pre-fix)
 *   INK_DYN_SCONV_HF     — explicit alias of default
 *   INK_DYN_SCONV_HYBRID — ggml static tap3=curr + head-major dyn
 *   INK_DYN_SCONV_LLAMA  — ggml static + dyn tap-major
 *   INK_DYN_SCONV_LAG0   — lag0=curr static + dyn tap-major
 *   INK_DYN_SCONV_STATE_REV — with HF/hybrid/lag0: read state oldest-first
 *       (lag1→state[0]) instead of newest-first (lag1→state[2]); diagnostic. */
static void kv_sconv_dynamic(const float *static_w, const float *dyn32,
                             float *x, float *state, float *tmp) {
  int c, lag, h;
  const float inv = 1.0f / 3.0f; /* 1/sqrt(2*4+1) */
  int mode = 1; /* default HF — pack static_w lag0=curr */
  int state_rev = 0;
  if (!static_w || !dyn32 || !x || !state || !tmp)
    return;
#ifndef INK_FREESTANDING
  /* Ablation mode once (was: getenv every c×token×layer). */
  {
    static int cached = -1;
    static int rev_cached = -1;
    if (cached < 0) {
      if (getenv("INK_DYN_SCONV_OLD"))
        cached = 0;
      else if (getenv("INK_DYN_SCONV_HF"))
        cached = 1;
      else if (getenv("INK_DYN_SCONV_HYBRID"))
        cached = 2;
      else if (getenv("INK_DYN_SCONV_LLAMA"))
        cached = 3;
      else if (getenv("INK_DYN_SCONV_LAG0"))
        cached = 4;
      else
        cached = 1; /* pack-faithful HF */
      rev_cached = getenv("INK_DYN_SCONV_STATE_REV") ? 1 : 0;
    }
    mode = cached;
    state_rev = rev_cached;
  }
#endif
  for (c = 0; c < INK_KV_DIM; c++) {
    float acc = 0.0f;
    h = c / INK_HEAD_DIM;
    if (mode == 0) {
      /* Legacy: dyn tap-major (NO-GO vs Strata K at pos0). */
      int t;
      for (t = 0; t < 3; t++) {
        float wt = static_w[(size_t)t * INK_KV_DIM + c] +
                   dyn32[t * INK_N_HEAD_KV + h];
        acc += wt * state[(size_t)t * INK_KV_DIM + c];
      }
      {
        float wt =
            static_w[3 * INK_KV_DIM + c] + dyn32[3 * INK_N_HEAD_KV + h];
        acc += wt * x[c];
      }
    } else {
      for (lag = 0; lag < 4; lag++) {
        int st;
        float dwt;
        float src;
        if (lag == 0)
          src = x[c];
        else if (state_rev)
          src = state[(size_t)(lag - 1) * INK_KV_DIM + c]; /* oldest-first */
        else
          src = state[(size_t)(3 - lag) * INK_KV_DIM + c]; /* newest-first */
        if (mode == 1) {
          st = lag; /* HF: static also lag0=curr */
          dwt = dyn32[(size_t)h * INK_SCONV_TAPS + lag];
        } else if (mode == 2) {
          st = 3 - lag; /* ggml/quartz static, tap3=curr */
          dwt = dyn32[(size_t)h * INK_SCONV_TAPS + lag];
        } else if (mode == 3) {
          st = 3 - lag;
          dwt = dyn32[lag * INK_N_HEAD_KV + h];
        } else {
          st = lag;
          dwt = dyn32[lag * INK_N_HEAD_KV + h];
        }
        acc += (static_w[(size_t)st * INK_KV_DIM + c] + dwt) * src;
      }
    }
    tmp[c] = (x[c] + acc) * inv;
  }
  memmove(state, state + INK_KV_DIM, (size_t)2 * INK_KV_DIM * sizeof(float));
  memcpy(state + 2 * INK_KV_DIM, x, (size_t)INK_KV_DIM * sizeof(float));
  memcpy(x, tmp, (size_t)INK_KV_DIM * sizeof(float));
}

static float log_scale_tau(int pos) {
  float r;
  if (pos < 0)
    pos = 0;
  r = ((float)pos + 1.0f) / 8192.0f;
  if (r < 1.0f)
    r = 1.0f;
  /* 1 + 0.1 * ln(r) — use log via series for freestanding-ish. */
  {
    float u = r - 1.0f;
    float ln = u - u * u / 2.0f + u * u * u / 3.0f;
    /* For large r use log2*ln2 via frexp-ish: clamp series domain. */
    if (r > 1.5f) {
      /* crude: ln(r) ≈ (r-1)/(r+1)*2 for moderate r */
      float z = (r - 1.0f) / (r + 1.0f);
      ln = 2.0f * (z + z * z * z / 3.0f + z * z * z * z * z / 5.0f);
    }
    return 1.0f + 0.1f * ln;
  }
}

static void fmt_num_suffix(char *buf, size_t cap, const char *pref, int n) {
  size_t i = 0, j;
  char num[8];
  int nd = 0, t = n;
  for (j = 0; pref[j] && i + 1 < cap; j++)
    buf[i++] = pref[j];
  if (t == 0)
    num[nd++] = '0';
  else {
    char rev[8];
    int r = 0;
    while (t && r < 7) {
      rev[r++] = (char)('0' + (t % 10));
      t /= 10;
    }
    while (r)
      num[nd++] = rev[--r];
  }
  for (j = 0; j < (size_t)nd && i + 1 < cap; j++)
    buf[i++] = num[j];
  buf[i] = 0;
}

/* Depth-attention mix over bank states + current (attn_res / mlp_res).
 * sn_scratch must hold (INK_ATTN_RES_BANK+1)*INK_HIDDEN floats (not on stack —
 * guest stack used to be 64KiB and this alone is ~81KiB). */
/* use_raw: 0 = quartz (values=Sn), 1 = weighted sum of pre-norm states. */
static void attn_res_mix_ex(const float *bank, int n_bank, const float *cur,
                            const float *query, float *out, float *sn_scratch,
                            int use_raw) {
  float score[INK_ATTN_RES_BANK + 1];
  float *sn = sn_scratch;
  float max_s, sum, inv_sqrt;
  int i, j, n;
  if (!cur || !out)
    return;
  if (!query || n_bank < 0 || !sn) {
    memcpy(out, cur, (size_t)INK_HIDDEN * sizeof(float));
    return;
  }
  if (n_bank > INK_ATTN_RES_BANK)
    n_bank = INK_ATTN_RES_BANK;
  n = n_bank + 1;
  inv_sqrt = 1.0f / ink_sqrtf((float)INK_HIDDEN);
#ifndef INK_FREESTANDING
  int bank_rev = getenv("INK_MIX_BANK_REV") != NULL;
#else
  int bank_rev = 0;
#endif
  for (i = 0; i < n_bank; i++) {
    int src = bank_rev ? (n_bank - 1 - i) : i;
    ink_rmsnorm(bank + (size_t)src * INK_HIDDEN, NULL, INK_HIDDEN, 1e-6f,
                sn + (size_t)i * INK_HIDDEN);
  }
  ink_rmsnorm(cur, NULL, INK_HIDDEN, 1e-6f, sn + (size_t)n_bank * INK_HIDDEN);
  max_s = -1e30f;
  for (i = 0; i < n; i++) {
    float s = 0.0f;
    const float *row = sn + (size_t)i * INK_HIDDEN;
    for (j = 0; j < INK_HIDDEN; j++)
      s += row[j] * query[j];
    s *= inv_sqrt;
    score[i] = s;
    if (s > max_s)
      max_s = s;
  }
  sum = 0.0f;
  for (i = 0; i < n; i++) {
    score[i] = ink_expf(score[i] - max_s);
    sum += score[i];
  }
  if (sum < 1e-20f)
    sum = 1e-20f;
#ifndef INK_FREESTANDING
  if (getenv("INK_DUMP_MIX_W") && n_bank >= 3) {
    fprintf(stderr, "mix_w n_bank=%d", n_bank);
    for (i = 0; i < n; i++)
      fprintf(stderr, " w%d=%.4f", i, score[i] / sum);
    fprintf(stderr, "\n");
  }
#endif
  memset(out, 0, (size_t)INK_HIDDEN * sizeof(float));
  for (i = 0; i < n; i++) {
    float w = score[i] / sum;
    const float *row;
    if (use_raw) {
      if (i < n_bank) {
        int src = bank_rev ? (n_bank - 1 - i) : i;
        row = bank + (size_t)src * INK_HIDDEN;
      } else
        row = cur;
    } else
      row = sn + (size_t)i * INK_HIDDEN;
    for (j = 0; j < INK_HIDDEN; j++)
      out[j] += w * row[j];
  }
}

int ink_forward_48_kv(const ink_pack *pack, const char *manifest_json,
                      size_t man_n, ink_arena *arena, ink_kv_store *kv,
                      float *kv_sconv, float *post_sconv, int pos,
                      const float *x_in, float *x_out, ink_forward_stats *st) {
  float *x, *tmp, *moe_y, *xn, *mix, *prelude;
  float *q, *k, *v, *attn_y, *attn_h, *r_all, *sink, *gate, *bank;
  float *prev_bank, *prev_out, *msg_q, *msg_k, *msg_v, *msg_mlp;
  float *in_q, *in_k, *in_v, *k_tmp;
  float *g64, *cat, *rn_a, *rn_b, *sn_scratch;
  float *prelude_bank, *inp_sa, *core_v1, *core_v2;
  int visit, layer, pass, n_bank = 0, prev_n_bank = 0;
  int prelude_n_bank = 0, prelude_saved = 0, have_core_v1 = 0, have_core_v2 = 0;
  char name[160];
  size_t n = 0, wq_n = 0, wk_n = 0, wv_n = 0, wo_n = 0, wr_n = 0, wg_n = 0;
  const float *wnorm, *wsconv, *wsink, *wrel, *mlp_norm, *wk_sconv, *wv_sconv;
  const float *q_clip_scale, *r_clip_scale, *aq, *mq;
  const float *cp_q, *cp_kv;
  const uint8_t *wq, *wk, *wv, *wo, *wr, *wgate;
  double l2 = 0.0;
  int i;
  size_t mark0, cp_n = 0;

  if (!pack || !manifest_json || !arena || !x_in || !x_out || !st)
    return -1;
  memset(st, 0, sizeof(*st));
  ink_enable_ftz_daz();
  mark0 = arena->used;
  x = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  tmp = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  xn = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  moe_y = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  q = (float *)ink_arena_alloc(arena, INK_Q_DIM * sizeof(float), 64);
  k = (float *)ink_arena_alloc(arena, INK_KV_DIM * sizeof(float), 64);
  v = (float *)ink_arena_alloc(arena, INK_KV_DIM * sizeof(float), 64);
  k_tmp = (float *)ink_arena_alloc(arena, INK_KV_DIM * sizeof(float), 64);
  attn_y = (float *)ink_arena_alloc(arena, INK_Q_DIM * sizeof(float), 64);
  attn_h = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  r_all = (float *)ink_arena_alloc(
      arena, (size_t)INK_N_HEAD_Q * INK_D_REL * sizeof(float), 64);
  sink = (float *)ink_arena_alloc(arena, (size_t)INK_N_HEAD_Q * sizeof(float),
                                  64);
  gate = (float *)ink_arena_alloc(arena, INK_Q_DIM * sizeof(float), 64);
  mix = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  prelude = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  bank = (float *)ink_arena_alloc(
      arena, (size_t)INK_ATTN_RES_BANK * INK_HIDDEN * sizeof(float), 64);
  prev_bank = (float *)ink_arena_alloc(
      arena, (size_t)INK_ATTN_RES_BANK * INK_HIDDEN * sizeof(float), 64);
  prev_out = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  msg_q = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  msg_k = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  msg_v = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  msg_mlp = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  in_q = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  in_k = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  in_v = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  g64 = (float *)ink_arena_alloc(arena, INK_LOOP_RANK * sizeof(float), 64);
  cat = (float *)ink_arena_alloc(arena, 2 * INK_HIDDEN * sizeof(float), 64);
  rn_a = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  rn_b = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  sn_scratch = (float *)ink_arena_alloc(
      arena, (size_t)(INK_ATTN_RES_BANK + 1) * INK_HIDDEN * sizeof(float), 64);
  prelude_bank = (float *)ink_arena_alloc(
      arena, (size_t)INK_ATTN_RES_BANK * INK_HIDDEN * sizeof(float), 64);
  inp_sa = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  core_v1 = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  core_v2 = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
  if (!x || !tmp || !xn || !moe_y || !q || !k || !v || !k_tmp || !attn_y ||
      !attn_h || !r_all || !sink || !gate || !mix || !prelude || !bank ||
      !prev_bank || !prev_out || !msg_q || !msg_k || !msg_v || !msg_mlp ||
      !in_q || !in_k || !in_v || !g64 || !cat || !rn_a || !rn_b || !sn_scratch ||
      !prelude_bank || !inp_sa || !core_v1 || !core_v2)
    return -2;
  memcpy(x, x_in, INK_HIDDEN * sizeof(float));
  cp_q = (const float *)trunk_blob(pack, manifest_json, man_n,
                                   "model.llm.middle_cycle_cross_pass_queries",
                                   &cp_n);
  cp_kv = (const float *)trunk_blob(
      pack, manifest_json, man_n, "model.llm.middle_cycle_cross_pass_kv_queries",
      &cp_n);

#ifndef INK_FREESTANDING
  /* INK_PROBE_LAYER=<pos> : after each visit (+ OUTQ), print 2140/220/63. */
  int probe_pos = -1;
  float *probe_scr = NULL;
  int dump_prelude = 0;
  {
    const char *pl = getenv("INK_PROBE_LAYER");
    const char *dp = getenv("INK_DUMP_PRELUDE_SUBLAYERS");
    if (pl && pl[0]) {
      probe_pos = atoi(pl);
      probe_scr = (float *)ink_arena_alloc(arena, INK_HIDDEN * sizeof(float), 64);
    }
    if (dp && dp[0]) {
      const char *p = dp;
      while (*p) {
        if (atoi(p) == pos) {
          dump_prelude = 1;
          break;
        }
        while (*p && *p != ',')
          p++;
        if (*p == ',')
          p++;
      }
    }
    if (dump_prelude) {
      char path[160];
      FILE *f;
      snprintf(path, sizeof(path), "/tmp/fs_prelude_p%d_embed.f32", pos);
      f = fopen(path, "wb");
      if (f) {
        fwrite(x, sizeof(float), (size_t)INK_HIDDEN, f);
        fclose(f);
      }
    }
  }
#endif

  for (visit = 0; visit < INK_LAYER_VISITS; visit++) {
    int block_start;
    size_t aq_n = 0, qn_n = 0, kn_n = 0, vn_n = 0, an_n = 0;
    if (visit_to_layer_pass(visit, &layer, &pass) != 0)
      return -3;

#ifndef INK_FREESTANDING
    /* Ablation: single core pass (skip loop restarts 1–2). */
    if (pass > 0 && getenv("INK_ONE_PASS")) {
      st->visits_ok++;
      continue;
    }
    /* Ablation: drop coda layers 18..23 (keep loop output). */
    if (layer >= INK_CODA_BEGIN && getenv("INK_SKIP_CODA")) {
      st->visits_ok++;
      continue;
    }
    /* Ablation: skip one physical layer (attn+MoE).
     * INK_SKIP_LAYERS=22,23 for a CSV list. */
    if (getenv("INK_SKIP_LAYER") &&
        atoi(getenv("INK_SKIP_LAYER")) == layer) {
      st->visits_ok++;
      continue;
    }
    if (getenv("INK_SKIP_LAYERS")) {
      const char *p = getenv("INK_SKIP_LAYERS");
      int skip = 0;
      while (p && *p) {
        int v = atoi(p);
        if (v == layer) {
          skip = 1;
          break;
        }
        while (*p && *p != ',')
          p++;
        if (*p == ',')
          p++;
      }
      if (skip) {
        st->visits_ok++;
        continue;
      }
    }
#endif

    /* Snapshot post-prelude (after layers 0..5) before first core visit. */
    if (layer == INK_CORE_BEGIN && pass == 0 && !prelude_saved) {
      memcpy(prelude, x, INK_HIDDEN * sizeof(float));
      if (n_bank > 0)
        memcpy(prelude_bank, bank,
               (size_t)n_bank * INK_HIDDEN * sizeof(float));
      prelude_n_bank = n_bank;
      prelude_saved = 1;
    }

    /* Loop passes 1–2 restart from prelude + its attn_res blocks. */
    if (layer == INK_CORE_BEGIN && (pass == 1 || pass == 2)) {
      memcpy(x, prelude, INK_HIDDEN * sizeof(float));
      if (prelude_n_bank > 0)
        memcpy(bank, prelude_bank,
               (size_t)prelude_n_bank * INK_HIDDEN * sizeof(float));
      n_bank = prelude_n_bank;
      have_core_v1 = 0; have_core_v2 = 0;
    }

    /* llama.cpp: mix uses cur BEFORE push; push inpSA after attention. */
    block_start = ((layer % INK_ATTN_RES_BLOCK) == 0);
    memcpy(inp_sa, x, (size_t)INK_HIDDEN * sizeof(float));

    /* attn_res mix → Q/K/V inputs (some layers have 3 query rows).
     * HF: attn_queries.{i} → layers.{i+1} (Inkling2IndexOffsetWeightRename
     * offset=1). Layer 0 has no attention_input. mlp_queries stay 1:1.
     * Ablation: INK_ATTN_Q_NO_OFFSET restores old 1:1 indexing. */
    aq = NULL;
    aq_n = 0;
    {
      int use_aq_offset = 1;
      int aq_idx;
#ifndef INK_FREESTANDING
      if (getenv("INK_ATTN_Q_NO_OFFSET"))
        use_aq_offset = 0;
#endif
      if (!use_aq_offset || layer > 0) {
        aq_idx = use_aq_offset ? (layer - 1) : layer;
        fmt_num_suffix(name, sizeof(name), "model.llm.attn_res.attn_queries.",
                       aq_idx);
        aq = (const float *)trunk_blob(pack, manifest_json, man_n, name, &aq_n);
      }
    }
    if (aq && aq_n >= 3ull * (size_t)INK_HIDDEN * sizeof(float)) {
      int pq = 0, pk = 1, pv = 2;
#ifndef INK_FREESTANDING
      const char *perm = getenv("INK_AQ3_PERM");
      if (perm && strlen(perm) >= 3) {
        pq = perm[0] - '0';
        pk = perm[1] - '0';
        pv = perm[2] - '0';
        if (pq < 0 || pq > 2) pq = 0;
        if (pk < 0 || pk > 2) pk = 1;
        if (pv < 0 || pv > 2) pv = 2;
      }
#endif
      {
        int raw_aq = 0;
#ifndef INK_FREESTANDING
        raw_aq = getenv("INK_MIX_RAW") || getenv("INK_MIX_RAW_AQ") ? 1 : 0;
#endif
        attn_res_mix_ex(bank, n_bank, x, aq + (size_t)pq * INK_HIDDEN, in_q,
                        sn_scratch, raw_aq);
        attn_res_mix_ex(bank, n_bank, x, aq + (size_t)pk * INK_HIDDEN, in_k,
                        sn_scratch, raw_aq);
#ifndef INK_FREESTANDING
        if (getenv("INK_V_FROM_X"))
          memcpy(in_v, x, (size_t)INK_HIDDEN * sizeof(float));
        else
#endif
          attn_res_mix_ex(bank, n_bank, x, aq + (size_t)pv * INK_HIDDEN, in_v,
                          sn_scratch, raw_aq);
      }
#ifndef INK_FREESTANDING
      if (getenv("INK_AQ3_SHARE")) {
        memcpy(in_k, in_q, (size_t)INK_HIDDEN * sizeof(float));
        memcpy(in_v, in_q, (size_t)INK_HIDDEN * sizeof(float));
      }
#endif
      memcpy(mix, in_q, (size_t)INK_HIDDEN * sizeof(float));
    } else if (aq && aq_n >= (size_t)INK_HIDDEN * sizeof(float)) {
      {
        int raw_aq = 0;
#ifndef INK_FREESTANDING
        raw_aq = getenv("INK_MIX_RAW") || getenv("INK_MIX_RAW_AQ") ? 1 : 0;
#endif
        attn_res_mix_ex(bank, n_bank, x, aq, mix, sn_scratch, raw_aq);
      }
      memcpy(in_q, mix, (size_t)INK_HIDDEN * sizeof(float));
      memcpy(in_k, mix, (size_t)INK_HIDDEN * sizeof(float));
      memcpy(in_v, mix, (size_t)INK_HIDDEN * sizeof(float));
    } else {
      memcpy(mix, x, (size_t)INK_HIDDEN * sizeof(float));
      memcpy(in_q, x, (size_t)INK_HIDDEN * sizeof(float));
      memcpy(in_k, x, (size_t)INK_HIDDEN * sizeof(float));
      memcpy(in_v, x, (size_t)INK_HIDDEN * sizeof(float));
    }

#ifndef INK_FREESTANDING
    /* Golden attn_res: bank + cur + post-mix Q/V (pre-ctrl / pre-input_norm). */
    if (getenv("INK_DUMP_ATTN_TENSORS") && getenv("INK_DUMP_ATTN_ALL") &&
        atoi(getenv("INK_DUMP_ATTN_TENSORS")) == pos && dump_attn_layer_ok(layer)) {
      char path[160];
      FILE *f;
      snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_cur.f32", layer, pass);
      f = fopen(path, "wb");
      if (f) {
        fwrite(x, sizeof(float), (size_t)INK_HIDDEN, f);
        fclose(f);
      }
      snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_bank.f32", layer, pass);
      f = fopen(path, "wb");
      if (f) {
        if (n_bank > 0)
          fwrite(bank, sizeof(float), (size_t)n_bank * (size_t)INK_HIDDEN, f);
        fclose(f);
      }
      snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_mixq.f32", layer, pass);
      f = fopen(path, "wb");
      if (f) {
        fwrite(in_q, sizeof(float), (size_t)INK_HIDDEN, f);
        fclose(f);
      }
      snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_mixv.f32", layer, pass);
      f = fopen(path, "wb");
      if (f) {
        fwrite(in_v, sizeof(float), (size_t)INK_HIDDEN, f);
        fclose(f);
      }
      fprintf(stderr, "attn_res_dump L=%02d pass=%d pos=%d n_bank=%d\n", layer,
              pass, pos, n_bank);
    }
#endif

    /* Cross-pass message + controllers (core layers, pass > 0).
     * HF checkpoint: two (2*num_loop_layers, H) tables, interleaved per core
     * layer as [Q,MLP] and [K,V] (Inkling2LoopMergeMessageQueries). Merged
     * order is Q,K,V,MLP. Ablations: INK_CTRL_PACK12 (blocked Q.. / MLP..),
     * INK_CTRL_SHARE (old physical-layer Q=FFN, K=V share). */
    if (pass > 0 && layer >= INK_CORE_BEGIN && layer < INK_CORE_END &&
        prev_n_bank > 0 && cp_q && cp_kv
#ifndef INK_FREESTANDING
        && !getenv("INK_SKIP_CTRL")
#endif
        ) {
      const float *qrow, *krow, *vrow, *frow;
      const float *cdn, *cg, *cf;
      int ci = layer - INK_CORE_BEGIN; /* 0..11 */
#ifndef INK_FREESTANDING
      if (getenv("INK_CTRL_SHARE")) {
        qrow = cp_q + (size_t)layer * INK_HIDDEN;
        krow = cp_kv + (size_t)layer * INK_HIDDEN;
        vrow = krow;
        frow = qrow;
      } else if (getenv("INK_CTRL_PACK12")) {
        qrow = cp_q + (size_t)ci * INK_HIDDEN;
        frow = cp_q + (size_t)(12 + ci) * INK_HIDDEN;
        krow = cp_kv + (size_t)ci * INK_HIDDEN;
        vrow = cp_kv + (size_t)(12 + ci) * INK_HIDDEN;
      } else
#endif
      {
        /* Interleaved: queries[2*ci]=Q, [2*ci+1]=MLP; kv same for K,V.
         * INK_CTRL_SWAP_QM / INK_CTRL_SWAP_KV flip pairs (ablation). */
        int q_i = 2 * ci, f_i = 2 * ci + 1, k_i = 2 * ci, v_i = 2 * ci + 1;
#ifndef INK_FREESTANDING
        if (getenv("INK_CTRL_SWAP_QM")) {
          q_i = 2 * ci + 1;
          f_i = 2 * ci;
        }
        if (getenv("INK_CTRL_SWAP_KV")) {
          k_i = 2 * ci + 1;
          v_i = 2 * ci;
        }
#endif
        qrow = cp_q + (size_t)q_i * INK_HIDDEN;
        frow = cp_q + (size_t)f_i * INK_HIDDEN;
        krow = cp_kv + (size_t)k_i * INK_HIDDEN;
        vrow = cp_kv + (size_t)v_i * INK_HIDDEN;
      }
#ifndef INK_FREESTANDING
      if (getenv("INK_CTRL_MSG_OUT")) {
        memcpy(msg_q, prev_out, (size_t)INK_HIDDEN * sizeof(float));
        memcpy(msg_k, prev_out, (size_t)INK_HIDDEN * sizeof(float));
        memcpy(msg_v, prev_out, (size_t)INK_HIDDEN * sizeof(float));
        memcpy(msg_mlp, prev_out, (size_t)INK_HIDDEN * sizeof(float));
      } else
#endif
      {
      {
        int raw_msg = 0;
#ifndef INK_FREESTANDING
        raw_msg = getenv("INK_MIX_RAW") || getenv("INK_MIX_RAW_MSG") ? 1 : 0;
#endif
        attn_res_mix_ex(prev_bank, prev_n_bank, prev_out, qrow, msg_q,
                        sn_scratch, raw_msg);
        attn_res_mix_ex(prev_bank, prev_n_bank, prev_out, krow, msg_k,
                        sn_scratch, raw_msg);
        attn_res_mix_ex(prev_bank, prev_n_bank, prev_out, vrow, msg_v,
                        sn_scratch, raw_msg);
        attn_res_mix_ex(prev_bank, prev_n_bank, prev_out, frow, msg_mlp,
                        sn_scratch, raw_msg);
      }
      }
#ifndef INK_FREESTANDING
      /* INK_CTRL_ONLY=q|k|v|mlp|qkv — isolate which gate hurts. */
      const char *only = getenv("INK_CTRL_ONLY");
      int do_q = 1, do_k = 1, do_v = 1;
      if (only) {
        do_q = do_k = do_v = 0;
        if (strcmp(only, "q") == 0)
          do_q = 1;
        else if (strcmp(only, "k") == 0)
          do_k = 1;
        else if (strcmp(only, "v") == 0)
          do_v = 1;
        else if (strcmp(only, "qkv") == 0 || strcmp(only, "attn") == 0)
          do_q = do_k = do_v = 1;
        /* only=mlp → none of QKV */
      }
#else
      int do_q = 1, do_k = 1, do_v = 1;
#endif
      if (do_q) {
        fmt_layer_tensor(name, sizeof(name), layer,
                         "controllers.attn.down_weight");
        cdn = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer,
                         "controllers.attn.gain_weight");
        cg = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer,
                         "controllers.attn.forget_weight");
        cf = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        if (cdn && cg && cf &&
            loop_control(in_q, msg_q, cdn, cg, cf, in_q, g64, cat, rn_a,
                         rn_b) == 0)
          st->layers_with_ctrl++;
      }
      if (do_k) {
        fmt_layer_tensor(name, sizeof(name), layer, "controllers.k.down_weight");
        cdn = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer, "controllers.k.gain_weight");
        cg = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer,
                         "controllers.k.forget_weight");
        cf = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        if (cdn && cg && cf)
          loop_control(in_k, msg_k, cdn, cg, cf, in_k, g64, cat, rn_a, rn_b);
      }
      if (do_v
#ifndef INK_FREESTANDING
          && !getenv("INK_SKIP_CTRL_V")
#endif
      ) {
        fmt_layer_tensor(name, sizeof(name), layer, "controllers.v.down_weight");
        cdn = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer, "controllers.v.gain_weight");
        cg = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer,
                         "controllers.v.forget_weight");
        cf = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        if (cdn && cg && cf)
          loop_control(in_v, msg_v, cdn, cg, cf, in_v, g64, cat, rn_a, rn_b);
      }
    }

    /* Local: shared attn_norm. Global: q/k/v_input_norm. */
    if (!layer_is_local(layer)) {
      const float *qn, *kn, *vn;
      fmt_layer_tensor(name, sizeof(name), layer, "q_input_norm.weight");
      qn = (const float *)trunk_blob(pack, manifest_json, man_n, name, &qn_n);
      fmt_layer_tensor(name, sizeof(name), layer, "k_input_norm.weight");
      kn = (const float *)trunk_blob(pack, manifest_json, man_n, name, &kn_n);
      fmt_layer_tensor(name, sizeof(name), layer, "v_input_norm.weight");
      vn = (const float *)trunk_blob(pack, manifest_json, man_n, name, &vn_n);
      if (qn && qn_n >= (size_t)INK_HIDDEN * sizeof(float)) {
        ink_rmsnorm(in_q, qn, INK_HIDDEN, 1e-6f, tmp);
        memcpy(in_q, tmp, (size_t)INK_HIDDEN * sizeof(float));
      }
      if (kn && kn_n >= (size_t)INK_HIDDEN * sizeof(float)) {
        ink_rmsnorm(in_k, kn, INK_HIDDEN, 1e-6f, tmp);
        memcpy(in_k, tmp, (size_t)INK_HIDDEN * sizeof(float));
      }
#ifndef INK_FREESTANDING
      if (getenv("INK_SKIP_V_INORM")) {
        /* leave in_v un-normalized (ablation). */
      } else if (getenv("INK_V_USE_QN") && qn &&
                 qn_n >= (size_t)INK_HIDDEN * sizeof(float)) {
        ink_rmsnorm(in_v, qn, INK_HIDDEN, 1e-6f, tmp);
        memcpy(in_v, tmp, (size_t)INK_HIDDEN * sizeof(float));
      } else
#endif
      if (vn && vn_n >= (size_t)INK_HIDDEN * sizeof(float)) {
        ink_rmsnorm(in_v, vn, INK_HIDDEN, 1e-6f, tmp);
        memcpy(in_v, tmp, (size_t)INK_HIDDEN * sizeof(float));
      }
    } else {
      fmt_layer_tensor(name, sizeof(name), layer, "attn_norm.weight");
      wnorm = (const float *)trunk_blob(pack, manifest_json, man_n, name, &an_n);
      if (wnorm && an_n >= (size_t)INK_HIDDEN * sizeof(float)) {
        ink_rmsnorm(in_q, wnorm, INK_HIDDEN, 1e-6f, tmp);
        memcpy(in_q, tmp, (size_t)INK_HIDDEN * sizeof(float));
        ink_rmsnorm(in_k, wnorm, INK_HIDDEN, 1e-6f, tmp);
        memcpy(in_k, tmp, (size_t)INK_HIDDEN * sizeof(float));
        ink_rmsnorm(in_v, wnorm, INK_HIDDEN, 1e-6f, tmp);
        memcpy(in_v, tmp, (size_t)INK_HIDDEN * sizeof(float));
      }
    }
    memcpy(xn, in_q, (size_t)INK_HIDDEN * sizeof(float));
#ifndef INK_FREESTANDING
    /* Ceiling diag: replace residual cur (x) and/or post-norm in_q/in_k/in_v.
     * INK_OVERRIDE_CUR_FILE replaces x (residual) — needed because in_q*
     * alone leaves x+attn on the wrong stream.
     * Layer select: INK_OVERRIDE_LAYER (default 5) OR INK_OVERRIDE_LAYERS=5,11,17
     * Pass: INK_OVERRIDE_PASS (default 0).
     * Dirs: flat …/qp{pos}.f32 ; with INK_OVERRIDE_BY_LAYER=1 → …/L{layer}/qp{pos}.f32 */
    {
      const char *ovcur = getenv("INK_OVERRIDE_CUR_FILE");
      const char *ovcur_dir = getenv("INK_OVERRIDE_CUR_DIR");
      const char *ovq = getenv("INK_OVERRIDE_INQ_FILE");
      const char *ovk = getenv("INK_OVERRIDE_INK_FILE");
      const char *ovv = getenv("INK_OVERRIDE_INV_FILE");
      const char *ovq_dir = getenv("INK_OVERRIDE_INQ_DIR");
      const char *ovk_dir = getenv("INK_OVERRIDE_INK_DIR");
      const char *ovv_dir = getenv("INK_OVERRIDE_INV_DIR");
      const char *ov_layers = getenv("INK_OVERRIDE_LAYERS");
      int ov_layer = getenv("INK_OVERRIDE_LAYER")
                         ? atoi(getenv("INK_OVERRIDE_LAYER"))
                         : 5;
      int ov_pass = getenv("INK_OVERRIDE_PASS")
                        ? atoi(getenv("INK_OVERRIDE_PASS"))
                        : 0;
      int ov_pos = getenv("INK_OVERRIDE_POS") ? atoi(getenv("INK_OVERRIDE_POS"))
                                              : 0;
      int ov_all_pos = getenv("INK_OVERRIDE_ALL_POS") != NULL || ovq_dir ||
                       ovk_dir || ovv_dir || ovcur_dir;
      int ov_by_layer = getenv("INK_OVERRIDE_BY_LAYER") != NULL;
      int layer_ok = 0;
      if (ov_layers && ov_layers[0]) {
        const char *p = ov_layers;
        while (*p) {
          int v = 0;
          while (*p == ' ' || *p == ',')
            p++;
          if (!*p)
            break;
          while (*p >= '0' && *p <= '9')
            v = v * 10 + (*p++ - '0');
          if (v == layer)
            layer_ok = 1;
        }
      } else {
        layer_ok = (layer == ov_layer);
      }
      if ((ovcur || ovcur_dir || ovq || ovk || ovv || ovq_dir || ovk_dir ||
           ovv_dir) &&
          layer_ok && pass == ov_pass && (ov_all_pos || pos == ov_pos)) {
        FILE *of;
        char pbuf[288];
        if (ovcur_dir) {
          int tpos = pos;
          for (;;) {
            if (ov_by_layer)
              snprintf(pbuf, sizeof(pbuf), "%s/L%d/qp%d.f32", ovcur_dir, layer,
                       tpos);
            else
              snprintf(pbuf, sizeof(pbuf), "%s/qp%d.f32", ovcur_dir, tpos);
            if ((of = fopen(pbuf, "rb"))) {
              if (fread(x, sizeof(float), (size_t)INK_HIDDEN, of) ==
                  (size_t)INK_HIDDEN)
                memcpy(inp_sa, x, (size_t)INK_HIDDEN * sizeof(float));
              fclose(of);
              break;
            }
            if (!getenv("INK_OVERRIDE_NEAREST") || tpos <= 0)
              break;
            tpos--;
          }
        } else if (ovcur && (of = fopen(ovcur, "rb"))) {
          if (fread(x, sizeof(float), (size_t)INK_HIDDEN, of) ==
              (size_t)INK_HIDDEN)
            memcpy(inp_sa, x, (size_t)INK_HIDDEN * sizeof(float));
          fclose(of);
        }
        if (ovq_dir) {
          int tpos = pos;
          for (;;) {
            if (ov_by_layer)
              snprintf(pbuf, sizeof(pbuf), "%s/L%d/qp%d.f32", ovq_dir, layer,
                       tpos);
            else
              snprintf(pbuf, sizeof(pbuf), "%s/qp%d.f32", ovq_dir, tpos);
            if ((of = fopen(pbuf, "rb"))) {
              if (fread(in_q, sizeof(float), (size_t)INK_HIDDEN, of) ==
                  (size_t)INK_HIDDEN)
                memcpy(xn, in_q, (size_t)INK_HIDDEN * sizeof(float));
              fclose(of);
              break;
            }
            /* INK_OVERRIDE_NEAREST: reuse previous star when qp missing. */
            if (!getenv("INK_OVERRIDE_NEAREST") || tpos <= 0)
              break;
            tpos--;
          }
        } else if (ovq && (of = fopen(ovq, "rb"))) {
          if (fread(in_q, sizeof(float), (size_t)INK_HIDDEN, of) ==
              (size_t)INK_HIDDEN)
            memcpy(xn, in_q, (size_t)INK_HIDDEN * sizeof(float));
          fclose(of);
        }
        if (ovk_dir) {
          if (ov_by_layer)
            snprintf(pbuf, sizeof(pbuf), "%s/L%d/qp%d.f32", ovk_dir, layer,
                     pos);
          else
            snprintf(pbuf, sizeof(pbuf), "%s/qp%d.f32", ovk_dir, pos);
          ovk = pbuf;
        }
        if (ovk && (of = fopen(ovk, "rb"))) {
          (void)fread(in_k, sizeof(float), (size_t)INK_HIDDEN, of);
          fclose(of);
        }
        if (ovv_dir) {
          if (ov_by_layer)
            snprintf(pbuf, sizeof(pbuf), "%s/L%d/qp%d.f32", ovv_dir, layer,
                     pos);
          else
            snprintf(pbuf, sizeof(pbuf), "%s/qp%d.f32", ovv_dir, pos);
          ovv = pbuf;
        }
        if (ovv && (of = fopen(ovv, "rb"))) {
          (void)fread(in_v, sizeof(float), (size_t)INK_HIDDEN, of);
          fclose(of);
        }
      }
    }
    if (dump_prelude && layer == 5 && pass == 0) {
      char path[160];
      FILE *f;
      snprintf(path, sizeof(path), "/tmp/fs_prelude_p%d_curL5.f32", pos);
      f = fopen(path, "wb");
      if (f) {
        fwrite(x, sizeof(float), (size_t)INK_HIDDEN, f);
        fclose(f);
      }
      snprintf(path, sizeof(path), "/tmp/fs_prelude_p%d_inqL5.f32", pos);
      f = fopen(path, "wb");
      if (f) {
        fwrite(in_q, sizeof(float), (size_t)INK_HIDDEN, f);
        fclose(f);
      }
    }
    /* L5 series: residual cur + post-norm in_v (amont of Wv). */
    if (layer == 5 && pass == 0 && getenv("INK_DUMP_L5_KV_SERIES")) {
      FILE *f;
      f = fopen("/tmp/fs_l5_series_cur.f32", pos == 0 ? "wb" : "ab");
      if (f) {
        fwrite(x, sizeof(float), (size_t)INK_HIDDEN, f);
        fclose(f);
      }
      f = fopen("/tmp/fs_l5_series_inv.f32", pos == 0 ? "wb" : "ab");
      if (f) {
        fwrite(in_v, sizeof(float), (size_t)INK_HIDDEN, f);
        fclose(f);
      }
    }
#endif

    fmt_layer_tensor(name, sizeof(name), layer, "attn.rel_logits_proj.proj");
    wrel = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);

    /* QKV + rel-bias + sink + gate + O (Pre-LN residual). */
    {
      int did_attn = 0;
      int win = layer_is_local(layer) ? INK_LOCAL_WINDOW : 0;
#ifndef INK_FREESTANDING
      /* Ablation: skip attention body for layer(s) (keep MoE / bank push).
       * INK_SKIP_ATTN_LAYER=N or INK_SKIP_ATTN_LAYERS=0,2,4 */
      {
        int skip_attn = 0;
        if (getenv("INK_SKIP_ATTN_LAYER") &&
            atoi(getenv("INK_SKIP_ATTN_LAYER")) == layer)
          skip_attn = 1;
        if (!skip_attn && getenv("INK_SKIP_ATTN_LAYERS")) {
          const char *p = getenv("INK_SKIP_ATTN_LAYERS");
          while (*p) {
            int v = 0;
            while (*p == ' ' || *p == ',')
              p++;
            if (!*p)
              break;
            while (*p >= '0' && *p <= '9')
              v = v * 10 + (*p++ - '0');
            if (v == layer)
              skip_attn = 1;
          }
        }
        if (skip_attn) {
          /* leave x unchanged; still allow MoE + block bank push below. */
          did_attn = 1;
        }
      }
      if (did_attn) {
        /* already skipped */
      } else
#endif
      if (kv) {
        fmt_layer_tensor(name, sizeof(name), layer, "attn.wq_du.weight");
        wq = (const uint8_t *)trunk_blob(pack, manifest_json, man_n, name, &wq_n);
        fmt_layer_tensor(name, sizeof(name), layer, "attn.wk_dv.weight");
        wk = (const uint8_t *)trunk_blob(pack, manifest_json, man_n, name, &wk_n);
        fmt_layer_tensor(name, sizeof(name), layer, "attn.wv_dv.weight");
        wv = (const uint8_t *)trunk_blob(pack, manifest_json, man_n, name, &wv_n);
        fmt_layer_tensor(name, sizeof(name), layer, "attn.wo_ud.weight");
        wo = (const uint8_t *)trunk_blob(pack, manifest_json, man_n, name, &wo_n);
        fmt_layer_tensor(name, sizeof(name), layer, "attn.wr_du.weight");
        wr = (const uint8_t *)trunk_blob(pack, manifest_json, man_n, name, &wr_n);
        fmt_layer_tensor(name, sizeof(name), layer, "attn.gate_attn.weight");
        wgate =
            (const uint8_t *)trunk_blob(pack, manifest_json, man_n, name, &wg_n);
        fmt_layer_tensor(name, sizeof(name), layer, "attn.q_l2_clip.scale");
        q_clip_scale =
            (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer, "attn.rel_l2_clip.scale");
        r_clip_scale =
            (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer, "attn.k_sconv.weight");
        wk_sconv = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer, "attn.v_sconv.weight");
        wv_sconv = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        if (wq && wk && wv && wo &&
            gemv_q_or_bf16(wq, wq_n, INK_Q_DIM, INK_HIDDEN, in_q, q) == 0 &&
            ink_bf16_gemv(wk, wk_n, INK_KV_DIM, INK_HIDDEN, in_k, k) == 0 &&
            ink_bf16_gemv(wv, wv_n, INK_KV_DIM, INK_HIDDEN, in_v, v) == 0) {
#ifndef INK_FREESTANDING
          /* L5 series: capture pre-sconv K/V before in-place dyn sconv. */
          if (layer == 5 && pass == 0 && getenv("INK_DUMP_L5_KV_SERIES")) {
            FILE *f;
            f = fopen("/tmp/fs_l5_series_k_pre.f32", pos == 0 ? "wb" : "ab");
            if (f) {
              fwrite(k, sizeof(float), (size_t)INK_KV_DIM, f);
              fclose(f);
            }
            f = fopen("/tmp/fs_l5_series_v_pre.f32", pos == 0 ? "wb" : "ab");
            if (f) {
              fwrite(v, sizeof(float), (size_t)INK_KV_DIM, f);
              fclose(f);
            }
          }
          /* V bisect: gemv output before KV sconv / rms. */
          if (getenv("INK_DUMP_ATTN_TENSORS") && getenv("INK_DUMP_ATTN_ALL") &&
              atoi(getenv("INK_DUMP_ATTN_TENSORS")) == pos &&
              dump_attn_layer_ok(layer)) {
            char path[160];
            FILE *f;
            snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_v_pre.f32",
                     layer, pass);
            f = fopen(path, "wb");
            if (f) {
              fwrite(v, sizeof(float), (size_t)INK_KV_DIM, f);
              fclose(f);
            }
            snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_inv.f32", layer,
                     pass);
            f = fopen(path, "wb");
            if (f) {
              fwrite(in_v, sizeof(float), (size_t)INK_HIDDEN, f);
              fclose(f);
            }
            snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_inq.f32", layer,
                     pass);
            f = fopen(path, "wb");
            if (f) {
              fwrite(in_q, sizeof(float), (size_t)INK_HIDDEN, f);
              fclose(f);
            }
            snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_ink.f32", layer,
                     pass);
            f = fopen(path, "wb");
            if (f) {
              fwrite(in_k, sizeof(float), (size_t)INK_HIDDEN, f);
              fclose(f);
            }
          }
#endif
          /* Local: depthwise k/v sconv. Global: static_w + weight_proj. */
#ifndef INK_FREESTANDING
          /* Ablation: clip/rms BEFORE sconv (flint/Strata PTX = after). */
          if (getenv("INK_CLIP_BEFORE_SCONV")) {
            ink_attn_scale_l2_clip(q, q_clip_scale, INK_N_HEAD_Q, INK_HEAD_DIM,
                                   INK_QK_CLIP);
            ink_attn_l2_clip(k, INK_N_HEAD_KV, INK_HEAD_DIM, INK_QK_CLIP);
            if (!getenv("INK_SKIP_V_RMS"))
              ink_value_rms_norm(v, INK_N_HEAD_KV, INK_HEAD_DIM, 1e-6f);
          }
          if (getenv("INK_SKIP_SCONV") || getenv("INK_SKIP_KV_SCONV") ||
              (getenv("INK_SKIP_KV_SCONV_L0") && layer == 0) ||
              (getenv("INK_SKIP_KV_SCONV_LOCAL") && layer_is_local(layer)) ||
              (getenv("INK_SKIP_KV_SCONV_LAYER") &&
               atoi(getenv("INK_SKIP_KV_SCONV_LAYER")) == layer)) {
            /* leave k/v as gemv output */
          } else
#endif
          if (!layer_is_local(layer) && kv_sconv) {
            size_t pn = 0;
            const float *k_stat, *v_stat, *k_proj, *v_proj;
            float dyn[32];
            fmt_layer_tensor(name, sizeof(name), layer, "attn.k_sconv.static_w");
            k_stat =
                (const float *)trunk_blob(pack, manifest_json, man_n, name, &pn);
            fmt_layer_tensor(name, sizeof(name), layer,
                             "attn.k_sconv.weight_proj");
            k_proj =
                (const float *)trunk_blob(pack, manifest_json, man_n, name, &pn);
            fmt_layer_tensor(name, sizeof(name), layer, "attn.v_sconv.static_w");
            v_stat =
                (const float *)trunk_blob(pack, manifest_json, man_n, name, &pn);
            fmt_layer_tensor(name, sizeof(name), layer,
                             "attn.v_sconv.weight_proj");
            v_proj =
                (const float *)trunk_blob(pack, manifest_json, man_n, name, &pn);
            if (k_stat && k_proj) {
              f32_gemv(k_proj, 32, INK_HIDDEN, in_k, dyn);
              kv_sconv_dynamic(k_stat, dyn, k,
                               kv_sconv_slot(kv_sconv, layer, pass, 0), k_tmp);
            }
            if (v_stat && v_proj) {
              f32_gemv(v_proj, 32, INK_HIDDEN, in_v, dyn);
              kv_sconv_dynamic(v_stat, dyn, v,
                               kv_sconv_slot(kv_sconv, layer, pass, 1), k_tmp);
            }
          } else {
            if (kv_sconv && wk_sconv)
              kv_sconv_apply(wk_sconv, k,
                             kv_sconv_slot(kv_sconv, layer, pass, 0), k_tmp);
            if (kv_sconv && wv_sconv)
              kv_sconv_apply(wv_sconv, v,
                             kv_sconv_slot(kv_sconv, layer, pass, 1), k_tmp);
          }
#ifndef INK_FREESTANDING
          if (getenv("INK_DUMP_ATTN_TENSORS") && getenv("INK_DUMP_ATTN_ALL") &&
              atoi(getenv("INK_DUMP_ATTN_TENSORS")) == pos &&
              dump_attn_layer_ok(layer)) {
            char path[160];
            FILE *f;
            snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_v_mids.f32",
                     layer, pass);
            f = fopen(path, "wb");
            if (f) {
              fwrite(v, sizeof(float), (size_t)INK_KV_DIM, f);
              fclose(f);
            }
          }
#endif
#ifndef INK_FREESTANDING
          if (!getenv("INK_CLIP_BEFORE_SCONV"))
#endif
          {
            ink_attn_scale_l2_clip(q, q_clip_scale, INK_N_HEAD_Q, INK_HEAD_DIM,
                                   INK_QK_CLIP);
            ink_attn_l2_clip(k, INK_N_HEAD_KV, INK_HEAD_DIM, INK_QK_CLIP);
#ifndef INK_FREESTANDING
            if (!getenv("INK_SKIP_V_RMS"))
#endif
              ink_value_rms_norm(v, INK_N_HEAD_KV, INK_HEAD_DIM, 1e-6f);
          }

          if (wr &&
#ifndef INK_FREESTANDING
              !getenv("INK_SKIP_REL") &&
              !(getenv("INK_SKIP_REL_LOCAL") && layer_is_local(layer)) &&
              !(getenv("INK_SKIP_REL_LAYER") &&
                atoi(getenv("INK_SKIP_REL_LAYER")) == layer) &&
#endif
              ink_bf16_gemv(wr, wr_n, INK_N_HEAD_Q * INK_D_REL, INK_HIDDEN, in_q,
                            r_all) == 0) {
            ink_attn_scale_l2_clip(r_all, r_clip_scale, INK_N_HEAD_Q, INK_D_REL,
                                   INK_REL_CLIP);
#ifndef INK_FREESTANDING
            /* Soft rel: INK_REL_SCALE=f ; optional INK_REL_SCALE_LOCAL=1.
             * INK_REL_SCALE_LAYER=L,f or CSV L,f:L2,f2… overrides per layer. */
            {
              const char *rsl = getenv("INK_REL_SCALE_LAYER");
              const char *rs = getenv("INK_REL_SCALE");
              float s = 1.0f;
              int apply = 0;
              if (rsl && rsl[0]) {
                const char *p = rsl;
                while (*p) {
                  int tl = 0;
                  float tf = 1.0f;
                  while (*p == ' ' || *p == ':')
                    p++;
                  if (!*p)
                    break;
                  while (*p >= '0' && *p <= '9')
                    tl = tl * 10 + (*p++ - '0');
                  if (*p == ',')
                    p++;
                  tf = (float)atof(p);
                  while (*p && *p != ':')
                    p++;
                  if (tl == layer) {
                    s = tf;
                    apply = 1;
                    break;
                  }
                }
              }
              if (!apply && rs && rs[0]) {
                int only_loc = getenv("INK_REL_SCALE_LOCAL") != NULL;
                if (!only_loc || layer_is_local(layer)) {
                  s = (float)atof(rs);
                  apply = 1;
                }
              }
              if (apply && s != 1.0f) {
                for (i = 0; i < INK_N_HEAD_Q * INK_D_REL; i++)
                  r_all[i] *= s;
              }
            }
#endif
            st->layers_with_rel++;
          } else {
            memset(r_all, 0,
                   (size_t)INK_N_HEAD_Q * INK_D_REL * sizeof(float));
          }

          if (!layer_is_local(layer)) {
            float tau = log_scale_tau(pos);
            for (i = 0; i < INK_Q_DIM; i++)
              q[i] *= tau;
            for (i = 0; i < INK_N_HEAD_Q * INK_D_REL; i++)
              r_all[i] *= tau;
          }

          {
            size_t sink_n = 0;
            fmt_layer_tensor(name, sizeof(name), layer,
                             "attn.attn_sink_proj.weight");
            wsink = (const float *)trunk_blob(pack, manifest_json, man_n, name,
                                              &sink_n);
            if (wsink &&
#ifndef INK_FREESTANDING
                !getenv("INK_SKIP_SINK") &&
                !(getenv("INK_SKIP_SINK_LOCAL") && layer_is_local(layer)) &&
                !(getenv("INK_SKIP_SINK_LAYER") &&
                  atoi(getenv("INK_SKIP_SINK_LAYER")) == layer) &&
#endif
                sink_n >= (size_t)INK_N_HEAD_Q * INK_HIDDEN * sizeof(float)) {
              float sink_scale = 1.0f;
              const float *sink_src = in_q;
#ifndef INK_FREESTANDING
              {
                const char *ss = getenv("INK_SINK_SCALE");
                if (ss && ss[0])
                  sink_scale = (float)atof(ss);
                /* INK_SINK_SCALE_LAYER=L,f or CSV L,f:L2,f2… per-layer scale. */
                {
                  const char *sl = getenv("INK_SINK_SCALE_LAYER");
                  if (sl && sl[0]) {
                    const char *p = sl;
                    while (*p) {
                      int tl = 0;
                      float tf = 1.0f;
                      while (*p == ' ' || *p == ':')
                        p++;
                      if (!*p)
                        break;
                      while (*p >= '0' && *p <= '9')
                        tl = tl * 10 + (*p++ - '0');
                      if (*p == ',')
                        p++;
                      tf = (float)atof(p);
                      while (*p && *p != ':' && *p != ' ')
                        p++;
                      if (tl == layer)
                        sink_scale *= tf;
                    }
                  }
                }
                /* Ablation: sink from residual x (pre-norm) on local layers —
                 * probe hyp for fused sink_sconv Strata path. */
                if (layer_is_local(layer) && getenv("INK_SINK_FROM_X_LOCAL"))
                  sink_src = x;
              }
#endif
              for (i = 0; i < INK_N_HEAD_Q; i++) {
#ifndef INK_FREESTANDING
                if (getenv("INK_SINK_TRANSPOSE")) {
                  /* Treat pack as [hidden, n_head] col-major. */
                  float s = 0.f;
                  int j;
                  for (j = 0; j < INK_HIDDEN; j++)
                    s += wsink[(size_t)j * (size_t)INK_N_HEAD_Q + (size_t)i] *
                         sink_src[j];
                  sink[i] = sink_scale * s;
                } else
#endif
                  sink[i] = sink_scale * ink_attn_sink_logit(
                      wsink + (size_t)i * INK_HIDDEN, sink_src, INK_HIDDEN);
              }
#ifndef INK_FREESTANDING
              /* INK_DUMP_SINK_LOGITS=<pos> : raw sink logits at that token. */
              {
                const char *dsl = getenv("INK_DUMP_SINK_LOGITS");
                if (dsl && dsl[0] && atoi(dsl) == pos) {
                  fprintf(stderr, "sink_logits L=%02d pass=%d pos=%d", layer,
                          pass, pos);
                  for (i = 0; i < INK_N_HEAD_Q; i++)
                    fprintf(stderr, " %.4f", sink[i]);
                  fprintf(stderr, "\n");
                }
              }
#endif
              st->layers_with_sink++;
            } else {
              memset(sink, 0, (size_t)INK_N_HEAD_Q * sizeof(float));
            }
          }

#ifndef INK_FREESTANDING
          /* INK_SINK_OVERRIDE_FILE=<path> : replace sink logits (n_head f32)
           * before softmax — inject Strata L17p2 for causality. */
          {
            const char *sof = getenv("INK_SINK_OVERRIDE_FILE");
            if (sof && sof[0] && layer == 17 && pass == 2) {
              FILE *sf = fopen(sof, "rb");
              if (sf) {
                float tmp_s[64];
                size_t nr =
                    fread(tmp_s, sizeof(float), (size_t)INK_N_HEAD_Q, sf);
                fclose(sf);
                if (nr == (size_t)INK_N_HEAD_Q) {
                  for (i = 0; i < INK_N_HEAD_Q; i++)
                    sink[i] = tmp_s[i];
                }
              }
            }
          }
#endif
          if (ink_kv_append_slot(kv, layer, pass, k, v, 1) == 0) {
            ink_kv_slot *ks = ink_kv_get(kv, layer, pass);
            if (ks &&
                ink_attn_gqa_ex(q, 1, ks, win, pos, wrel, r_all, sink,
                                attn_y) == 0) {
              if (wgate &&
                  gemv_q_or_bf16(wgate, wg_n, INK_Q_DIM, INK_HIDDEN, in_q,
                                 gate) == 0) {
#ifndef INK_FREESTANDING
                /* Diagnostic: INK_GATE_LOGIT_BIAS / INK_GATE_LOGIT_SCALE on
                 * pre-sigmoid logits (L5p0 FS mean≪Strata → σ too closed). */
                {
                  const char *gb = getenv("INK_GATE_LOGIT_BIAS");
                  const char *gs = getenv("INK_GATE_LOGIT_SCALE");
                  float bias = (gb && gb[0]) ? (float)atof(gb) : 0.0f;
                  float sc = (gs && gs[0]) ? (float)atof(gs) : 1.0f;
                  if (bias != 0.0f || sc != 1.0f) {
                    for (i = 0; i < INK_Q_DIM; i++)
                      gate[i] = gate[i] * sc + bias;
                  }
                }
#endif
                for (i = 0; i < INK_Q_DIM; i++) {
                  float g = 1.0f / (1.0f + ink_expf(-gate[i]));
                  attn_y[i] *= g;
                }
              }
#ifndef INK_FREESTANDING
              /* Ceiling: replace post-gate attn_y from Strata attn_out.
               * Same LAYER / LAYERS / BY_LAYER / ALL_POS as in_q overrides. */
              {
                const char *ovy = getenv("INK_OVERRIDE_ATTN_Y_FILE");
                const char *ovy_dir = getenv("INK_OVERRIDE_ATTN_Y_DIR");
                const char *ov_layers = getenv("INK_OVERRIDE_LAYERS");
                int ov_layer = getenv("INK_OVERRIDE_LAYER")
                                   ? atoi(getenv("INK_OVERRIDE_LAYER"))
                                   : 5;
                int ov_pass = getenv("INK_OVERRIDE_PASS")
                                  ? atoi(getenv("INK_OVERRIDE_PASS"))
                                  : 0;
                int ov_pos = getenv("INK_OVERRIDE_POS")
                                 ? atoi(getenv("INK_OVERRIDE_POS"))
                                 : 0;
                int ov_all = getenv("INK_OVERRIDE_ALL_POS") != NULL ||
                             ovy_dir != NULL;
                int ov_by_layer = getenv("INK_OVERRIDE_BY_LAYER") != NULL;
                int layer_ok = 0;
                if (ov_layers && ov_layers[0]) {
                  const char *p = ov_layers;
                  while (*p) {
                    int v = 0;
                    while (*p == ' ' || *p == ',')
                      p++;
                    if (!*p)
                      break;
                    while (*p >= '0' && *p <= '9')
                      v = v * 10 + (*p++ - '0');
                    if (v == layer)
                      layer_ok = 1;
                  }
                } else {
                  layer_ok = (layer == ov_layer);
                }
                if ((ovy || ovy_dir) && layer_ok && pass == ov_pass &&
                    (ov_all || pos == ov_pos)) {
                  char pbuf[288];
                  FILE *yf;
                  if (ovy_dir) {
                    if (ov_by_layer)
                      snprintf(pbuf, sizeof(pbuf), "%s/L%d/qp%d.f32", ovy_dir,
                               layer, pos);
                    else
                      snprintf(pbuf, sizeof(pbuf), "%s/qp%d.f32", ovy_dir, pos);
                    ovy = pbuf;
                  }
                  if (ovy && (yf = fopen(ovy, "rb"))) {
                    (void)fread(attn_y, sizeof(float), (size_t)INK_Q_DIM, yf);
                    fclose(yf);
                  }
                }
              }
#endif
#ifndef INK_FREESTANDING
              /* INK_DUMP_ATTN_TENSORS=<pos>:
               *  - default: L17p2 → /tmp/fs_attn_{q,inq,sink,y,gate}.f32
               *  - INK_DUMP_ATTN_LAYER / _PASS override target
               *  - INK_DUMP_ATTN_ALL=1: every full-attn call →
               *      /tmp/fs_attn_L%02d_p%d_{q,sink}.f32 */
              {
                const char *dat = getenv("INK_DUMP_ATTN_TENSORS");
                int dump_all = getenv("INK_DUMP_ATTN_ALL") != NULL;
                int dlayer = 17, dpass = 2;
                const char *dl = getenv("INK_DUMP_ATTN_LAYER");
                const char *dp = getenv("INK_DUMP_ATTN_PASS");
                int do_dump = 0;
                if (dl && dl[0])
                  dlayer = atoi(dl);
                if (dp && dp[0])
                  dpass = atoi(dp);
                if (dat && dat[0] && atoi(dat) == pos) {
                  if (dump_all)
                    do_dump = dump_attn_layer_ok(layer);
                  else if (layer == dlayer && pass == dpass)
                    do_dump = 1;
                }
                if (do_dump) {
                  char path[128];
                  FILE *qf, *sf;
                  if (dump_all) {
                    FILE *kf, *vf, *rf;
                    snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_q.f32",
                             layer, pass);
                    qf = fopen(path, "wb");
                    snprintf(path, sizeof(path),
                             "/tmp/fs_attn_L%02d_p%d_sink.f32", layer, pass);
                    sf = fopen(path, "wb");
                    snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_k.f32",
                             layer, pass);
                    kf = fopen(path, "wb");
                    snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_v.f32",
                             layer, pass);
                    vf = fopen(path, "wb");
                    snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_r.f32",
                             layer, pass);
                    rf = fopen(path, "wb");
                    snprintf(path, sizeof(path), "/tmp/fs_attn_L%02d_p%d_y.f32",
                             layer, pass);
                    {
                      FILE *yf2 = fopen(path, "wb");
                      if (yf2) {
                        fwrite(attn_y, sizeof(float), (size_t)INK_Q_DIM, yf2);
                        fclose(yf2);
                      }
                    }
                    snprintf(path, sizeof(path),
                             "/tmp/fs_attn_L%02d_p%d_gate.f32", layer, pass);
                    {
                      FILE *gf2 = fopen(path, "wb");
                      if (gf2) {
                        fwrite(gate, sizeof(float), (size_t)INK_Q_DIM, gf2);
                        fclose(gf2);
                      }
                    }
                    if (kf) {
                      fwrite(k, sizeof(float), (size_t)INK_KV_DIM, kf);
                      fclose(kf);
                    }
                    if (vf) {
                      fwrite(v, sizeof(float), (size_t)INK_KV_DIM, vf);
                      fclose(vf);
                    }
                    if (rf) {
                      fwrite(r_all, sizeof(float),
                             (size_t)INK_N_HEAD_Q * (size_t)INK_D_REL, rf);
                      fclose(rf);
                    }
                  } else {
                    FILE *inf = fopen("/tmp/fs_attn_inq.f32", "wb");
                    FILE *yf = fopen("/tmp/fs_attn_y.f32", "wb");
                    FILE *gf = fopen("/tmp/fs_attn_gate.f32", "wb");
                    qf = fopen("/tmp/fs_attn_q.f32", "wb");
                    sf = fopen("/tmp/fs_attn_sink.f32", "wb");
                    if (inf) {
                      fwrite(in_q, sizeof(float), (size_t)INK_HIDDEN, inf);
                      fclose(inf);
                    }
                    if (yf) {
                      fwrite(attn_y, sizeof(float), (size_t)INK_Q_DIM, yf);
                      fclose(yf);
                    }
                    if (gf) {
                      fwrite(gate, sizeof(float), (size_t)INK_Q_DIM, gf);
                      fclose(gf);
                    }
                  }
                  if (qf) {
                    fwrite(q, sizeof(float), (size_t)INK_Q_DIM, qf);
                    fclose(qf);
                  }
                  if (sf) {
                    fwrite(sink, sizeof(float), (size_t)INK_N_HEAD_Q, sf);
                    fclose(sf);
                  }
                  fprintf(stderr, "dumped attn tensors L=%d pass=%d pos=%d\n",
                          layer, pass, pos);
                }
              }
#endif
              if (gemv_q_or_bf16(wo, wo_n, INK_HIDDEN, INK_Q_DIM, attn_y,
                                 attn_h) == 0) {
#ifndef INK_FREESTANDING
                {
                  const char *dat = getenv("INK_DUMP_ATTN_TENSORS");
                  int dump_all = getenv("INK_DUMP_ATTN_ALL") != NULL;
                  int dlayer = 17, dpass = 2;
                  const char *dl = getenv("INK_DUMP_ATTN_LAYER");
                  const char *dp = getenv("INK_DUMP_ATTN_PASS");
                  if (dl && dl[0])
                    dlayer = atoi(dl);
                  if (dp && dp[0])
                    dpass = atoi(dp);
                  if (dat && dat[0] && atoi(dat) == pos && !dump_all &&
                      layer == dlayer && pass == dpass) {
                    FILE *hf = fopen("/tmp/fs_attn_h.f32", "wb");
                    if (hf) {
                      fwrite(attn_h, sizeof(float), (size_t)INK_HIDDEN, hf);
                      fclose(hf);
                    }
                  }
                }
#endif
                /* Post-attention short conv: (o + conv)/sqrt(5). */
                fmt_layer_tensor(name, sizeof(name), layer, "attn_sconv.weight");
                wsconv = (const float *)trunk_blob(pack, manifest_json, man_n,
                                                   name, &n);
                if (wsconv && post_sconv &&
                    n >= (size_t)INK_HIDDEN * INK_SCONV_TAPS * 4u
#ifndef INK_FREESTANDING
                    && !getenv("INK_SKIP_SCONV") && !getenv("INK_SKIP_POST_SCONV")
                    && !getenv("INK_SKIP_ATTN_SCONV")
                    && !(getenv("INK_SKIP_ATTN_SCONV_LOCAL") &&
                         layer_is_local(layer))
                    && !(getenv("INK_SKIP_ATTN_SCONV_L0") && layer == 0)
                    && !(getenv("INK_SKIP_ATTN_SCONV_LAYER") &&
                         atoi(getenv("INK_SKIP_ATTN_SCONV_LAYER")) == layer)
#endif
                ) {
#ifndef INK_FREESTANDING
                  if (getenv("INK_SKIP_ATTN_SCONV_LAYERS")) {
                    const char *p = getenv("INK_SKIP_ATTN_SCONV_LAYERS");
                    int skip_csv = 0;
                    while (*p) {
                      int v = 0;
                      while (*p == ' ' || *p == ',')
                        p++;
                      if (!*p)
                        break;
                      while (*p >= '0' && *p <= '9')
                        v = v * 10 + (*p++ - '0');
                      if (v == layer)
                        skip_csv = 1;
                    }
                    if (skip_csv)
                      goto after_attn_sconv;
                  }
                  /* Soft mix: 0≡skip, 1≡full sconv. INK_ATTN_SCONV_MIX=f
                   * optional INK_ATTN_SCONV_MIX_LOCAL=1 (local layers only). */
                  if (getenv("INK_ATTN_SCONV_MIX")) {
                    int only_local =
                        getenv("INK_ATTN_SCONV_MIX_LOCAL") != NULL;
                    if (!only_local || layer_is_local(layer)) {
                      float m = (float)atof(getenv("INK_ATTN_SCONV_MIX"));
                      if (m <= 0.0f)
                        goto after_attn_sconv;
                      memcpy(tmp, attn_h, (size_t)INK_HIDDEN * sizeof(float));
                      hidden_sconv_res(
                          wsconv, attn_h,
                          post_sconv_slot(post_sconv, layer, pass, 0), xn, 0,
                          layer);
                      if (m < 1.0f) {
                        for (i = 0; i < INK_HIDDEN; i++)
                          attn_h[i] = tmp[i] + m * (attn_h[i] - tmp[i]);
                      }
                      goto after_attn_sconv_scaled;
                    }
                  }
                  /* Advance sconv state but keep Wo residual (≠ SKIP which
                   * freezes state). Probe: Strata local identity residual? */
                  if (getenv("INK_ATTN_SCONV_STATE_ONLY") ||
                      (getenv("INK_ATTN_SCONV_STATE_ONLY_LOCAL") &&
                       layer_is_local(layer))) {
                    memcpy(tmp, attn_h, (size_t)INK_HIDDEN * sizeof(float));
                    hidden_sconv_res(
                        wsconv, attn_h,
                        post_sconv_slot(post_sconv, layer, pass, 0), xn, 0,
                        layer);
                    memcpy(attn_h, tmp, (size_t)INK_HIDDEN * sizeof(float));
                    st->layers_with_sconv++;
                    goto after_attn_sconv;
                  }
#endif
                  hidden_sconv_res(wsconv, attn_h,
                                   post_sconv_slot(post_sconv, layer, pass, 0),
                                   xn, 0, layer);
#ifndef INK_FREESTANDING
                after_attn_sconv_scaled:
                  /* Soft: extra gain on post-attn sconv output (local or all).
                   * INK_ATTN_SCONV_SCALE=f ; optional INK_ATTN_SCONV_SCALE_LOCAL=1 */
                  if (getenv("INK_ATTN_SCONV_SCALE")) {
                    int only_local = getenv("INK_ATTN_SCONV_SCALE_LOCAL") != NULL;
                    if (!only_local || layer_is_local(layer)) {
                      float g = (float)atof(getenv("INK_ATTN_SCONV_SCALE"));
                      for (i = 0; i < INK_HIDDEN; i++)
                        attn_h[i] *= g;
                    }
                  }
#endif
                  st->layers_with_sconv++;
                }
#ifndef INK_FREESTANDING
              after_attn_sconv:;
#endif
                {
                  int fresh = block_start;
                  float match = 1.0f;
#ifndef INK_FREESTANDING
                  /* Ablation: always x+attn even on attn_res block starts (L0/6/…). */
                  if (fresh && getenv("INK_BLOCK_KEEP_RES"))
                    fresh = 0;
                  /* Ablation: keep residual on L0 only (first block start). */
                  if (fresh && layer == 0 && getenv("INK_L0_KEEP_RES"))
                    fresh = 0;
                  if (fresh && layer >= INK_CODA_BEGIN &&
                      getenv("INK_CODA_KEEP_RES"))
                    fresh = 0;
                  /* INK_CODA_MATCH_NORM: fresh direction, ||inpSA|| scale.
                   * L18 fresh @80 SKIP flips 2140>220 then l2 2e4→2e2. */
                  if (fresh && layer >= INK_CODA_BEGIN &&
                      getenv("INK_CODA_MATCH_NORM")) {
                    float n_in = 0.f, n_a = 0.f;
                    int j;
                    for (j = 0; j < INK_HIDDEN; j++) {
                      float aj = attn_h[j];
                      if (!ink_isfinitef(aj))
                        aj = 0.0f;
                      else if (aj > 50.0f)
                        aj = 50.0f;
                      else if (aj < -50.0f)
                        aj = -50.0f;
                      attn_h[j] = aj;
                      n_in += inp_sa[j] * inp_sa[j];
                      n_a += aj * aj;
                    }
                    n_in = ink_sqrtf(n_in);
                    n_a = ink_sqrtf(n_a);
                    match = (n_a > 1e-6f) ? (n_in / n_a) : 1.0f;
                    /* INK_CODA_MATCH_SCALE=<f> multiplies matched norm. */
                    {
                      const char *ms = getenv("INK_CODA_MATCH_SCALE");
                      if (ms && ms[0])
                        match *= (float)atof(ms);
                    }
                  }
#endif
                  {
                    int do_clamp = 1;
#ifndef INK_FREESTANDING
                    /* Host: INK_NO_ATTN_CLAMP disables ±50 rail (absent HF/quartz). */
                    if (getenv("INK_NO_ATTN_CLAMP"))
                      do_clamp = 0;
#endif
#ifndef INK_FREESTANDING
                  /* Soft residual: scale local-layer attn_h before residual add.
                   * INK_LOCAL_ATTN_SCALE=f applies to all local layers;
                   * INK_LOCAL_ATTN_SCALE_LAYER=N restricts to one layer. */
                  if (layer_is_local(layer) && getenv("INK_LOCAL_ATTN_SCALE")) {
                    const char *lsl = getenv("INK_LOCAL_ATTN_SCALE_LAYER");
                    int layer_ok = !lsl || !lsl[0] || atoi(lsl) == layer;
                    if (layer_ok) {
                      float las = (float)atof(getenv("INK_LOCAL_ATTN_SCALE"));
                      for (i = 0; i < INK_HIDDEN; i++)
                        attn_h[i] *= las;
                    }
                  }
#endif
                  for (i = 0; i < INK_HIDDEN; i++) {
                    float a = attn_h[i];
                    if (!ink_isfinitef(a))
                      a = 0.0f;
                    else if (do_clamp) {
                      if (a > 50.0f)
                        a = 50.0f;
                      else if (a < -50.0f)
                        a = -50.0f;
                    }
                    attn_h[i] = a;
#ifndef INK_FREESTANDING
                    if (fresh && layer >= INK_CODA_BEGIN &&
                        getenv("INK_CODA_MATCH_NORM"))
                      x[i] = a * match;
                    else if (fresh && layer == 0 &&
                             getenv("INK_L0_EMBED_MIX")) {
                      /* Soft wipe↔keep: x = attn + α·embed (α=0≡wipe, α=1≡KEEP_RES). */
                      float aemb = (float)atof(getenv("INK_L0_EMBED_MIX"));
                      x[i] = a + aemb * inp_sa[i];
                    } else
#endif
                      x[i] = fresh ? a : (inp_sa[i] + a);
                  }
                  } /* do_clamp scope */
                }
                st->layers_with_attn++;
                did_attn = 1;
#ifndef INK_FREESTANDING
                if (dump_prelude && pass == 0 && layer >= 0 && layer < 5) {
                  char path[160];
                  FILE *f;
                  snprintf(path, sizeof(path), "/tmp/fs_prelude_p%d_attn%d.f32",
                           pos, layer);
                  f = fopen(path, "wb");
                  if (f) {
                    fwrite(attn_h, sizeof(float), (size_t)INK_HIDDEN, f);
                    fclose(f);
                  }
                }
                /* INK_DUMP_L0_SERIES=1: append per-pos L0 tensors (attn path). */
                if (layer == 0 && getenv("INK_DUMP_L0_SERIES")) {
                  FILE *f;
                  f = fopen("/tmp/fs_l0_series_y.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(attn_y, sizeof(float), (size_t)INK_Q_DIM, f);
                    fclose(f);
                  }
                  f = fopen("/tmp/fs_l0_series_h.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(attn_h, sizeof(float), (size_t)INK_HIDDEN, f);
                    fclose(f);
                  }
                  f = fopen("/tmp/fs_l0_series_x.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(x, sizeof(float), (size_t)INK_HIDDEN, f);
                    fclose(f);
                  }
                  f = fopen("/tmp/fs_l0_series_q.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(q, sizeof(float), (size_t)INK_Q_DIM, f);
                    fclose(f);
                  }
                  f = fopen("/tmp/fs_l0_series_k.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(k, sizeof(float), (size_t)INK_KV_DIM, f);
                    fclose(f);
                  }
                  f = fopen("/tmp/fs_l0_series_v.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(v, sizeof(float), (size_t)INK_KV_DIM, f);
                    fclose(f);
                  }
                  f = fopen("/tmp/fs_l0_series_sink.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(sink, sizeof(float), (size_t)INK_N_HEAD_Q, f);
                    fclose(f);
                  }
                  f = fopen("/tmp/fs_l0_series_inq.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(in_q, sizeof(float), (size_t)INK_HIDDEN, f);
                    fclose(f);
                  }
                }
                /* INK_DUMP_L5_KV_SERIES=1: append post-sconv/post-rms K,V @ L5p0.
                 * Compare row-wise to /tmp/strata_attn_v5/{K,V}.f32 (135×1024). */
                if (layer == 5 && pass == 0 && getenv("INK_DUMP_L5_KV_SERIES")) {
                  FILE *f;
                  f = fopen("/tmp/fs_l5_series_k.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(k, sizeof(float), (size_t)INK_KV_DIM, f);
                    fclose(f);
                  }
                  f = fopen("/tmp/fs_l5_series_v.f32", pos == 0 ? "wb" : "ab");
                  if (f) {
                    fwrite(v, sizeof(float), (size_t)INK_KV_DIM, f);
                    fclose(f);
                  }
                }
                if (probe_scr && pos == probe_pos && layer >= 17) {
                  float p2140 = -1e30f, p220 = -1e30f, p63 = -1e30f, l2 = 0.f;
                  int ii;
                  for (ii = 0; ii < INK_HIDDEN; ii++)
                    l2 += x[ii] * x[ii];
                  ink_unembed_logits(pack, manifest_json, man_n, x, 2140, 1,
                                     &p2140, probe_scr);
                  ink_unembed_logits(pack, manifest_json, man_n, x, 220, 1,
                                     &p220, probe_scr);
                  ink_unembed_logits(pack, manifest_json, man_n, x, 63, 1, &p63,
                                     probe_scr);
                  fprintf(stderr,
                          "layer_probe_attn L=%02d pass=%d 2140=%.4f 220=%.4f "
                          "63=%.4f gap=%.4f l2=%.4g n_bank=%d blk=%d\n",
                          layer, pass, p2140, p220, p63, p220 - p2140, l2,
                          n_bank, block_start);
                }
#endif
              }
            }
          }
        }
      }
      if (!did_attn)
        memcpy(x, xn, INK_HIDDEN * sizeof(float));
    }

    /* First layer of each block: push layer input into the depth bank
     * AFTER attention mix (matches llama.cpp inkling2 build_layer). */
    if (block_start && n_bank < INK_ATTN_RES_BANK
#ifndef INK_FREESTANDING
        && !(layer == 0 && getenv("INK_L0_NO_BANK_PUSH"))
#endif
    ) {
      const float *bank_src = inp_sa;
#ifndef INK_FREESTANDING
      /* Ablations: what Strata might bank at L0 (flint/llama = inp_sa=embed).
       * INK_L0_BANK_PUSH_ATTN → post-wipe attn (x)
       * INK_L0_BANK_PUSH_SUM  → embed+attn
       * INK_L0_BANK_PUSH_MIX=α → attn + α·embed */
      if (layer == 0) {
        if (getenv("INK_L0_BANK_PUSH_ATTN"))
          bank_src = x;
        else if (getenv("INK_L0_BANK_PUSH_SUM")) {
          for (i = 0; i < INK_HIDDEN; i++)
            tmp[i] = inp_sa[i] + x[i];
          bank_src = tmp;
        } else if (getenv("INK_L0_BANK_PUSH_MIX")) {
          float aemb = (float)atof(getenv("INK_L0_BANK_PUSH_MIX"));
          for (i = 0; i < INK_HIDDEN; i++)
            tmp[i] = x[i] + aemb * inp_sa[i];
          bank_src = tmp;
        }
      }
#endif
      memcpy(bank + (size_t)n_bank * INK_HIDDEN, bank_src,
             (size_t)INK_HIDDEN * sizeof(float));
      n_bank++;
      /* Snapshots for next-pass msg bank (llama/HF keep [v12] only). */
      if (layer == INK_CORE_BEGIN) {
        memcpy(core_v1, inp_sa, (size_t)INK_HIDDEN * sizeof(float));
        have_core_v1 = 1;
      }
      if (layer == INK_CORE_BEGIN + INK_ATTN_RES_BLOCK) {
        memcpy(core_v2, inp_sa, (size_t)INK_HIDDEN * sizeof(float));
        have_core_v2 = 1;
      }
    }

    /* mlp_res mix then MoE (+ mlp controller on pass>0). */
    fmt_num_suffix(name, sizeof(name), "model.llm.attn_res.mlp_queries.", layer);
    mq = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
    if (mq && n >= (size_t)INK_HIDDEN * sizeof(float)) {
      int raw_mlp = 0;
      const float *mlp_cur = x;
#ifndef INK_FREESTANDING
      raw_mlp = getenv("INK_MIX_RAW") || getenv("INK_MIX_RAW_MLP") ? 1 : 0;
      /* L0 wipe keeps stream x:=attn but MoE mix cur can see embed+attn.
       * INK_L0_MOE_CUR_KEEP ≡ α=1 ; INK_L0_MOE_CUR_MIX=α soft. Stream unchanged.
       * INK_L0_MOE_CUR_ATTN: opposite — MoE cur:=attn_h while stream may keep
       * embed (KEEP_RES / EMBED_MIX). Tests MoE0 poison under stream-keep. */
      if (layer == 0 && block_start && getenv("INK_L0_MOE_CUR_ATTN")) {
        mlp_cur = attn_h;
      } else if (layer == 0 && block_start &&
                 (getenv("INK_L0_MOE_CUR_KEEP") ||
                  getenv("INK_L0_MOE_CUR_MIX"))) {
        float aemb = getenv("INK_L0_MOE_CUR_KEEP")
                         ? 1.0f
                         : (float)atof(getenv("INK_L0_MOE_CUR_MIX"));
        for (i = 0; i < INK_HIDDEN; i++)
          tmp[i] = x[i] + aemb * inp_sa[i];
        mlp_cur = tmp;
      }
#endif
      attn_res_mix_ex(bank, n_bank, mlp_cur, mq, mix, sn_scratch, raw_mlp);
    } else
      memcpy(mix, x, (size_t)INK_HIDDEN * sizeof(float));
    if (pass > 0 && layer >= INK_CORE_BEGIN && layer < INK_CORE_END &&
        prev_n_bank > 0
#ifndef INK_FREESTANDING
        && !getenv("INK_SKIP_CTRL")
#endif
    ) {
      /* MLP gate currently nets negative with QKV at long n; default skip.
       * INK_CTRL_MLP / INK_CTRL_ONLY=mlp re-enable. */
      int do_mlp = 0;
#ifndef INK_FREESTANDING
      const char *only = getenv("INK_CTRL_ONLY");
      if (getenv("INK_CTRL_MLP") || (only && strcmp(only, "mlp") == 0) ||
          (only && strcmp(only, "all") == 0))
        do_mlp = 1;
      if (getenv("INK_SKIP_CTRL_MLP"))
        do_mlp = 0;
#endif
      if (do_mlp
#ifndef INK_FREESTANDING
          && (!getenv("INK_CTRL_MLP_LAST") || pass == (INK_LOOP_PASSES - 1))
#endif
      ) {
        const float *cdn, *cg, *cf;
        fmt_layer_tensor(name, sizeof(name), layer,
                         "controllers.mlp.down_weight");
        cdn = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer,
                         "controllers.mlp.gain_weight");
        cg = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
        fmt_layer_tensor(name, sizeof(name), layer,
                         "controllers.mlp.forget_weight");
        cf = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
#ifndef INK_FREESTANDING
        if (getenv("INK_CTRL_MLP_REMSG") && cp_q) {
          int ci = layer - INK_CORE_BEGIN;
          const float *frow = cp_q + (size_t)(2 * ci + 1) * INK_HIDDEN;
          int raw_msg = getenv("INK_MIX_RAW") || getenv("INK_MIX_RAW_MSG") ? 1 : 0;
          attn_res_mix_ex(prev_bank, prev_n_bank, prev_out, frow, msg_mlp,
                          sn_scratch, raw_msg);
        }
#endif
        if (cdn && cg && cf)
          loop_control(mix, msg_mlp, cdn, cg, cf, mix, g64, cat, rn_a, rn_b);
      }
    }
    {
      size_t mn = 0;
      fmt_layer_tensor(name, sizeof(name), layer, "mlp_norm.weight");
      mlp_norm = (const float *)trunk_blob(pack, manifest_json, man_n, name, &mn);
      if (mlp_norm && mn >= (size_t)INK_HIDDEN * sizeof(float))
        ink_rmsnorm(mix, mlp_norm, INK_HIDDEN, 1e-6f, xn);
      else
        memcpy(xn, mix, INK_HIDDEN * sizeof(float));
    }

    for (i = 0; i < INK_HIDDEN; i++) {
      if (!ink_isfinitef(xn[i]) || ink_fabsf(xn[i]) < 1e-30f)
        xn[i] = 0.0f;
      else if (xn[i] > 1e4f)
        xn[i] = 1e4f;
      else if (xn[i] < -1e4f)
        xn[i] = -1e4f;
    }

#ifndef INK_FREESTANDING
    {
      int skip_moe = 0;
      if (getenv("INK_SKIP_MOE") ||
          (getenv("INK_SKIP_MOE_CODA") && layer >= INK_CODA_BEGIN) ||
          (getenv("INK_SKIP_MOE_LOCAL") && layer_is_local(layer)) ||
          (getenv("INK_SKIP_MOE_PRELUDE") && layer < 5) ||
          (getenv("INK_SKIP_MOE_LAYER") &&
           atoi(getenv("INK_SKIP_MOE_LAYER")) == layer))
        skip_moe = 1;
      else if (getenv("INK_SKIP_MOE_LAYERS")) {
        const char *p = getenv("INK_SKIP_MOE_LAYERS");
        while (*p) {
          int v = 0;
          while (*p == ' ' || *p == ',')
            p++;
          if (!*p)
            break;
          while (*p >= '0' && *p <= '9')
            v = v * 10 + (*p++ - '0');
          if (v == layer)
            skip_moe = 1;
        }
      }
      if (skip_moe) {
        st->moe_layers_run++;
        goto after_moe;
      }
    }
#endif
    if (moe_layer_from_pack(pack, manifest_json, man_n, layer, xn, moe_y) == 0) {
      const float *mlp_sc;
      fmt_layer_tensor(name, sizeof(name), layer, "mlp_sconv.weight");
      mlp_sc = (const float *)trunk_blob(pack, manifest_json, man_n, name, &n);
      if (mlp_sc && post_sconv &&
          n >= (size_t)INK_HIDDEN * INK_SCONV_TAPS * 4u
#ifndef INK_FREESTANDING
          && !getenv("INK_SKIP_SCONV") && !getenv("INK_SKIP_POST_SCONV")
          && !getenv("INK_SKIP_MLP_SCONV")
#endif
      ) {
#ifndef INK_FREESTANDING
        /* Soft mix on mlp_sconv: 0≡keep moe_y, 1≡full sconv.
         * INK_MLP_SCONV_MIX=f ; optional INK_MLP_SCONV_MIX_LOCAL=1. */
        if (getenv("INK_MLP_SCONV_MIX")) {
          int only_local = getenv("INK_MLP_SCONV_MIX_LOCAL") != NULL;
          if (!only_local || layer_is_local(layer)) {
            float m = (float)atof(getenv("INK_MLP_SCONV_MIX"));
            if (m <= 0.0f)
              goto after_mlp_sconv; /* keep raw moe_y */
            memcpy(tmp, moe_y, (size_t)INK_HIDDEN * sizeof(float));
            hidden_sconv_res(mlp_sc, moe_y,
                             post_sconv_slot(post_sconv, layer, pass, 1), xn, 1,
                             layer);
            if (m < 1.0f) {
              for (i = 0; i < INK_HIDDEN; i++)
                moe_y[i] = tmp[i] + m * (moe_y[i] - tmp[i]);
            }
            st->layers_with_sconv++;
            goto after_mlp_sconv;
          }
        }
#endif
        hidden_sconv_res(mlp_sc, moe_y,
                         post_sconv_slot(post_sconv, layer, pass, 1), tmp, 1,
                         layer);
        st->layers_with_sconv++;
#ifndef INK_FREESTANDING
      after_mlp_sconv:;
#endif
      }
      {
        float moe_sc = 1.0f;
#ifndef INK_FREESTANDING
        /* INK_MOE_SCALE is already applied once inside moe_layer_from_pack
         * (MOE_SCALE_MUL); INK_MOE_SCALE_LAYER=L,f or CSV L,f:L2,f2… scales
         * here so INK_MOE_SCALE is not squared. */
        {
          const char *ml = getenv("INK_MOE_SCALE_LAYER");
          if (ml && ml[0]) {
            const char *p = ml;
            while (*p) {
              int tl = 0;
              float tf = 1.0f;
              while (*p == ' ' || *p == ':')
                p++;
              if (!*p)
                break;
              while (*p >= '0' && *p <= '9')
                tl = tl * 10 + (*p++ - '0');
              if (*p == ',')
                p++;
              tf = (float)atof(p);
              while (*p && *p != ':')
                p++;
              if (tl == layer) {
                moe_sc = tf;
                break;
              }
            }
          }
        }
#endif
        for (i = 0; i < INK_HIDDEN; i++) {
          float dy = moe_sc * moe_y[i];
          moe_y[i] = dy;
          x[i] += dy;
        }
#ifndef INK_FREESTANDING
        if (dump_prelude && pass == 0 && layer >= 0 && layer < 5) {
          char path[160];
          FILE *f;
          snprintf(path, sizeof(path), "/tmp/fs_prelude_p%d_moe%d.f32", pos,
                   layer);
          f = fopen(path, "wb");
          if (f) {
            fwrite(moe_y, sizeof(float), (size_t)INK_HIDDEN, f);
            fclose(f);
          }
        }
#endif
      }
      st->moe_layers_run++;
#ifndef INK_FREESTANDING
      /* After MoE at coda block-start: re-scale residual to ||inp_sa||.
       * Tries to keep MATCH_NORM direction while allowing MoE to edit it. */
      if (block_start && layer >= INK_CODA_BEGIN &&
          getenv("INK_CODA_MATCH_POST")) {
        float n_in = 0.f, n_x = 0.f, sc;
        int j;
        for (j = 0; j < INK_HIDDEN; j++) {
          n_in += inp_sa[j] * inp_sa[j];
          n_x += x[j] * x[j];
        }
        n_in = ink_sqrtf(n_in);
        n_x = ink_sqrtf(n_x);
        sc = (n_x > 1e-6f) ? (n_in / n_x) : 1.0f;
        {
          const char *ms = getenv("INK_CODA_MATCH_SCALE");
          if (ms && ms[0])
            sc *= (float)atof(ms);
        }
        for (j = 0; j < INK_HIDDEN; j++)
          x[j] *= sc;
      }
#endif
    }
#ifndef INK_FREESTANDING
    else if (getenv("INK_STRICT")) {
      /* Validation: first mandatory MoE miss aborts with named visit. */
      fprintf(stderr,
              "INK_STRICT MoE FAIL visit=%d layer=%d pass=%d "
              "(moe_ok_so_far=%d)\n",
              visit, layer, pass, st->moe_layers_run);
      st->ok = 0;
      arena->used = mark0;
      return -11;
    }
  after_moe:;
#endif

    /* Next-pass msg bank: llama/HF skip prelude + first core block → [v12]
     * only (+ pass output as mix cur). INK_CTRL_BANK2 restores [v6,v12]. */
    if (layer == INK_CORE_END - 1) {
      memcpy(prev_out, x, (size_t)INK_HIDDEN * sizeof(float));
      prev_n_bank = 0;
#ifndef INK_FREESTANDING
      if (getenv("INK_CTRL_BANK2") && have_core_v1 &&
          prev_n_bank < INK_ATTN_RES_BANK) {
        memcpy(prev_bank + (size_t)prev_n_bank * INK_HIDDEN, core_v1,
               (size_t)INK_HIDDEN * sizeof(float));
        prev_n_bank++;
      }
#endif
      if (have_core_v2 && prev_n_bank < INK_ATTN_RES_BANK) {
        memcpy(prev_bank + (size_t)prev_n_bank * INK_HIDDEN, core_v2,
               (size_t)INK_HIDDEN * sizeof(float));
        prev_n_bank++;
      }
    }

    st->visits_ok++;
#ifndef INK_FREESTANDING
    if (probe_scr && pos == probe_pos) {
      float p2140 = -1e30f, p220 = -1e30f, p63 = -1e30f;
      ink_unembed_logits(pack, manifest_json, man_n, x, 2140, 1, &p2140,
                         probe_scr);
      ink_unembed_logits(pack, manifest_json, man_n, x, 220, 1, &p220,
                         probe_scr);
      ink_unembed_logits(pack, manifest_json, man_n, x, 63, 1, &p63,
                         probe_scr);
      {
        float l2 = 0.f;
        int ii;
        for (ii = 0; ii < INK_HIDDEN; ii++)
          l2 += x[ii] * x[ii];
        fprintf(stderr,
                "layer_probe visit=%02d L=%02d pass=%d 2140=%.4f 220=%.4f "
                "63=%.4f gap=%.4f l2=%.4g n_bank=%d\n",
                visit, layer, pass, p2140, p220, p63, p220 - p2140, l2,
                n_bank);
      }
    }
#endif
  }

  /* Final attn_res output mix before unembed (Inkling output_query). */
  {
    size_t oq_n = 0;
    const float *oq =
        (const float *)trunk_blob(pack, manifest_json, man_n,
                                  "model.llm.attn_res.output_query", &oq_n);
#ifndef INK_FREESTANDING
    if (getenv("INK_SKIP_OUTQ"))
      oq = NULL;
#endif
    if (oq && oq_n >= (size_t)INK_HIDDEN * sizeof(float) && n_bank > 0) {
      int raw_oq = 0;
#ifndef INK_FREESTANDING
      raw_oq = getenv("INK_MIX_RAW") || getenv("INK_MIX_RAW_OUTQ") ? 1 : 0;
#endif
      attn_res_mix_ex(bank, n_bank, x, oq, mix, sn_scratch, raw_oq);
      memcpy(x, mix, (size_t)INK_HIDDEN * sizeof(float));
    }
#ifndef INK_FREESTANDING
    if (probe_scr && pos == probe_pos) {
      float p2140 = -1e30f, p220 = -1e30f, p63 = -1e30f;
      ink_unembed_logits(pack, manifest_json, man_n, x, 2140, 1, &p2140,
                         probe_scr);
      ink_unembed_logits(pack, manifest_json, man_n, x, 220, 1, &p220,
                         probe_scr);
      ink_unembed_logits(pack, manifest_json, man_n, x, 63, 1, &p63,
                         probe_scr);
      fprintf(stderr,
              "layer_probe OUTQ 2140=%.4f 220=%.4f 63=%.4f gap=%.4f n_bank=%d\n",
              p2140, p220, p63, p220 - p2140, n_bank);
    }
#endif
  }

  memcpy(x_out, x, INK_HIDDEN * sizeof(float));
  for (i = 0; i < INK_HIDDEN; i++)
    l2 += (double)x_out[i] * (double)x_out[i];
  st->l2_out = l2;
#ifndef INK_FREESTANDING
  /* INK_STRICT: every completed visit must have run MoE (or SKIP_MOE stand-in).
   * Default stays soft (moe_layers_run > 0) for partial ablations. */
  if (getenv("INK_STRICT")) {
    st->ok = (st->visits_ok == INK_LAYER_VISITS &&
              st->moe_layers_run == INK_LAYER_VISITS)
                 ? 1
                 : 0;
    if (!st->ok)
      fprintf(stderr,
              "INK_STRICT forward incomplete visits_ok=%d moe_layers_run=%d "
              "(need %d/%d)\n",
              st->visits_ok, st->moe_layers_run, INK_LAYER_VISITS,
              INK_LAYER_VISITS);
  } else
#endif
    st->ok =
        (st->visits_ok == INK_LAYER_VISITS && st->moe_layers_run > 0) ? 1 : 0;
  arena->used = mark0;
  return st->ok ? 0 : -10;
}

int ink_forward_48(const ink_pack *pack, const char *manifest_json, size_t man_n,
                   ink_arena *arena, const float *x_in, float *x_out,
                   ink_forward_stats *st) {
  ink_kv_store store;
  void *kv_mem, *sc_mem, *post_mem;
  size_t kv_need = ink_kv_bytes(1);
  size_t sc_need = ink_kv_sconv_bytes();
  size_t post_need = ink_post_sconv_bytes();
  kv_mem = ink_arena_alloc(arena, kv_need, 64);
  sc_mem = ink_arena_alloc(arena, sc_need, 64);
  post_mem = ink_arena_alloc(arena, post_need, 64);
  if (!kv_mem || !sc_mem || !post_mem ||
      ink_kv_init(&store, 1, kv_mem, kv_need) != 0)
    return -2;
  memset(sc_mem, 0, sc_need);
  memset(post_mem, 0, post_need);
  return ink_forward_48_kv(pack, manifest_json, man_n, arena, &store, sc_mem,
                           post_mem, /*pos=*/0, x_in, x_out, st);
}
