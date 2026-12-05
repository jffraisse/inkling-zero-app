#include <unistd.h>
/* Ablation: prefill + probe logits. Full vocab top only if INK_DUMP_TOP=1. */
#include "ink_arena.h"
#include "ink_pack.h"
#include "ink_forward.h"
#include "ink_logits.h"
#include "ink_tok.h"
#include "ink_kv.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define VOCAB 200058
#define TOP_N 32

static void *map_file(const char *p, size_t *n) {
  int fd = open(p, O_RDONLY);
  struct stat sb;
  void *m;
  if (fd < 0)
    return 0;
  fstat(fd, &sb);
  m = mmap(0, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  *n = sb.st_size;
  return m == MAP_FAILED ? 0 : m;
}

static int load(const char *p, char **o, size_t *n) {
  FILE *f = fopen(p, "rb");
  long sz;
  char *b;
  if (!f)
    return -1;
  fseek(f, 0, SEEK_END);
  sz = ftell(f);
  rewind(f);
  b = malloc((size_t)sz + 1);
  if (fread(b, 1, (size_t)sz, f) != (size_t)sz) {
    fclose(f);
    free(b);
    return -1;
  }
  fclose(f);
  b[sz] = 0;
  *o = b;
  *n = (size_t)sz;
  return 0;
}

static float probe_one(ink_pack *pack, char *man, size_t man_n, const float *x,
                       float *scratch, int id) {
  float logit = -1e30f;
  if (id < 0 || id >= VOCAB)
    return logit;
  if (ink_unembed_logits(pack, man, man_n, x, id, 1, &logit, scratch) != 0)
    return -1e30f;
  return logit;
}

int main(int argc, char **argv) {
  int max_tok = 8;
  int gold_id = -1;
  int dump_top = getenv("INK_DUMP_TOP") != NULL;
  const char *pack_path = "nvdimm/sq15-aligned.strata";
  const char *ids_path = "fixtures/tokenizer/prompt_threejs.ids";
  const char *man_path = "fixtures/sq15_sections/manifest.json";
  int ai;
  size_t pn, idn;
  void *pm, *im;
  char *man;
  size_t man_n;

  for (ai = 1; ai < argc; ai++) {
    if (!strncmp(argv[ai], "--n=", 4))
      max_tok = atoi(argv[ai] + 4);
    else if (!strncmp(argv[ai], "--ids=", 6))
      ids_path = argv[ai] + 6;
    else if (!strncmp(argv[ai], "--pack=", 7))
      pack_path = argv[ai] + 7;
    else if (!strncmp(argv[ai], "--gold=", 7))
      gold_id = atoi(argv[ai] + 7);
    else if (argv[ai][0] != '-') {
      /* positional: n [gold] — compat /tmp/ablate2 */
      if (max_tok == 8 && ai == 1)
        max_tok = atoi(argv[ai]);
      else if (gold_id < 0)
        gold_id = atoi(argv[ai]);
    }
  }

  pm = map_file(pack_path, &pn);
  im = map_file(ids_path, &idn);
  if (!pm || !im) {
    fprintf(stderr, "VERDICT decode_ok=FAIL reason=mmap pack=%s ids=%s\n",
            pack_path, ids_path);
    return 2;
  }
  if (load(man_path, &man, &man_n) != 0) {
    fprintf(stderr, "VERDICT decode_ok=FAIL reason=manifest\n");
    return 2;
  }
  ink_pack pack;
  ink_tok_ids ids;
  if (ink_pack_bind(&pack, pm, pn) != 0 || ink_tok_bind_ids(&ids, im, idn) != 0) {
    fprintf(stderr, "VERDICT decode_ok=FAIL reason=bind\n");
    return 2;
  }
  printf("ablate pack=%s ids=%s n_ids=%u max_tok=%d strict=%d\n", pack_path,
         ids_path, ids.n, max_tok, getenv("INK_STRICT") ? 1 : 0);
  void *amem = malloc(512u << 20);
  ink_arena a;
  ink_arena_init(&a, amem, 512u << 20);
  size_t kv_need = ink_kv_bytes(ids.n + 8), sc = ink_kv_sconv_bytes(),
         ps = ink_post_sconv_bytes();
  void *kvm = ink_arena_alloc(&a, kv_need, 64),
       *scm = ink_arena_alloc(&a, sc, 64), *psm = ink_arena_alloc(&a, ps, 64);
  ink_kv_store kv;
  ink_kv_init(&kv, ids.n + 8, kvm, kv_need);
  memset(scm, 0, sc);
  memset(psm, 0, ps);
  float *x = ink_arena_alloc(&a, INK_HIDDEN * sizeof(float), 64),
        *y = ink_arena_alloc(&a, INK_HIDDEN * sizeof(float), 64);
  int n = ids.n < (uint32_t)max_tok ? (int)ids.n : max_tok;
  ink_forward_stats st;
  size_t mark;
  for (int t = 0; t < n; t++) {
    ink_embed_token(&pack, man, man_n, (int)ids.ids[t], x);
    mark = a.used;
    int rc = ink_forward_48_kv(&pack, man, man_n, &a, &kv, scm, psm, t, x, y,
                               &st);
    a.used = mark;
    if (rc != 0) {
      printf("fwd fail t=%d rc=%d visits_ok=%d moe=%d\n", t, rc, st.visits_ok,
             st.moe_layers_run);
      fprintf(stderr, "VERDICT decode_ok=FAIL reason=forward t=%d rc=%d\n", t,
              rc);
      return 1;
    }
    memcpy(x, y, INK_HIDDEN * sizeof(float));
  }
  float *scratch = malloc(2304 * sizeof(float));
  float s2140 = probe_one(&pack, man, man_n, x, scratch, 2140);
  float s24529 = probe_one(&pack, man, man_n, x, scratch, 24529);
  float s220 = probe_one(&pack, man, man_n, x, scratch, 220);
  float s82 = probe_one(&pack, man, man_n, x, scratch, 82);
  float s63 = probe_one(&pack, man, man_n, x, scratch, 63);
  float s150195 = probe_one(&pack, man, man_n, x, scratch, 150195);
  float s150509 = probe_one(&pack, man, man_n, x, scratch, 150509);
  float sgold = (gold_id >= 0) ? probe_one(&pack, man, man_n, x, scratch, gold_id)
                               : -1e30f;
  int best = 2140;
  float best_s = s2140;
  if (s220 > best_s) {
    best_s = s220;
    best = 220;
  }
  if (s82 > best_s) {
    best_s = s82;
    best = 82;
  }
  if (s63 > best_s) {
    best_s = s63;
    best = 63;
  }
  if (s150195 > best_s) { best_s = s150195; best = 150195; }
  if (s150509 > best_s) { best_s = s150509; best = 150509; }
  if (s24529 > best_s) {
    best_s = s24529;
    best = 24529;
  }
  if (gold_id >= 0 && sgold > best_s) {
    best_s = sgold;
    best = gold_id;
  }
  if (dump_top) {
    float *logits = malloc(2048 * sizeof(float));
    int top_id[TOP_N];
    float top_s[TOP_N];
    for (int i = 0; i < TOP_N; i++) {
      top_id[i] = -1;
      top_s[i] = -1e30f;
    }
    best = 0;
    best_s = -1e30f;
    for (int row0 = 0; row0 < VOCAB; row0 += 2048) {
      int nr = VOCAB - row0;
      if (nr > 2048)
        nr = 2048;
      ink_unembed_logits(&pack, man, man_n, x, row0, nr, logits, scratch);
      for (int i = 0; i < nr; i++) {
        float s = logits[i];
        int id = row0 + i;
        if (s > best_s) {
          best_s = s;
          best = id;
        }
        for (int k = 0; k < TOP_N; k++) {
          if (s > top_s[k]) {
            for (int j = TOP_N - 1; j > k; j--) {
              top_s[j] = top_s[j - 1];
              top_id[j] = top_id[j - 1];
            }
            top_s[k] = s;
            top_id[k] = id;
            break;
          }
        }
      }
    }
    printf("after_prefill_n=%d best=%d score=%.4f probe2140=%.4f "
           "probe24529=%.4f probe220=%.4f probe82=%.4f probe63=%.4f "
           "gold=%d probe_gold=%.4f probe150195=%.4f probe150509=%.4f l2=%.4g attn=%d moe=%d\n",
           n, best, best_s, s2140, s24529, s220, s82, s63, gold_id, sgold,
           s150195, s150509, st.l2_out, st.layers_with_attn, st.moe_layers_run);
    for (int k = 0; k < TOP_N; k++)
      printf("  #%d id=%d score=%.4f\n", k + 1, top_id[k], top_s[k]);
    free(logits);
  } else {
    /* best among probes only — enough for 2140-vs-220 attack loops */
    printf("after_prefill_n=%d best=%d score=%.4f probe2140=%.4f "
           "probe24529=%.4f probe220=%.4f probe82=%.4f probe63=%.4f "
           "gold=%d probe_gold=%.4f probe150195=%.4f probe150509=%.4f l2=%.4g attn=%d moe=%d\n",
           n, best, best_s, s2140, s24529, s220, s82, s63, gold_id, sgold,
           s150195, s150509, st.l2_out, st.layers_with_attn, st.moe_layers_run);
  }
  printf("VERDICT decode_ok=PASS best=%d score=%.4f probe2140=%.4f "
         "probe220=%.4f n=%d\n",
         best, best_s, s2140, s220, n);
  fflush(stdout);
  return 0;
}
