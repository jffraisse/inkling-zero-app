#include "ink_arena.h"
#include "ink_attn_extra.h"
#include "ink_forward.h"
#include "ink_math.h"
#include "ink_pack.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int load_manifest(char **out, size_t *out_n) {
  FILE *f = fopen("fixtures/sq15_sections/manifest.json", "rb");
  long sz;
  char *buf;
  if (!f)
    return -1;
  fseek(f, 0, SEEK_END);
  sz = ftell(f);
  rewind(f);
  buf = (char *)malloc((size_t)sz + 1);
  if (!buf) {
    fclose(f);
    return -2;
  }
  if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
    free(buf);
    fclose(f);
    return -3;
  }
  fclose(f);
  buf[sz] = 0;
  *out = buf;
  *out_n = (size_t)sz;
  return 0;
}

int main(void) {
  const char *path = "nvdimm/sq15-aligned.strata";
  int fd;
  struct stat st;
  void *map;
  ink_pack pack;
  ink_arena arena;
  void *amem;
  char *man = NULL;
  size_t man_n = 0;
  float x[INK_HIDDEN], y[INK_HIDDEN];
  ink_forward_stats fst;
  int i, rc;
  float sink;
  float scores[8];
  float rel[16], proj[16 * 1024];
  float w[INK_HIDDEN * 4], st3[INK_HIDDEN * 3], xin[INK_HIDDEN], ysc[INK_HIDDEN];

  printf("=== visits48 + attn extras (SQ-15 aligned) ===\n");
  fd = open(path, O_RDONLY);
  if (fd < 0) {
    perror(path);
    return 1;
  }
  fstat(fd, &st);
  map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) {
    perror("mmap");
    return 1;
  }
  if (ink_pack_bind(&pack, map, (size_t)st.st_size) != 0) {
    printf("bind FAIL\n");
    return 1;
  }
  printf("  [OK] pack bind bytes=%zu sections=%u\n", pack.bytes, pack.num_sections);
  if (pack.bytes < (10UL << 30)) {
    printf("pack too small for full SQ-15\n");
    return 1;
  }

  /* attn extra unit */
  memset(w, 0, sizeof(w));
  memset(st3, 0, sizeof(st3));
  for (i = 0; i < INK_HIDDEN; i++) {
    xin[i] = 0.01f;
    w[i * 4 + 3] = 1.0f;
  }
  if (ink_sconv_step(w, INK_HIDDEN, xin, st3, ysc) != 0) {
    printf("sconv FAIL\n");
    return 1;
  }
  printf("  [OK] sconv step\n");
  memset(rel, 0, sizeof(rel));
  rel[0] = 1.0f;
  memset(proj, 0, sizeof(proj));
  proj[0 * 1024 + 0] = 0.5f;
  memset(scores, 0, sizeof(scores));
  ink_attn_add_rel_bias(scores, 8, 0, proj, rel);
  printf("  [OK] rel bias scores[0]=%.3f\n", scores[0]);
  sink = ink_attn_sink_logit(xin, xin, 64);
  printf("  [OK] sink logit finite=%d\n", ink_isfinitef(sink));

  if (load_manifest(&man, &man_n) != 0) {
    printf("manifest FAIL\n");
    return 1;
  }
  amem = malloc(64u << 20);
  ink_arena_init(&arena, amem, 64u << 20);
  for (i = 0; i < INK_HIDDEN; i++)
    x[i] = 0.02f * (float)((i % 19) - 9);
  rc = ink_forward_48(&pack, man, man_n, &arena, x, y, &fst);
  printf("  visits=%d sconv=%d sink=%d rel=%d attn=%d moe=%d l2=%.3f rc=%d\n",
         fst.visits_ok, fst.layers_with_sconv, fst.layers_with_sink,
         fst.layers_with_rel, fst.layers_with_attn, fst.moe_layers_run,
         ink_sqrtf((float)fst.l2_out),
         rc);
  if (rc != 0 || !fst.ok) {
    printf("=== VISITS48 FAIL ===\n");
    return 1;
  }

  /* embed token 0 */
  if (ink_embed_token(&pack, man, man_n, 1, x) != 0) {
    printf("embed FAIL\n");
    return 1;
  }
  {
    float s = 0.0f;
    for (i = 0; i < INK_HIDDEN; i++)
      s += x[i] * x[i];
    printf("  [OK] embed token1 L2=%.3f\n", ink_sqrtf(s));
  }

  printf("=== VISITS48 PASS ===\n");
  free(man);
  free(amem);
  munmap(map, (size_t)st.st_size);
  close(fd);
  return 0;
}
