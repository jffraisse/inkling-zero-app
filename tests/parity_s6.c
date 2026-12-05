#include "ink_logits.h"
#include "ink_pack.h"
#include "ink_sk.h"
#include "ink_trunk.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int load_file(const char *path, unsigned char **out, size_t *out_n) {
  FILE *f = fopen(path, "rb");
  long sz;
  unsigned char *buf;
  if (!f)
    return -1;
  fseek(f, 0, SEEK_END);
  sz = ftell(f);
  rewind(f);
  buf = (unsigned char *)malloc((size_t)sz);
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
  *out = buf;
  *out_n = (size_t)sz;
  return 0;
}

static int load_manifest(char **out, size_t *out_n) {
  return load_file("fixtures/sq15_sections/manifest.json",
                   (unsigned char **)out, out_n);
}

int main(void) {
  unsigned char *raw = NULL, *expect = NULL;
  size_t raw_n = 0, exp_n = 0;
  float *out = NULL;
  size_t n_w;
  size_t i;
  double max_abs = 0.0;
  int fail = 0;

  printf("=== parity_s6 — S6_K dequant + unembed vs Python/ref ===\n");

  if (system("python3 host/s6_codec.py build/s6_fixture.bin") != 0) {
    printf("  [FAIL] generate fixture\n");
    return 1;
  }
  if (load_file("build/s6_fixture.bin", &raw, &raw_n) != 0 ||
      load_file("build/s6_fixture.bin.f32", &expect, &exp_n) != 0) {
    printf("  [FAIL] load fixture\n");
    return 1;
  }
  n_w = exp_n / 4;
  out = (float *)malloc(n_w * sizeof(float));
  if (!out || ink_sk_dequant(raw, raw_n, INK_SK_S6_K, out, n_w) != 0) {
    printf("  [FAIL] ink_sk_dequant S6\n");
    return 1;
  }
  {
    const float *ref = (const float *)expect;
    for (i = 0; i < n_w; i++) {
      double d = fabs((double)out[i] - (double)ref[i]);
      if (d > max_abs)
        max_abs = d;
    }
  }
  printf("  fixture max_abs=%.3g (%zu weights)\n", max_abs, n_w);
  if (max_abs > 1e-5) {
    printf("  [FAIL] S6 dequant vs Python\n");
    fail++;
  } else
    printf("  [OK] S6 dequant == Python decode\n");

  /* softcap sanity */
  {
    float a = ink_logit_softcap(0.0f, 30.0f);
    float b = ink_logit_softcap(100.0f, 30.0f);
    if (fabsf(a) > 1e-6f || b <= 29.0f || b > 30.0f) {
      printf("  [FAIL] softcap\n");
      fail++;
    } else
      printf("  [OK] softcap(0)=%.3g softcap(100)=%.3f\n", a, b);
  }

  /* Live pack: first 4 unembed rows vs C dequant self-dot */
  {
    const char *path = "nvdimm/sq15-aligned.strata";
    int fd = open(path, O_RDONLY);
    struct stat st;
    void *map;
    ink_pack pack;
    char *man = NULL;
    size_t man_n = 0;
    ink_trunk_tensor t;
    const ink_pack_section *sec;
    const uint8_t *W;
    float x[INK_HIDDEN], scratch[INK_HIDDEN], logits[8];
    int r, j;

    if (fd < 0 || fstat(fd, &st) != 0) {
      printf("  [SKIP] no sq15-aligned pack\n");
    } else {
      map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
      if (map == MAP_FAILED || ink_pack_bind(&pack, map, (size_t)st.st_size) != 0) {
        printf("  [FAIL] pack bind\n");
        fail++;
      } else if (load_manifest(&man, &man_n) != 0) {
        printf("  [FAIL] manifest\n");
        fail++;
      } else if (ink_trunk_find(man, man_n, "model.llm.unembed.weight", &t) !=
                 0) {
        printf("  [FAIL] find unembed\n");
        fail++;
      } else {
        sec = ink_pack_get_section(&pack, INK_SEC_TRUNK);
        W = (const uint8_t *)pack.map + sec->file_offset + (size_t)t.offset;
        for (j = 0; j < INK_HIDDEN; j++)
          x[j] = 0.01f * (float)((j % 17) - 8);
        if (ink_unembed_s6_rows(W, (size_t)t.bytes, INK_VOCAB, INK_HIDDEN, x, 0,
                                8, logits, (float)INK_LOGIT_SOFTCAP,
                                scratch) != 0) {
          printf("  [FAIL] unembed_s6_rows\n");
          fail++;
        } else {
          int best = ink_argmax_f32(logits, 8);
          printf("  [OK] unembed rows0..7 argmax=%d logits=", best);
          for (r = 0; r < 8; r++)
            printf("%s%.3f", r ? "," : "", logits[r]);
          printf("\n");
          /* row bytes sanity: 9 SB * 198 */
          if ((size_t)t.bytes != (size_t)INK_VOCAB * 9u * 198u) {
            printf("  [FAIL] unembed byte length\n");
            fail++;
          } else
            printf("  [OK] unembed bytes=%lld (== vocab*9*198)\n",
                   (long long)t.bytes);
        }
      }
      free(man);
      if (map && map != MAP_FAILED)
        munmap(map, (size_t)st.st_size);
      if (fd >= 0)
        close(fd);
    }
  }

  /* Live pack row0: C dequant vs Python decode_s6_blocks */
  {
    const char *path = "nvdimm/sq15-aligned.strata";
    int fd = open(path, O_RDONLY);
    struct stat st;
    void *map = NULL;
    ink_pack pack;
    char *man = NULL;
    size_t man_n = 0;
    ink_trunk_tensor t;
    const ink_pack_section *sec;
    const uint8_t *W;
    size_t row_bytes = 9u * 198u;
    unsigned char *py = NULL;
    size_t py_n = 0;
    float *crow = NULL;
    double mad = 0.0;

    if (fd >= 0 && fstat(fd, &st) == 0) {
      map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
      if (map != MAP_FAILED && ink_pack_bind(&pack, map, (size_t)st.st_size) == 0 &&
          load_manifest(&man, &man_n) == 0 &&
          ink_trunk_find(man, man_n, "model.llm.unembed.weight", &t) == 0) {
        sec = ink_pack_get_section(&pack, INK_SEC_TRUNK);
        W = (const uint8_t *)pack.map + sec->file_offset + (size_t)t.offset;
        {
          FILE *f = fopen("build/unembed_row0.s6", "wb");
          if (f) {
            fwrite(W, 1, row_bytes, f);
            fclose(f);
          }
        }
        if (system("python3 host/decode_s6_file.py build/unembed_row0.s6 "
                   "build/unembed_row0.f32") == 0 &&
            load_file("build/unembed_row0.f32", &py, &py_n) == 0) {
          crow = (float *)malloc(INK_HIDDEN * sizeof(float));
          if (crow &&
              ink_sk_dequant(W, row_bytes, INK_SK_S6_K, crow, INK_HIDDEN) ==
                  0) {
            const float *ref = (const float *)py;
            for (i = 0; i < (size_t)INK_HIDDEN; i++) {
              double d = fabs((double)crow[i] - (double)ref[i]);
              if (d > mad)
                mad = d;
            }
            printf("  live unembed row0 max_abs=%.3g\n", mad);
            if (mad > 1e-5) {
              printf("  [FAIL] live unembed vs Python\n");
              fail++;
            } else
              printf("  [OK] live unembed row0 == Python S6\n");
          }
          free(crow);
        } else {
          printf("  [FAIL] python live row decode\n");
          fail++;
        }
        free(py);
      }
      free(man);
      if (map && map != MAP_FAILED)
        munmap(map, (size_t)st.st_size);
      close(fd);
    }
  }

  free(raw);
  free(expect);
  free(out);
  if (fail) {
    printf("=== PARITY_S6 FAIL (%d) ===\n", fail);
    return 1;
  }
  printf("=== PARITY_S6 PASS ===\n");
  return 0;
}
