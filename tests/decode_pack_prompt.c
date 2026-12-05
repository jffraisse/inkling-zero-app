/* Host mirror of freestanding inkling decode (libink + SQ-15 NVDIMM file).
 * Not OpenCode / Strata :8080 — same pack path the guest binds.
 */
#include "ink_arena.h"
#include "ink_decode.h"
#include "ink_pack.h"
#include "prompt_threejs.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int load_file(const char *path, char **out, size_t *out_n) {
  FILE *f = fopen(path, "rb");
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

int main(int argc, char **argv) {
  const char *pack_path = "nvdimm/sq15-aligned.strata";
  const char *man_path = "fixtures/sq15_sections/manifest.json";
  const char *out_path = "build/pack-threejs-artifact.txt";
  const char *prompt = ink_prompt_threejs;
  int n_new = 8;
  int fd;
  struct stat sb;
  void *map;
  void *amem;
  char *man = NULL;
  size_t man_n = 0;
  ink_pack pack;
  ink_arena arena;
  ink_decode_stats dst;
  char out[512];
  int n, i;

  for (i = 1; i < argc; i++) {
    if (!strncmp(argv[i], "--out=", 6))
      out_path = argv[i] + 6;
    else if (!strncmp(argv[i], "--n=", 4))
      n_new = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--pack=", 7))
      pack_path = argv[i] + 7;
  }

  fd = open(pack_path, O_RDONLY);
  if (fd < 0) {
    perror(pack_path);
    return 1;
  }
  fstat(fd, &sb);
  map = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) {
    perror("mmap");
    return 1;
  }
  if (ink_pack_bind(&pack, map, (size_t)sb.st_size) != 0) {
    fprintf(stderr, "pack bind FAIL\n");
    return 1;
  }
  if (load_file(man_path, &man, &man_n) != 0) {
    fprintf(stderr, "manifest FAIL %s\n", man_path);
    return 1;
  }

  amem = malloc(512u << 20);
  if (!amem) {
    fprintf(stderr, "arena alloc FAIL\n");
    return 1;
  }
  ink_arena_init(&arena, amem, 512u << 20);

  printf("decode_pack threejs prompt_bytes=%zu n_new=%d\n", strlen(prompt),
         n_new);
  n = ink_decode_pack_ex(&arena, &pack, man, man_n, prompt, out, (int)sizeof(out),
                         n_new, &dst);
  if (n < 1 || !dst.ok) {
    fprintf(stderr, "DECODE PACK FAIL n=%d\n", n);
    return 1;
  }
  printf("out=%s\n", out);
  printf("PERF tag=threejs-pack prompt_bytes=%d gen_tokens=%d "
         "prefill_cycles=%llu gen_cycles=%llu\n",
         dst.prompt_bytes, dst.gen_tokens,
         (unsigned long long)dst.prefill_cycles,
         (unsigned long long)dst.gen_cycles);
  printf("=== DECODE PACK PASS ===\n");

  {
    FILE *of = fopen(out_path, "wb");
    if (!of) {
      perror(out_path);
      return 1;
    }
    fprintf(of, "---BEGIN ARTIFACT tag=threejs-pack---\n%s\n---END ARTIFACT---\n",
            out);
    fprintf(of,
            "PERF tag=threejs-pack prompt_bytes=%d gen_tokens=%d "
            "prefill_cycles=%llu gen_cycles=%llu\n",
            dst.prompt_bytes, dst.gen_tokens,
            (unsigned long long)dst.prefill_cycles,
            (unsigned long long)dst.gen_cycles);
    fclose(of);
    printf("wrote %s\n", out_path);
  }

  free(man);
  free(amem);
  munmap(map, (size_t)sb.st_size);
  close(fd);
  return 0;
}
