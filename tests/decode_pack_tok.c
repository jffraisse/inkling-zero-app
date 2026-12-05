/* Host: BPE prompt ids + pack forward + full-vocab unembed + detok. */
#include "ink_arena.h"
#include "ink_decode.h"
#include "ink_pack.h"
#include "ink_tok.h"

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

static void *map_file(const char *path, size_t *out_n) {
  int fd = open(path, O_RDONLY);
  struct stat sb;
  void *m;
  if (fd < 0)
    return NULL;
  fstat(fd, &sb);
  m = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (m == MAP_FAILED)
    return NULL;
  *out_n = (size_t)sb.st_size;
  return m;
}

int main(int argc, char **argv) {
  const char *pack_path = "nvdimm/sq15-aligned.strata";
  const char *man_path = "fixtures/sq15_sections/manifest.json";
  const char *detok_path = "fixtures/tokenizer/detok.bin";
  const char *ids_path = "fixtures/tokenizer/prompt_threejs.ids";
  const char *out_path = "build/pack-threejs-artifact.txt";
  int n_new = 16;
  int i;
  void *pack_map, *detok_map, *ids_map, *amem, *tok_arena;
  size_t pack_n = 0, detok_n = 0, ids_n = 0;
  char *man = NULL;
  size_t man_n = 0;
  ink_pack pack;
  ink_arena arena;
  ink_tok_table tok;
  ink_tok_ids pids;
  ink_decode_stats st;
  char out[8192];
  int n;

  for (i = 1; i < argc; i++) {
    if (!strncmp(argv[i], "--n=", 4))
      n_new = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--out=", 6))
      out_path = argv[i] + 6;
  }

  pack_map = map_file(pack_path, &pack_n);
  detok_map = map_file(detok_path, &detok_n);
  ids_map = map_file(ids_path, &ids_n);
  if (!pack_map || !detok_map || !ids_map) {
    fprintf(stderr, "mmap FAIL pack/detok/ids\n");
    return 1;
  }
  if (ink_pack_bind(&pack, pack_map, pack_n) != 0 ||
      load_file(man_path, &man, &man_n) != 0) {
    fprintf(stderr, "pack/manifest FAIL\n");
    return 1;
  }
  tok_arena = malloc(8u << 20);
  amem = malloc(512u << 20);
  if (!tok_arena || !amem) {
    fprintf(stderr, "arena FAIL\n");
    return 1;
  }
  if (ink_tok_bind_detok(&tok, detok_map, detok_n, tok_arena, 8u << 20) != 0 ||
      ink_tok_bind_ids(&pids, ids_map, ids_n) != 0) {
    fprintf(stderr, "tok bind FAIL\n");
    return 1;
  }
  ink_arena_init(&arena, amem, 512u << 20);
  setvbuf(stdout, NULL, _IONBF, 0);
  printf("decode_pack_tok prompt_ids=%u n_new=%d vocab=%u\n", pids.n, n_new,
         tok.n);
  n = ink_decode_pack_tok_ex(&arena, &pack, man, man_n, &pids, &tok, out,
                             (int)sizeof(out), n_new, &st);
  if (n < 1 || !st.ok) {
    fprintf(stderr, "DECODE PACK TOK FAIL n=%d\n", n);
    return 1;
  }
  printf("out=%s\n", out);
  printf("PERF tag=threejs-pack-tok prompt_tokens=%d gen_tokens=%d "
         "prefill_cycles=%llu gen_cycles=%llu\n",
         st.prompt_bytes, st.gen_tokens,
         (unsigned long long)st.prefill_cycles,
         (unsigned long long)st.gen_cycles);
  printf("=== DECODE PACK TOK PASS ===\n");
  {
    FILE *of = fopen(out_path, "wb");
    if (!of)
      return 1;
    fprintf(of, "---BEGIN ARTIFACT tag=threejs-pack-tok---\n%s\n---END ARTIFACT---\n",
            out);
    fprintf(of,
            "PERF tag=threejs-pack-tok prompt_tokens=%d gen_tokens=%d "
            "prefill_cycles=%llu gen_cycles=%llu\n",
            st.prompt_bytes, st.gen_tokens,
            (unsigned long long)st.prefill_cycles,
            (unsigned long long)st.gen_cycles);
    fclose(of);
    printf("wrote %s\n", out_path);
  }
  free(man);
  free(amem);
  free(tok_arena);
  munmap(pack_map, pack_n);
  munmap(detok_map, detok_n);
  munmap(ids_map, ids_n);
  return 0;
}
