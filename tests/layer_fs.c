/* Host proof: ink_pack_bind + INKZ fixture + layer0 (no mmap of strata). */
#include "ink_arena.h"
#include "ink_fixture.h"
#include "ink_layer.h"
#include "ink_math.h"
#include "ink_pack.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(void) {
  const char *path = "nvdimm/inkling-fixture.bin";
  int fd;
  struct stat st;
  void *map;
  ink_pack pack;
  ink_fixture fx;
  ink_arena arena;
  void *amem;
  ink_layer0_stats stt;
  int i, rc;

  printf("=== layer-fs (bind + fixture layer0) ===\n");
  fd = open(path, O_RDONLY);
  if (fd < 0) {
    perror(path);
    return 1;
  }
  if (fstat(fd, &st) != 0) {
    perror("fstat");
    return 1;
  }
  map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED) {
    perror("mmap");
    return 1;
  }
  if (ink_pack_bind(&pack, map, 4096) != 0) {
    printf("pack bind FAIL\n");
    return 1;
  }
  printf("  [OK] pack bind sections=%u\n", pack.num_sections);
  if (ink_fixture_open(&fx, map, (size_t)st.st_size) != 0) {
    printf("fixture open FAIL\n");
    return 1;
  }
  printf("  [OK] fixture n=%u bytes=%zu\n", fx.n, fx.bytes);

  amem = malloc(512u << 20);
  if (!amem) {
    printf("arena alloc FAIL\n");
    return 1;
  }
  ink_arena_init(&arena, amem, 512u << 20);
  rc = ink_layer0_from_fixture(&fx, &arena, &stt);
  if (rc != 0 || !stt.ok) {
    printf("layer0 FAIL rc=%d\n", rc);
    return 1;
  }
  printf("  router ids=");
  for (i = 0; i < 8; i++)
    printf("%s%d", i ? "," : "", stt.router_ids[i]);
  printf("\n  L2 in=%.6f out=%.6f\n", ink_sqrtf((float)stt.l2_in),
         ink_sqrtf((float)stt.l2_out));
  printf("=== LAYER-FS PASS ===\n");
  free(amem);
  munmap(map, (size_t)st.st_size);
  close(fd);
  return 0;
}
