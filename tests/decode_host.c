#include "ink_arena.h"
#include "ink_decode.h"
#include "ink_fixture.h"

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
  ink_fixture fx;
  ink_arena arena;
  void *amem;
  char out[128];
  int n, i, ascii = 0;

  printf("=== decode-host (48 visits + ASCII) ===\n");
  fd = open(path, O_RDONLY);
  if (fd < 0) {
    perror(path);
    return 1;
  }
  fstat(fd, &st);
  map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (map == MAP_FAILED)
    return 1;
  if (ink_fixture_open(&fx, map, (size_t)st.st_size) != 0)
    return 1;
  amem = malloc(512u << 20);
  ink_arena_init(&arena, amem, 512u << 20);
  n = ink_decode_ascii(&arena, &fx, "hi", out, (int)sizeof(out), 32);
  if (n < 8) {
    printf("FAIL n=%d\n", n);
    return 1;
  }
  for (i = 0; i < n; i++) {
    if (out[i] >= 32 && out[i] <= 126)
      ascii++;
  }
  printf("  out=%s\n", out);
  printf("  ascii=%d/%d\n", ascii, n);
  if (ascii != n)
    return 1;
  printf("=== DECODE ASCII PASS ===\n");
  free(amem);
  munmap(map, (size_t)st.st_size);
  close(fd);
  return 0;
}
