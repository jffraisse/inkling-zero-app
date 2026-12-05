#include "ink_fixture.h"

#include <string.h>

int ink_fixture_open(ink_fixture *fx, const void *base, size_t bytes_hint) {
  const unsigned char *u;
  uint32_t n, ver;
  uint64_t total;
  if (!fx || !base)
    return -1;
  memset(fx, 0, sizeof(*fx));
  if (bytes_hint < INK_FIXTURE_HDR + 24)
    return -2;
  u = (const unsigned char *)base;
  if (memcmp(u, "STRATA", 6) != 0)
    return -3;
  if (memcmp(u + INK_FIXTURE_HDR, INK_FIXTURE_MAGIC, 6) != 0)
    return -4;
  memcpy(&ver, u + INK_FIXTURE_HDR + 8, 4);
  memcpy(&n, u + INK_FIXTURE_HDR + 12, 4);
  memcpy(&total, u + INK_FIXTURE_HDR + 16, 8);
  if (ver != 1 || n == 0 || n > 256)
    return -5;
  if (total < INK_FIXTURE_HDR + 24 + (size_t)n * sizeof(ink_fixture_ent))
    return -6;
  if (bytes_hint < (size_t)total)
    return -7;
  fx->base = u;
  fx->bytes = (size_t)total;
  fx->n = n;
  fx->ents = (const ink_fixture_ent *)(u + INK_FIXTURE_HDR + 24);
  return 0;
}

const void *ink_fixture_get(const ink_fixture *fx, const char *name,
                            size_t *out_size) {
  uint32_t i;
  if (!fx || !name)
    return NULL;
  for (i = 0; i < fx->n; i++) {
    if (strncmp(fx->ents[i].name, name, INK_FIXTURE_NAME) == 0) {
      if (fx->ents[i].offset + fx->ents[i].size > fx->bytes)
        return NULL;
      if (out_size)
        *out_size = (size_t)fx->ents[i].size;
      return fx->base + fx->ents[i].offset;
    }
  }
  return NULL;
}
