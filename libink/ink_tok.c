#include "ink_tok.h"

#include "ink_arena.h"

#include <string.h>

int ink_tok_bind_detok(ink_tok_table *t, const void *map, size_t bytes,
                       void *arena_mem, size_t arena_bytes) {
  const unsigned char *u;
  uint32_t ver, n, i;
  size_t pos;
  ink_arena a;

  if (!t || !map || bytes < 12 || !arena_mem)
    return -1;
  memset(t, 0, sizeof(*t));
  u = (const unsigned char *)map;
  if (memcmp(u, "INKT", 4) != 0)
    return -2;
  memcpy(&ver, u + 4, 4);
  memcpy(&n, u + 8, 4);
  if (ver != 1 || n == 0 || n > 300000)
    return -3;
  ink_arena_init(&a, arena_mem, arena_bytes);
  t->piece = (const unsigned char **)ink_arena_alloc(
      &a, (size_t)n * sizeof(unsigned char *), 8);
  t->plen = (uint16_t *)ink_arena_alloc(&a, (size_t)n * sizeof(uint16_t), 8);
  if (!t->piece || !t->plen)
    return -4;
  pos = 12;
  for (i = 0; i < n; i++) {
    uint16_t ln;
    if (pos + 2 > bytes)
      return -5;
    memcpy(&ln, u + pos, 2);
    pos += 2;
    if (pos + ln > bytes)
      return -6;
    t->plen[i] = ln;
    t->piece[i] = u + pos;
    pos += ln;
  }
  t->base = u;
  t->bytes = bytes;
  t->n = n;
  t->ok = 1;
  return 0;
}

int ink_tok_bind_ids(ink_tok_ids *ids, const void *map, size_t bytes) {
  const unsigned char *u;
  uint32_t ver, n;
  if (!ids || !map || bytes < 12)
    return -1;
  memset(ids, 0, sizeof(*ids));
  u = (const unsigned char *)map;
  if (memcmp(u, "INKP", 4) != 0)
    return -2;
  memcpy(&ver, u + 4, 4);
  memcpy(&n, u + 8, 4);
  if (ver != 1 || n == 0)
    return -3;
  if (bytes < 12u + (size_t)n * 4u)
    return -4;
  ids->ids = (const uint32_t *)(u + 12);
  ids->n = n;
  ids->ok = 1;
  return 0;
}

int ink_tok_append_id(const ink_tok_table *t, uint32_t id, char *out, int out_cap,
                      int out_used) {
  uint16_t ln;
  int i;
  if (!t || !t->ok || !out || out_cap < 1)
    return -1;
  if (id >= t->n)
    return -2;
  ln = t->plen[id];
  if (out_used + (int)ln >= out_cap)
    return -3;
  for (i = 0; i < (int)ln; i++)
    out[out_used + i] = (char)t->piece[id][i];
  return out_used + (int)ln;
}
