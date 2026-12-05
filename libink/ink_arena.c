#include "ink_arena.h"

void ink_arena_init(ink_arena *a, void *mem, size_t bytes) {
  if (!a)
    return;
  a->base = (unsigned char *)mem;
  a->size = bytes;
  a->used = 0;
}

void ink_arena_reset(ink_arena *a) {
  if (a)
    a->used = 0;
}

void *ink_arena_alloc(ink_arena *a, size_t bytes, size_t align) {
  size_t off, pad;
  void *p;
  if (!a || !a->base || align == 0)
    return NULL;
  off = a->used;
  pad = (align - (off % align)) % align;
  if (off + pad + bytes > a->size)
    return NULL;
  off += pad;
  p = a->base + off;
  a->used = off + bytes;
  return p;
}
