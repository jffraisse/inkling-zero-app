#ifndef INK_ARENA_H
#define INK_ARENA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_arena {
  unsigned char *base;
  size_t size;
  size_t used;
} ink_arena;

void ink_arena_init(ink_arena *a, void *mem, size_t bytes);
void *ink_arena_alloc(ink_arena *a, size_t bytes, size_t align);
void ink_arena_reset(ink_arena *a);

#ifdef __cplusplus
}
#endif
#endif
