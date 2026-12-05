#include "ink_arena.h"

#include <stddef.h>

#ifdef INK_FREESTANDING
/* Bump arena has no real free — track LIFO frames so MoE scratch is reused
 * within a single forward (48 layers × ~30 MiB would otherwise OOM the 512 MiB
 * guest arena mid-decode). */
enum { INK_FS_STACK = 32 };
static ink_arena *g_fs_arena;
static void *g_fs_ptrs[INK_FS_STACK];
static size_t g_fs_before[INK_FS_STACK];
static int g_fs_nsp;

void ink_fs_set_arena(ink_arena *a) {
  g_fs_arena = a;
  g_fs_nsp = 0;
}

void *ink_fs_malloc(size_t n) {
  size_t before;
  void *p;
  if (!g_fs_arena)
    return 0;
  before = g_fs_arena->used;
  /* Drop stale frames if the caller rewound arena->used underneath us. */
  while (g_fs_nsp > 0 && g_fs_before[g_fs_nsp - 1] > before)
    g_fs_nsp--;
  p = ink_arena_alloc(g_fs_arena, n ? n : 1, 16);
  if (!p)
    return 0;
  if (g_fs_nsp < INK_FS_STACK) {
    g_fs_ptrs[g_fs_nsp] = p;
    g_fs_before[g_fs_nsp] = before;
    g_fs_nsp++;
  }
  return p;
}

void ink_fs_free(void *p) {
  if (!p || !g_fs_arena || g_fs_nsp < 1)
    return;
  if (g_fs_ptrs[g_fs_nsp - 1] != p)
    return; /* only strict LIFO */
  g_fs_nsp--;
  g_fs_arena->used = g_fs_before[g_fs_nsp];
}

long strtol(const char *s, char **end, int base) {
  long v = 0;
  int sign = 1;
  if (!s) {
    if (end)
      *end = (char *)s;
    return 0;
  }
  while (*s == ' ' || *s == '\t')
    s++;
  if (*s == '-') {
    sign = -1;
    s++;
  } else if (*s == '+')
    s++;
  if (base != 10 && base != 0)
    base = 10;
  while (*s >= '0' && *s <= '9') {
    v = v * 10 + (*s - '0');
    s++;
  }
  if (end)
    *end = (char *)s;
  return v * sign;
}
#endif

void *memcpy(void *dst, const void *src, size_t n) {
  unsigned char *d = (unsigned char *)dst;
  const unsigned char *s = (const unsigned char *)src;
  while (n--)
    *d++ = *s++;
  return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
  unsigned char *d = (unsigned char *)dst;
  const unsigned char *s = (const unsigned char *)src;
  if (d == s || n == 0)
    return dst;
  if (d < s) {
    while (n--)
      *d++ = *s++;
  } else {
    d += n;
    s += n;
    while (n--)
      *--d = *--s;
  }
  return dst;
}

void *memset(void *dst, int c, size_t n) {
  unsigned char *d = (unsigned char *)dst;
  while (n--)
    *d++ = (unsigned char)c;
  return dst;
}

int memcmp(const void *a, const void *b, size_t n) {
  const unsigned char *x = (const unsigned char *)a;
  const unsigned char *y = (const unsigned char *)b;
  while (n--) {
    if (*x != *y)
      return (int)*x - (int)*y;
    x++;
    y++;
  }
  return 0;
}

size_t strlen(const char *s) {
  size_t n = 0;
  while (s[n])
    n++;
  return n;
}

int strncmp(const char *a, const char *b, size_t n) {
  while (n--) {
    unsigned char ca = (unsigned char)*a++;
    unsigned char cb = (unsigned char)*b++;
    if (ca != cb)
      return (int)ca - (int)cb;
    if (ca == 0)
      return 0;
  }
  return 0;
}
