#ifndef INK_TOK_H
#define INK_TOK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_tok_table {
  const unsigned char *base;
  size_t bytes;
  uint32_t n; /* vocab padded */
  const unsigned char **piece; /* n pointers into base payload (arena) */
  uint16_t *plen;              /* n lengths (arena) */
  int ok;
} ink_tok_table;

typedef struct ink_tok_ids {
  const uint32_t *ids;
  uint32_t n;
  int ok;
} ink_tok_ids;

/* Bind INKT detok.bin (ver=1). piece/plen filled via arena. */
int ink_tok_bind_detok(ink_tok_table *t, const void *map, size_t bytes,
                       void *arena_mem, size_t arena_bytes);

/* Bind INKP prompt ids blob. */
int ink_tok_bind_ids(ink_tok_ids *ids, const void *map, size_t bytes);

/* Append UTF-8 for token id into out; returns bytes written or <0. */
int ink_tok_append_id(const ink_tok_table *t, uint32_t id, char *out, int out_cap,
                      int out_used);

#ifdef __cplusplus
}
#endif
#endif
