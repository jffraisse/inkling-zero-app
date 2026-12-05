/* INKZ01 directory living after a 4 KiB STRATA header on NVDIMM/fixture. */
#ifndef INK_FIXTURE_H
#define INK_FIXTURE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INK_FIXTURE_MAGIC "INKZ01"
#define INK_FIXTURE_HDR 4096
#define INK_FIXTURE_NAME 32

typedef struct ink_fixture_ent {
  char name[INK_FIXTURE_NAME];
  uint64_t offset; /* absolute from image base */
  uint64_t size;
} ink_fixture_ent;

typedef struct ink_fixture {
  const unsigned char *base;
  size_t bytes; /* total image size from INKZ header */
  uint32_t n;
  const ink_fixture_ent *ents; /* points into image */
} ink_fixture;

/* Validate STRATA@0 + INKZ01@4096. */
int ink_fixture_open(ink_fixture *fx, const void *base, size_t bytes);

/* Lookup blob by name; returns pointer into image or NULL. */
const void *ink_fixture_get(const ink_fixture *fx, const char *name,
                            size_t *out_size);

#ifdef __cplusplus
}
#endif
#endif
