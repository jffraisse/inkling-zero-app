#ifndef INK_TRUNK_H
#define INK_TRUNK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_trunk_tensor {
  char name[256];
  char format[32];
  uint64_t offset; /* within section 1 (trunk arena) */
  uint64_t bytes;
  int shape[8];
  int ndim;
} ink_trunk_tensor;

/* Find first trunk_tensors[] object whose name matches exactly. */
int ink_trunk_find(const char *manifest_json, size_t n, const char *name,
                   ink_trunk_tensor *out);

#ifdef __cplusplus
}
#endif
#endif
