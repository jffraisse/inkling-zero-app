#ifndef INK_PACK_H
#define INK_PACK_H

#include "ink_abi.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INK_STRATA_MAGIC "STRATA"
#define INK_STRATA_PAGE 4096
#define INK_STRATA_NUM_SECTIONS 6
#define INK_STRATA_EXPERT_ENTRY_SIZE 32
#define INK_STRATA_N_PHYSICAL_EXPERT (INK_N_LAYER * INK_N_EXPERT) /* 3072 */

enum {
  INK_SEC_MANIFEST = 0, /* zstd JSON */
  INK_SEC_TRUNK = 1,    /* GPU trunk tensors */
  INK_SEC_ENGRAM = 2,
  INK_SEC_RANK_MAP = 3, /* expert directory */
  INK_SEC_BODIES = 4,   /* expert bodies */
  INK_SEC_SELFCHECK = 5
};

typedef struct ink_pack_section {
  uint64_t file_offset;
  uint64_t byte_length;
  uint8_t sha256[32];
  uint32_t section_id;
  uint32_t flags;
  uint64_t reserved;
} ink_pack_section;

typedef struct ink_pack {
  int fd;
  const void *map;
  size_t bytes;
  uint32_t version; /* best-effort from magic minor/flags */
  uint32_t flags;
  uint16_t profile; /* 0=tiered */
  uint16_t num_sections;
  ink_pack_section section[INK_STRATA_NUM_SECTIONS];
  int ok; /* 1 if magic + TOC parsed */
} ink_pack;

/* One SQ-15 / strata-v1 expert directory row (section 3). */
typedef struct ink_expert_entry {
  uint16_t expert_id; /* 0..127 within layer */
  uint8_t gu_code_id;
  uint8_t dn_code_id;
  uint16_t cluster_id;
  uint16_t flags;
  uint64_t body_offset; /* relative to section 4 */
  uint32_t body_bytes;
  uint32_t dn_offset; /* within body */
  uint32_t aux_offset_0;
  uint32_t aux_offset_1;
} ink_expert_entry;

/* mmap readonly; fills pack + TOC. Returns 0 on magic+TOC OK, <0 on error.
 * Unavailable under INK_FREESTANDING — use ink_pack_bind. */
int ink_pack_open(ink_pack *p, const char *path);
void ink_pack_close(ink_pack *p);

/* Bind an already-mapped view (NVDIMM / fixture / mmap). No ownership. */
int ink_pack_bind(ink_pack *p, const void *base, size_t bytes);

/* Parse TOC from an already-mapped / buffered 4 KiB header frame. */
int ink_pack_parse_header(ink_pack *p, const void *frame, size_t frame_bytes);

const ink_pack_section *ink_pack_get_section(const ink_pack *p,
                                              uint32_t section_id);

/* Decode one expert entry from 32 raw bytes. Returns 0 on OK. */
int ink_expert_entry_unpack(ink_expert_entry *e, const void *raw32);

/* Parse first n_expect entries from rank-map blob (SQ-15: 3072). */
int ink_pack_parse_rank_map(const void *rank_map, size_t bytes, int n_expect,
                            ink_expert_entry *out, int *out_n);

/* Bind into ink_model.pack / pack_bytes (does not take ownership beyond open). */
void ink_model_bind_pack(ink_model *m, const ink_pack *p);

/* Tiny JSON key helpers for SQ-15 manifest (string/int only, no nest walk). */
int ink_json_find_string(const char *json, size_t n, const char *key, char *out,
                         size_t out_cap);
int ink_json_find_int(const char *json, size_t n, const char *key, long *out);

/* Pread `len` bytes at absolute file offset into dst (no full mmap required). */
int ink_file_pread(const char *path, uint64_t offset, void *dst, size_t len);

#ifdef __cplusplus
}
#endif
#endif
