#ifndef INK_SK_H
#define INK_SK_H

#include "ink_pack.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  INK_SK_QK = 256, /* S*_K superblock */
  INK_SK_SUB = 64,
  INK_SK_NUM_SUB = 4,
  INK_SK_NVFP4_QK = 64,   /* SF4 / NVFP4 block */
  INK_SK_NVFP4_BYTES = 36,
  INK_SK_SF4_HDR = 16 /* 4×f32: amax_gu, denom_gu, amax_dn, denom_dn */
};

typedef enum ink_sk_code {
  INK_SK_S1_25 = 0,
  INK_SK_S1_5 = 1,
  INK_SK_S2_K = 2,
  INK_SK_S3_K = 3,
  INK_SK_S4_K = 4,
  INK_SK_S5_K = 5,
  INK_SK_S6_K = 6,
  INK_SK_S8_K = 8,
  INK_SK_SF4 = 15, /* lossless NVFP4 + F32 amax/denom (.strata v1.1) */
  INK_SK_MX8 = 16,
  INK_SK_UNKNOWN = 255
} ink_sk_code;

typedef struct ink_expert_body_layout {
  int hidden;
  int inter;
  int sq_xd_elems; /* fp16 scales (S*_K only); 0 for SF4 */
  size_t sq_xd_bytes;
  size_t hdr_bytes; /* 16 for SF4, else 0 */
  size_t n_blk_gu;  /* weight blocks */
  size_t n_blk_dn;
  size_t blk_bytes_gu;
  size_t blk_bytes_dn;
  size_t gu_offset;
  size_t dn_offset;
  size_t raw_bytes;
  size_t aligned_bytes;
  ink_sk_code gu_code;
  ink_sk_code dn_code;
} ink_expert_body_layout;

typedef struct ink_sf4_header {
  float amax_gu;
  float denom_gu; /* typically 2688 = 224*12 */
  float amax_dn;
  float denom_dn;
} ink_sf4_header;

size_t ink_sk_superblock_bytes(ink_sk_code code);

int ink_expert_body_compute(ink_sk_code gu, ink_sk_code dn, int hidden, int inter,
                            ink_expert_body_layout *out);

int ink_sf4_header_parse(const uint8_t *hdr16, ink_sf4_header *out);

/* Dequant n weights from S3_K / S4_K bytes (n % 256 == 0). */
int ink_sk_dequant(const uint8_t *raw, size_t raw_bytes, ink_sk_code code,
                   float *out, size_t n_weights);

/* Normalized 64-wide Walsh–Hadamard (s_xform=2); n % 64 == 0. */
void ink_fwht64_f32(const float *in, float *out, size_t n);

/* Dequant n weights from contiguous NVFP4/SF4 blocks (n % 64 == 0), then * (amax/denom). */
int ink_sf4_dequant(const uint8_t *blocks, size_t bytes, float amax, float denom,
                    float *out, size_t n_weights);

/* Dot SF4 row (n_weights % 64 == 0) with x[0..n_weights) without materializing the row. */
float ink_sf4_dot(const uint8_t *blocks, size_t n_weights, float amax, float denom,
                  const float *x);

/* Fused SF4 expert: on-disk gu is up||gate. No full FP32 gu/dn buffers. */
int ink_sf4_expert_situ(const uint8_t *gu_blocks, size_t gu_bytes,
                        const uint8_t *dn_blocks, size_t dn_bytes, float amax_gu,
                        float denom_gu, float amax_dn, float denom_dn,
                        const float *x, int hidden, int inter, float scale,
                        float gate_cap, float up_cap, float *y_accum);

/* Dot S*_K weights [start, start+n) (flat) with x[0..n); handles partial superblocks. */
float ink_sk_dot(const uint8_t *raw, ink_sk_code code, size_t start, size_t n,
                 const float *x);

/* Fused S3/S4/S5_K expert: gu is gate||up; sq_xd_dn[inter] fp16 prefix on body. */
int ink_sk_expert_situ(const uint8_t *body, size_t body_n, ink_sk_code gu_c,
                       ink_sk_code dn_c, const float *x, int hidden, int inter,
                       float scale, float gate_cap, float up_cap, int apply_sq_xd,
                       float *y_accum);

float ink_fp16_to_f32(uint16_t h);

#ifdef __cplusplus
}
#endif
#endif
