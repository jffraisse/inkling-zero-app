#include "ink_sk.h"

#include "ink_math.h"
#include <string.h>
#include <stdlib.h>

size_t ink_sk_superblock_bytes(ink_sk_code code) {
  switch (code) {
  case INK_SK_S1_25:
    return 48;
  case INK_SK_S1_5:
    return 58;
  case INK_SK_S2_K:
    return 70;
  case INK_SK_S3_K:
    return 102;
  case INK_SK_S4_K:
    return 134;
  case INK_SK_S5_K:
    return 166;
  case INK_SK_S6_K:
    return 198;
  case INK_SK_S8_K:
    return 262;
  case INK_SK_SF4:
    return INK_SK_NVFP4_BYTES;
  default:
    return 0;
  }
}

float ink_fp16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t f;
  float out;

  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      uint32_t e = 127 - 14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      f = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  memcpy(&out, &f, sizeof(out));
  return out;
}

int ink_sf4_header_parse(const uint8_t *hdr16, ink_sf4_header *out) {
  if (!hdr16 || !out)
    return -1;
  memcpy(&out->amax_gu, hdr16 + 0, 4);
  memcpy(&out->denom_gu, hdr16 + 4, 4);
  memcpy(&out->amax_dn, hdr16 + 8, 4);
  memcpy(&out->denom_dn, hdr16 + 12, 4);
  if (!(out->denom_gu > 0.0f) || !(out->denom_dn > 0.0f))
    return -2;
  return 0;
}

int ink_expert_body_compute(ink_sk_code gu, ink_sk_code dn, int hidden, int inter,
                            ink_expert_body_layout *out) {
  size_t sb_gu, sb_dn;

  if (!out || hidden <= 0 || inter <= 0)
    return -1;
  if ((2 * inter * hidden) % 64 != 0 || (hidden * inter) % 64 != 0)
    return -2;

  memset(out, 0, sizeof(*out));
  out->hidden = hidden;
  out->inter = inter;
  out->gu_code = gu;
  out->dn_code = dn;

  if (gu == INK_SK_SF4 && dn == INK_SK_SF4) {
    /* [4×f32 hdr] | gu NVFP4 | dn NVFP4 | pad4k — no sq_xd */
    out->sq_xd_elems = 0;
    out->sq_xd_bytes = 0;
    out->hdr_bytes = INK_SK_SF4_HDR;
    out->blk_bytes_gu = INK_SK_NVFP4_BYTES;
    out->blk_bytes_dn = INK_SK_NVFP4_BYTES;
    out->n_blk_gu = (size_t)(2 * inter * hidden) / (size_t)INK_SK_NVFP4_QK;
    out->n_blk_dn = (size_t)(hidden * inter) / (size_t)INK_SK_NVFP4_QK;
    out->gu_offset = out->hdr_bytes;
    out->dn_offset = out->hdr_bytes + out->n_blk_gu * out->blk_bytes_gu;
    out->raw_bytes = out->dn_offset + out->n_blk_dn * out->blk_bytes_dn;
    out->aligned_bytes =
        ((out->raw_bytes + INK_STRATA_PAGE - 1) / INK_STRATA_PAGE) * INK_STRATA_PAGE;
    return 0;
  }

  sb_gu = ink_sk_superblock_bytes(gu);
  sb_dn = ink_sk_superblock_bytes(dn);
  if (sb_gu == 0 || sb_dn == 0)
    return -3;
  if ((hidden * inter) % INK_SK_QK != 0)
    return -4;

  out->sq_xd_elems = inter;
  out->sq_xd_bytes = (size_t)inter * 2u;
  out->hdr_bytes = 0;
  out->n_blk_gu = (size_t)(2 * inter * hidden) / (size_t)INK_SK_QK;
  out->n_blk_dn = (size_t)(hidden * inter) / (size_t)INK_SK_QK;
  out->blk_bytes_gu = sb_gu;
  out->blk_bytes_dn = sb_dn;
  out->gu_offset = out->sq_xd_bytes;
  out->dn_offset = out->sq_xd_bytes + out->n_blk_gu * sb_gu;
  out->raw_bytes = out->dn_offset + out->n_blk_dn * sb_dn;
  out->aligned_bytes =
      ((out->raw_bytes + INK_STRATA_PAGE - 1) / INK_STRATA_PAGE) * INK_STRATA_PAGE;
  return 0;
}

static void unpack_s3k_sb(const uint8_t *pl, uint8_t q[256]) {
  int i, b;
  const uint8_t *p_lo = pl;
  const uint8_t *p_hi = pl + 64;

  for (i = 0; i < 64; i++) {
    uint8_t v = p_lo[i];
    q[4 * i + 0] = (uint8_t)(v & 0x03u);
    q[4 * i + 1] = (uint8_t)((v >> 2) & 0x03u);
    q[4 * i + 2] = (uint8_t)((v >> 4) & 0x03u);
    q[4 * i + 3] = (uint8_t)((v >> 6) & 0x03u);
  }
  for (i = 0; i < 32; i++) {
    uint8_t h = p_hi[i];
    for (b = 0; b < 8; b++)
      q[8 * i + b] = (uint8_t)(q[8 * i + b] | (uint8_t)(((h >> b) & 1u) << 2));
  }
}

static void unpack_s4k_sb(const uint8_t *pl, uint8_t q[256]) {
  int i;
  for (i = 0; i < 128; i++) {
    uint8_t v = pl[i];
    q[2 * i + 0] = (uint8_t)(v & 0x0Fu);
    q[2 * i + 1] = (uint8_t)((v >> 4) & 0x0Fu);
  }
}

/* S5_K payload: 128 B lo-nibbles + 32 B hi-1bit (tools/squant/codecs.py). */
static void unpack_s5k_sb(const uint8_t *pl, uint8_t q[256]) {
  int i, b;
  const uint8_t *p_lo = pl;
  const uint8_t *p_hi = pl + 128;
  for (i = 0; i < 128; i++) {
    uint8_t v = p_lo[i];
    q[2 * i + 0] = (uint8_t)(v & 0x0Fu);
    q[2 * i + 1] = (uint8_t)((v >> 4) & 0x0Fu);
  }
  for (i = 0; i < 32; i++) {
    uint8_t h = p_hi[i];
    for (b = 0; b < 8; b++)
      q[8 * i + b] =
          (uint8_t)(q[8 * i + b] | (uint8_t)(((h >> b) & 1u) << 4));
  }
}

/* S6_K payload: 128 B lo-nibbles + 64 B hi-2bit (tools/squant/codecs.py). */
static void unpack_s6k_sb(const uint8_t *pl, uint8_t q[256]) {
  int i, j;
  const uint8_t *p_lo = pl;
  const uint8_t *p_hi = pl + 128;
  for (i = 0; i < 128; i++) {
    uint8_t v = p_lo[i];
    q[2 * i + 0] = (uint8_t)(v & 0x0Fu);
    q[2 * i + 1] = (uint8_t)((v >> 4) & 0x0Fu);
  }
  for (i = 0; i < 64; i++) {
    uint8_t h = p_hi[i];
    for (j = 0; j < 4; j++)
      q[4 * i + j] =
          (uint8_t)(q[4 * i + j] | (uint8_t)(((h >> (2 * j)) & 0x03u) << 4));
  }
}

int ink_sk_dequant(const uint8_t *raw, size_t raw_bytes, ink_sk_code code,
                   float *out, size_t n_weights) {
  size_t sb_b, n_sb, s, g, j;
  const uint8_t *blk;
  uint8_t q[256];
  float half;

  if (!raw || !out || n_weights == 0 || (n_weights % INK_SK_QK) != 0)
    return -1;
  sb_b = ink_sk_superblock_bytes(code);
  if (sb_b == 0 || code == INK_SK_SF4)
    return -2;
  n_sb = n_weights / INK_SK_QK;
  if (raw_bytes < n_sb * sb_b)
    return -3;

  if (code == INK_SK_S3_K)
    half = 3.5f;
  else if (code == INK_SK_S4_K)
    half = 7.5f;
  else if (code == INK_SK_S5_K)
    half = 15.5f;
  else if (code == INK_SK_S6_K)
    half = 31.5f;
  else
    return -4;

  for (s = 0; s < n_sb; s++) {
    uint16_t Dbits;
    float D, eff[4];
    blk = raw + s * sb_b;
    memcpy(&Dbits, blk, 2);
    D = ink_fp16_to_f32(Dbits);
    for (g = 0; g < 4; g++)
      eff[g] = D * ((float)blk[2 + g] / 255.0f);

    if (code == INK_SK_S3_K)
      unpack_s3k_sb(blk + 6, q);
    else if (code == INK_SK_S4_K)
      unpack_s4k_sb(blk + 6, q);
    else if (code == INK_SK_S5_K)
      unpack_s5k_sb(blk + 6, q);
    else
      unpack_s6k_sb(blk + 6, q);

    for (g = 0; g < 4; g++) {
      for (j = 0; j < INK_SK_SUB; j++) {
        float qf = (float)q[g * INK_SK_SUB + j] - half;
        out[s * INK_SK_QK + g * INK_SK_SUB + j] = qf * eff[g];
      }
    }
  }
  return 0;
}

static int e2m1_doubled(int code) {
  int s = (code >> 3) & 1;
  int e = (code >> 1) & 3;
  int m = code & 1;
  int mag = (e == 0) ? m : ((2 + m) << (e - 1));
  return s ? -mag : mag;
}

static float ue4m3_half(uint8_t x) {
  uint32_t exp, man, bits;
  float f;
  if (x == 0 || x == 0x7F)
    return 0.0f;
  exp = (x >> 3) & 0xFu;
  man = x & 0x7u;
  if (exp == 0)
    return (float)man * 0.0009765625f;
  bits = ((exp + 119u) << 23) | (man << 20);
  memcpy(&f, &bits, 4);
  return f;
}

static void dequant_nvfp4_block(const uint8_t *blk, float *out64) {
  /* SQ-15 SF4 on-disk: 36 B = 4×UE4M3 + 32 qs (ggml NVFP4 block).
   * Per 16-group: lo[0:8] then hi[0:8]. */
  int grp, j;
  for (grp = 0; grp < 4; grp++) {
    float s = ue4m3_half(blk[grp]);
    float *dst = out64 + 16 * grp;
    const uint8_t *qs = blk + 4 + 8 * grp;
    for (j = 0; j < 8; j++) {
      uint8_t b = qs[j];
#ifndef INK_FREESTANDING
      if (getenv("INK_SF4_NIBBLE_HILO")) {
        dst[j] = s * (float)e2m1_doubled(b >> 4);
        dst[8 + j] = s * (float)e2m1_doubled(b & 15);
      } else
#endif
      {
        dst[j] = s * (float)e2m1_doubled(b & 15);
        dst[8 + j] = s * (float)e2m1_doubled(b >> 4);
      }
    }
  }
}

void ink_fwht64_f32(const float *in, float *out, size_t n) {
  size_t nb, b;
  int len, i, j;
  if (!in || !out || (n % 64u) != 0)
    return;
  nb = n / 64u;
  for (b = 0; b < nb; b++) {
    float tmp[64];
    memcpy(tmp, in + b * 64, 64 * sizeof(float));
    for (len = 1; len < 64; len <<= 1) {
      for (i = 0; i < 64; i += (len << 1)) {
        for (j = 0; j < len; j++) {
          float u = tmp[i + j];
          float v = tmp[i + j + len];
          tmp[i + j] = u + v;
          tmp[i + j + len] = u - v;
        }
      }
    }
    for (i = 0; i < 64; i++)
      out[b * 64 + i] = tmp[i] * 0.125f;
  }
}

int ink_sf4_dequant(const uint8_t *blocks, size_t bytes, float amax, float denom,
                    float *out, size_t n_weights) {
  size_t n_blk, b, i;
  float scale;
  float tmp[64];

  if (!blocks || !out || n_weights == 0 || (n_weights % INK_SK_NVFP4_QK) != 0)
    return -1;
  if (!(denom > 0.0f) || !isfinite(amax) || !isfinite(denom))
    return -2;
  n_blk = n_weights / INK_SK_NVFP4_QK;
  if (bytes < n_blk * INK_SK_NVFP4_BYTES)
    return -3;
  scale = amax / denom;

  for (b = 0; b < n_blk; b++) {
    dequant_nvfp4_block(blocks + b * INK_SK_NVFP4_BYTES, tmp);
    for (i = 0; i < 64; i++)
      out[b * 64 + i] = tmp[i] * scale;
  }
  return 0;
}
