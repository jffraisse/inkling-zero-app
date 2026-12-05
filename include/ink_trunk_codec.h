#ifndef INK_TRUNK_CODEC_H
#define INK_TRUNK_CODEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Q8_ROW: plane f32 scales[rows] then int8 qs[rows*cols] ; shape [rows, cols]. */
int ink_q8row_dequant(const uint8_t *raw, size_t bytes, int rows, int cols,
                      float *out /* rows*cols */);

/* y[rows] = W[rows,cols] @ x[cols] without full dequant materialization. */
int ink_q8row_gemv(const uint8_t *raw, size_t bytes, int rows, int cols,
                   const float *x, float *y);

/* BF16 matrix [rows, cols] row-major → f32, or gemv. */
int ink_bf16_dequant(const uint8_t *raw, size_t bytes, int rows, int cols,
                     float *out);
int ink_bf16_gemv(const uint8_t *raw, size_t bytes, int rows, int cols,
                  const float *x, float *y);

float ink_bf16_to_f32(uint16_t h);

void ink_rmsnorm(const float *x, const float *w, int n, float eps, float *y);

#ifdef __cplusplus
}
#endif
#endif
