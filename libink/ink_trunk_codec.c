#include "ink_trunk_codec.h"

#include "ink_math.h"
#include <string.h>

float ink_bf16_to_f32(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

/* Q8_ROW wire: float32 scales[rows] || int8 qs[rows*cols] */
static int q8row_parts(const uint8_t *raw, size_t bytes, int rows, int cols,
                       const float **scales, const int8_t **qs) {
  size_t need = (size_t)rows * 4u + (size_t)rows * (size_t)cols;
  if (!raw || rows < 1 || cols < 1)
    return -1;
  if (bytes < need)
    return -2;
  *scales = (const float *)raw;
  *qs = (const int8_t *)(raw + (size_t)rows * 4u);
  return 0;
}

int ink_q8row_dequant(const uint8_t *raw, size_t bytes, int rows, int cols,
                      float *out) {
  const float *scales;
  const int8_t *qs;
  int r, c;
  if (!out)
    return -1;
  if (q8row_parts(raw, bytes, rows, cols, &scales, &qs) != 0)
    return -2;
  for (r = 0; r < rows; r++) {
    float s = scales[r];
    const int8_t *row = qs + (size_t)r * (size_t)cols;
    for (c = 0; c < cols; c++)
      out[(size_t)r * (size_t)cols + (size_t)c] = (float)row[c] * s;
  }
  return 0;
}

int ink_q8row_gemv(const uint8_t *raw, size_t bytes, int rows, int cols,
                   const float *x, float *y) {
  const float *scales;
  const int8_t *qs;
  int r, c;
  if (!x || !y)
    return -1;
  if (q8row_parts(raw, bytes, rows, cols, &scales, &qs) != 0)
    return -2;
  for (r = 0; r < rows; r++) {
    float acc = 0.0f;
    const int8_t *row = qs + (size_t)r * (size_t)cols;
    for (c = 0; c < cols; c++)
      acc += (float)row[c] * x[c];
    y[r] = acc * scales[r];
  }
  return 0;
}

int ink_bf16_dequant(const uint8_t *raw, size_t bytes, int rows, int cols,
                     float *out) {
  size_t n, i;
  if (!raw || !out || rows < 1 || cols < 1)
    return -1;
  n = (size_t)rows * (size_t)cols;
  if (bytes < n * 2)
    return -2;
  for (i = 0; i < n; i++) {
    uint16_t h;
    memcpy(&h, raw + i * 2, 2);
    out[i] = ink_bf16_to_f32(h);
  }
  return 0;
}

int ink_bf16_gemv(const uint8_t *raw, size_t bytes, int rows, int cols,
                  const float *x, float *y) {
  size_t need;
  int r, c;
  if (!raw || !x || !y || rows < 1 || cols < 1)
    return -1;
  need = (size_t)rows * (size_t)cols * 2u;
  if (bytes < need)
    return -2;
  for (r = 0; r < rows; r++) {
    float acc = 0.0f;
    const uint8_t *row = raw + (size_t)r * (size_t)cols * 2u;
    for (c = 0; c < cols; c++) {
      uint16_t h;
      memcpy(&h, row + (size_t)c * 2u, 2);
      acc += ink_bf16_to_f32(h) * x[c];
    }
    y[r] = acc;
  }
  return 0;
}

void ink_rmsnorm(const float *x, const float *w, int n, float eps, float *y) {
  double ss = 0.0;
  int i;
  float inv;
  for (i = 0; i < n; i++)
    ss += (double)x[i] * (double)x[i];
  inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
  if (w) {
    for (i = 0; i < n; i++)
      y[i] = x[i] * inv * w[i];
  } else {
    for (i = 0; i < n; i++)
      y[i] = x[i] * inv;
  }
}
