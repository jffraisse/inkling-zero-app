#include "ink_logits.h"

#include <stdlib.h>
#include <math.h>

float ink_logit_softcap(float x, float cap) {
  float z, z2, t;
  if (cap <= 0.0f)
    return x;
  /* cap * tanh(x/cap). Host: INK_SOFTCAP_TANH uses libm tanh. */
#ifndef INK_FREESTANDING
  if (getenv("INK_SOFTCAP_TANH")) {
    return cap * tanhf(x / cap);
  }
#endif
  z = x / cap;
  z2 = z * z;
  t = z * (27.0f + z2) / (27.0f + 9.0f * z2);
  if (t > 1.0f)
    t = 1.0f;
  if (t < -1.0f)
    t = -1.0f;
  return cap * t;
}

int ink_argmax_f32(const float *logits, int n) {
  int i, best = 0;
  float m;
  if (!logits || n < 1)
    return -1;
  m = logits[0];
  for (i = 1; i < n; i++) {
    if (logits[i] > m) {
      m = logits[i];
      best = i;
    }
  }
  return best;
}

int ink_unembed_s6_rows(const uint8_t *W, size_t bytes, int vocab, int hidden,
                        const float *x, int row0, int n_rows, float *logits_out,
                        float softcap, float *scratch_row) {
  size_t sb = ink_sk_superblock_bytes(INK_SK_S6_K);
  size_t n_sb_row, row_bytes, need;
  int r, i;

  if (!W || !x || !logits_out || !scratch_row || vocab < 1 || hidden < 1 ||
      n_rows < 1)
    return -1;
  if ((hidden % INK_SK_QK) != 0)
    return -2;
  if (row0 < 0 || row0 + n_rows > vocab)
    return -3;
  n_sb_row = (size_t)hidden / (size_t)INK_SK_QK;
  row_bytes = n_sb_row * sb;
  need = (size_t)vocab * row_bytes;
  if (bytes < need)
    return -4;

  for (r = 0; r < n_rows; r++) {
    const uint8_t *row = W + (size_t)(row0 + r) * row_bytes;
    double acc = 0.0;
    if (ink_sk_dequant(row, row_bytes, INK_SK_S6_K, scratch_row,
                       (size_t)hidden) != 0)
      return -6;
    for (i = 0; i < hidden; i++)
      acc += (double)scratch_row[i] * (double)x[i];
    logits_out[r] = ink_logit_softcap((float)acc, softcap);
  }
  return 0;
}
