#ifndef INK_LOGITS_H
#define INK_LOGITS_H

#include "ink_sk.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  INK_VOCAB = 201024,
  INK_VOCAB_REAL = 200058, /* unpadded */
  INK_LOGIT_SOFTCAP = 30   /* final_logit_softcapping */
};

/* Inkling final_logit_softcapping = 30. */
float ink_logit_softcap(float x, float cap);

int ink_argmax_f32(const float *logits, int n);

/* Unembed: logits[r] = softcap(dot(W[row0+r], x)).
 * W is S6_K packed [vocab, hidden] row-major.
 * scratch_row must hold `hidden` floats (caller-provided; freestanding-safe).
 */
int ink_unembed_s6_rows(const uint8_t *W, size_t bytes, int vocab, int hidden,
                        const float *x, int row0, int n_rows, float *logits_out,
                        float softcap, float *scratch_row);

#ifdef __cplusplus
}
#endif
#endif
