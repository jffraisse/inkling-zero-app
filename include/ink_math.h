/* Soft math for freestanding / guest builds (no libm). */
#ifndef INK_MATH_H
#define INK_MATH_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

float ink_expf(float x);
float ink_fabsf(float x);
float ink_sqrtf(float x);
int ink_isfinitef(float x);

/* Host: AVX512/AVX2 FMA; freestanding: scalar. */
float ink_dot_f32(const float *a, const float *b, size_t n);

#ifndef INK_USE_LIBM
#define expf ink_expf
#define fabsf ink_fabsf
#define sqrtf ink_sqrtf
#define isfinite(x) ink_isfinitef((float)(x))
#endif

#ifdef __cplusplus
}
#endif
#endif
