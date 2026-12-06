#include "ink_math.h"

#include <stddef.h>
#ifndef INK_FREESTANDING
#if defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#endif

float ink_fabsf(float x) { return x < 0.0f ? -x : x; }

float ink_dot_f32(const float *a, const float *b, size_t n) {
  size_t i = 0;
  float acc = 0.0f;
  if (!a || !b || n == 0)
    return 0.0f;
#ifndef INK_FREESTANDING
#if defined(__AVX512F__)
  {
    __m512 vacc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
      __m512 va = _mm512_loadu_ps(a + i);
      __m512 vb = _mm512_loadu_ps(b + i);
      vacc = _mm512_fmadd_ps(va, vb, vacc);
    }
    acc = _mm512_reduce_add_ps(vacc);
  }
#elif defined(__AVX2__) && defined(__FMA__)
  {
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
      __m256 a0 = _mm256_loadu_ps(a + i);
      __m256 b0 = _mm256_loadu_ps(b + i);
      __m256 a1 = _mm256_loadu_ps(a + i + 8);
      __m256 b1 = _mm256_loadu_ps(b + i + 8);
      vacc0 = _mm256_fmadd_ps(a0, b0, vacc0);
      vacc1 = _mm256_fmadd_ps(a1, b1, vacc1);
    }
    for (; i + 8 <= n; i += 8) {
      __m256 va = _mm256_loadu_ps(a + i);
      __m256 vb = _mm256_loadu_ps(b + i);
      vacc0 = _mm256_fmadd_ps(va, vb, vacc0);
    }
    {
      __m256 sum = _mm256_add_ps(vacc0, vacc1);
      __m128 lo = _mm256_castps256_ps128(sum);
      __m128 hi = _mm256_extractf128_ps(sum, 1);
      __m128 s = _mm_add_ps(lo, hi);
      s = _mm_add_ps(s, _mm_movehl_ps(s, s));
      s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
      acc = _mm_cvtss_f32(s);
    }
  }
#endif
#endif
  for (; i < n; i++)
    acc += a[i] * b[i];
  return acc;
}

int ink_isfinitef(float x) {
  union {
    float f;
    unsigned u;
  } v;
  v.f = x;
  return ((v.u >> 23) & 0xffu) != 0xffu;
}

float ink_sqrtf(float x) {
  float y;
  if (x <= 0.0f)
    return 0.0f;
  {
    union {
      float f;
      unsigned u;
    } v;
    v.f = x;
    v.u = (1u << 29) + (v.u >> 1) - (1u << 22);
    y = v.f;
  }
  y = 0.5f * (y + x / y);
  y = 0.5f * (y + x / y);
  y = 0.5f * (y + x / y);
  y = 0.5f * (y + x / y);
  return y;
}

float ink_expf(float x) {
  /* Range-reduced poly + exponent tweak via bits (no O(|n|) loops). */
  float z, z2, p;
  int n;
  union {
    float f;
    unsigned u;
  } s;
  int exp;

  if (!ink_isfinitef(x))
    return (x > 0.0f) ? 3.402823466e+38f : 0.0f;
  if (x > 88.0f)
    return 3.402823466e+38f;
  if (x < -88.0f)
    return 0.0f;

  n = (int)(x * 1.4426950408889634f + (x >= 0.0f ? 0.5f : -0.5f));
  if (n > 127)
    n = 127;
  if (n < -126)
    n = -126;
  z = x - (float)n * 0.6931471805599453f;
  z2 = z * z;
  p = 1.0f + z +
      z2 * (0.5f + z * (0.16666667f + z * (0.041666668f + z * 0.0083333335f)));

  s.f = p;
  exp = (int)((s.u >> 23) & 0xffu) + n;
  if (exp <= 0)
    return 0.0f;
  if (exp >= 255)
    return 3.402823466e+38f;
  s.u = (s.u & 0x807fffffu) | ((unsigned)exp << 23);
  return s.f;
}
