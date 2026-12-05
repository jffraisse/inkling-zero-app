#include "ink_math.h"

float ink_fabsf(float x) { return x < 0.0f ? -x : x; }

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
