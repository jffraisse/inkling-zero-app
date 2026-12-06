#include "ink_trunk.h"

#include <stdlib.h>
#include <string.h>

static const char *find_substr(const char *hay, size_t n, const char *needle) {
  size_t m = strlen(needle);
  size_t i;
  if (m == 0 || m > n)
    return NULL;
  for (i = 0; i + m <= n; i++) {
    if (memcmp(hay + i, needle, m) == 0)
      return hay + i;
  }
  return NULL;
}

static int parse_int_after(const char *p, const char *end, const char *key, long *out) {
  char pat[64];
  const char *hit;
  char *endp = NULL;
  size_t rem;
  size_t klen = strlen(key);

  if (klen + 3 >= sizeof(pat))
    return -1;
  pat[0] = '"';
  memcpy(pat + 1, key, klen);
  pat[1 + klen] = '"';
  pat[2 + klen] = ':';
  pat[3 + klen] = '\0';
  rem = (size_t)(end - p);
  hit = find_substr(p, rem, pat);
  if (!hit)
    return -2;
  hit += 3 + klen;
  while (hit < end && (*hit == ' ' || *hit == '\t'))
    hit++;
  *out = strtol(hit, &endp, 10);
  if (endp == hit)
    return -3;
  return 0;
}

static int parse_str_after(const char *p, const char *end, const char *key, char *out,
                           size_t cap) {
  char pat[64];
  const char *hit;
  size_t i = 0;
  size_t klen = strlen(key);

  if (!out || cap == 0)
    return -1;
  out[0] = '\0';
  if (klen + 3 >= sizeof(pat))
    return -1;
  pat[0] = '"';
  memcpy(pat + 1, key, klen);
  pat[1 + klen] = '"';
  pat[2 + klen] = ':';
  pat[3 + klen] = '\0';
  hit = find_substr(p, (size_t)(end - p), pat);
  if (!hit)
    return -2;
  hit += 3 + klen;
  while (hit < end && (*hit == ' ' || *hit == '\t'))
    hit++;
  if (hit >= end || *hit != '"')
    return -3;
  hit++;
  while (hit < end && *hit != '"' && i + 1 < cap) {
    if (*hit == '\\' && hit + 1 < end) {
      hit++;
      out[i++] = *hit++;
      continue;
    }
    out[i++] = *hit++;
  }
  out[i] = '\0';
  return (*hit == '"') ? 0 : -4;
}

/* Host/guest: memoize finds — forward hits the same ~hundreds of names
 * tens of thousands of times; linear JSON scan was a dominant cost. */
enum { INK_TRUNK_CACHE_N = 2048 };
typedef struct {
  uint32_t hash;
  int used;
  ink_trunk_tensor t;
} ink_trunk_cache_ent;

static const char *g_tc_json;
static size_t g_tc_json_n;
static ink_trunk_cache_ent *g_tc;

static uint32_t trunk_hash(const char *s) {
  uint32_t h = 2166136261u;
  for (; *s; s++) {
    h ^= (uint8_t)*s;
    h *= 16777619u;
  }
  return h ? h : 1u;
}

static void trunk_cache_reset(void) {
  free(g_tc);
  g_tc = NULL;
  g_tc_json = NULL;
  g_tc_json_n = 0;
}

static int trunk_cache_lookup(const char *name, uint32_t h, ink_trunk_tensor *out) {
  size_t i, start;
  if (!g_tc)
    return -1;
  start = (size_t)(h & (INK_TRUNK_CACHE_N - 1));
  for (i = 0; i < (size_t)INK_TRUNK_CACHE_N; i++) {
    size_t idx = (start + i) & (INK_TRUNK_CACHE_N - 1);
    if (!g_tc[idx].used)
      return -1;
    if (g_tc[idx].hash == h && strcmp(g_tc[idx].t.name, name) == 0) {
      *out = g_tc[idx].t;
      return 0;
    }
  }
  return -1;
}

static void trunk_cache_store(uint32_t h, const ink_trunk_tensor *t) {
  size_t i, start;
  if (!g_tc) {
    g_tc = (ink_trunk_cache_ent *)calloc((size_t)INK_TRUNK_CACHE_N,
                                        sizeof(ink_trunk_cache_ent));
    if (!g_tc)
      return;
  }
  start = (size_t)(h & (INK_TRUNK_CACHE_N - 1));
  for (i = 0; i < (size_t)INK_TRUNK_CACHE_N; i++) {
    size_t idx = (start + i) & (INK_TRUNK_CACHE_N - 1);
    if (!g_tc[idx].used ||
        (g_tc[idx].hash == h && strcmp(g_tc[idx].t.name, t->name) == 0)) {
      g_tc[idx].used = 1;
      g_tc[idx].hash = h;
      g_tc[idx].t = *t;
      return;
    }
  }
}

/* Parse one trunk tensor object starting at "name":"...". Returns 0 on store. */
static int trunk_parse_at(const char *hit, const char *json_end, ink_trunk_tensor *out) {
  const char *obj_end;
  const char *name_start;
  long offset = 0, bytes = 0;
  int ndim = 0;
  size_t nl = 0;
  uint32_t h;

  if (!hit || !out)
    return -1;
  memset(out, 0, sizeof(*out));
  /* hit points at "name":" — value starts after. */
  name_start = hit + 8; /* strlen("\"name\":\"") */
  while (name_start + nl < json_end && name_start[nl] != '"')
    nl++;
  if (nl == 0 || nl >= sizeof(out->name) || name_start + nl >= json_end)
    return -2;
  memcpy(out->name, name_start, nl);
  out->name[nl] = '\0';

  obj_end = hit + 800;
  if (obj_end > json_end)
    obj_end = json_end;

  if (parse_str_after(hit, obj_end, "format", out->format, sizeof(out->format)) != 0)
    return -3;
  if (parse_int_after(hit, obj_end, "offset", &offset) != 0)
    return -4;
  if (parse_int_after(hit, obj_end, "bytes", &bytes) != 0)
    return -5;

  {
    const char *sp = find_substr(hit, (size_t)(obj_end - hit), "\"shape\":[");
    if (sp) {
      sp += 9;
      while (sp < obj_end && *sp != ']' && ndim < 8) {
        char *endp = NULL;
        long v = strtol(sp, &endp, 10);
        if (endp == sp)
          break;
        out->shape[ndim++] = (int)v;
        sp = endp;
        if (*sp == ',')
          sp++;
      }
    }
  }

  out->offset = (uint64_t)offset;
  out->bytes = (uint64_t)bytes;
  out->ndim = ndim;
  h = trunk_hash(out->name);
  trunk_cache_store(h, out);
  return 0;
}

/* Eager-index every trunk "name" once per pack — kills cold JSON scans. */
static void trunk_cache_warm(const char *json, size_t n) {
  static const char key[] = "\"name\":\"";
  const char *p = json;
  const char *end = json + n;
  ink_trunk_tensor t;

  if (!g_tc) {
    g_tc = (ink_trunk_cache_ent *)calloc((size_t)INK_TRUNK_CACHE_N,
                                        sizeof(ink_trunk_cache_ent));
    if (!g_tc)
      return;
  }
  while (p < end) {
    const char *hit = find_substr(p, (size_t)(end - p), key);
    if (!hit)
      break;
    (void)trunk_parse_at(hit, end, &t);
    p = hit + 8;
  }
}

int ink_trunk_find(const char *manifest_json, size_t n, const char *name,
                   ink_trunk_tensor *out) {
  char needle[300];
  const char *hit;
  ink_trunk_tensor parsed;
  uint32_t h;

  if (!manifest_json || !name || !out)
    return -1;
  memset(out, 0, sizeof(*out));

  if (manifest_json != g_tc_json || n != g_tc_json_n) {
    trunk_cache_reset();
    g_tc_json = manifest_json;
    g_tc_json_n = n;
    trunk_cache_warm(manifest_json, n);
  }
  h = trunk_hash(name);
  if (trunk_cache_lookup(name, h, out) == 0)
    return 0;

  /* Fallback for names missed by warm (shouldn't happen for SQ-15 trunk). */
  {
    static const char a[] = "\"name\":\"";
    static const char b[] = "\"";
    size_t nl = strlen(name);
    size_t k = 0, j;
    if (sizeof(a) - 1 + nl + 1 >= sizeof(needle))
      return -2;
    for (j = 0; a[j]; j++)
      needle[k++] = a[j];
    memcpy(needle + k, name, nl);
    k += nl;
    needle[k++] = b[0];
    needle[k] = 0;
  }
  hit = find_substr(manifest_json, n, needle);
  if (!hit)
    return -3;
  if (trunk_parse_at(hit, manifest_json + n, &parsed) != 0)
    return -4;
  if (strcmp(parsed.name, name) != 0)
    return -5;
  *out = parsed;
  return 0;
}
