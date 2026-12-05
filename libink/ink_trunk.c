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

int ink_trunk_find(const char *manifest_json, size_t n, const char *name,
                   ink_trunk_tensor *out) {
  char needle[300];
  const char *hit;
  const char *obj_end;
  long offset = 0, bytes = 0;
  int ndim = 0;

  if (!manifest_json || !name || !out)
    return -1;
  memset(out, 0, sizeof(*out));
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
  /* Object ends at next "name": or array close — scan a bounded window. */
  obj_end = hit + 800;
  if (obj_end > manifest_json + n)
    obj_end = manifest_json + n;

  if (parse_str_after(hit, obj_end, "format", out->format, sizeof(out->format)) != 0)
    return -4;
  if (parse_int_after(hit, obj_end, "offset", &offset) != 0)
    return -5;
  if (parse_int_after(hit, obj_end, "bytes", &bytes) != 0)
    return -6;

  /* Optional shape: "shape":[2304] or [3,2304] */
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

  if (strlen(name) >= sizeof(out->name))
    return -7;
  memcpy(out->name, name, strlen(name) + 1);
  out->offset = (uint64_t)offset;
  out->bytes = (uint64_t)bytes;
  out->ndim = ndim;
  return 0;
}
