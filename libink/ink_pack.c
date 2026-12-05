#include "ink_pack.h"

#include <string.h>

#ifndef INK_FREESTANDING
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static int parse_toc(ink_pack *p, const unsigned char *u, size_t n) {
  size_t pos;
  int i;

  if (n < INK_STRATA_PAGE)
    return -4;
  if (memcmp(u, INK_STRATA_MAGIC, 6) != 0)
    return -6;
  if (u[6] != 0x00 || u[7] != 0x01)
    return -7;

  memcpy(&p->flags, u + 8, 4);
  memcpy(&p->profile, u + 12, 2);
  memcpy(&p->num_sections, u + 14, 2);
  if (p->num_sections != INK_STRATA_NUM_SECTIONS)
    return -8;

  pos = 0x10;
  for (i = 0; i < INK_STRATA_NUM_SECTIONS; i++) {
    ink_pack_section *s = &p->section[i];
    memcpy(&s->file_offset, u + pos + 0, 8);
    memcpy(&s->byte_length, u + pos + 8, 8);
    memcpy(s->sha256, u + pos + 16, 32);
    memcpy(&s->section_id, u + pos + 48, 4);
    memcpy(&s->flags, u + pos + 52, 4);
    memcpy(&s->reserved, u + pos + 56, 8);
    if (s->section_id != (uint32_t)i)
      return -9;
    pos += 64;
  }
  p->version = 0x0100u;
  p->ok = 1;
  return 0;
}

int ink_pack_parse_header(ink_pack *p, const void *frame, size_t frame_bytes) {
  if (!p || !frame)
    return -1;
  memset(p, 0, sizeof(*p));
  p->fd = -1;
  return parse_toc(p, (const unsigned char *)frame, frame_bytes);
}

int ink_pack_bind(ink_pack *p, const void *base, size_t bytes) {
  int rc;
  if (!p || !base)
    return -1;
  memset(p, 0, sizeof(*p));
  p->fd = -1;
  p->map = base;
  p->bytes = bytes;
  rc = parse_toc(p, (const unsigned char *)base, bytes);
  if (rc != 0) {
    memset(p, 0, sizeof(*p));
    p->fd = -1;
    return rc;
  }
  return 0;
}

#ifndef INK_FREESTANDING
int ink_pack_open(ink_pack *p, const char *path) {
  struct stat st;
  const unsigned char *u;
  int rc;

  if (!p || !path)
    return -1;
  memset(p, 0, sizeof(*p));
  p->fd = -1;

  p->fd = open(path, O_RDONLY);
  if (p->fd < 0)
    return -2;
  if (fstat(p->fd, &st) != 0) {
    close(p->fd);
    p->fd = -1;
    return -3;
  }
  if (st.st_size < (off_t)INK_STRATA_PAGE) {
    close(p->fd);
    p->fd = -1;
    return -4;
  }
  p->bytes = (size_t)st.st_size;
  p->map = mmap(NULL, p->bytes, PROT_READ, MAP_PRIVATE, p->fd, 0);
  if (p->map == MAP_FAILED) {
    p->map = NULL;
    close(p->fd);
    p->fd = -1;
    return -5;
  }

  u = (const unsigned char *)p->map;
  rc = parse_toc(p, u, p->bytes);
  if (rc != 0) {
    ink_pack_close(p);
    return rc;
  }
  return 0;
}

void ink_pack_close(ink_pack *p) {
  if (!p)
    return;
  if (p->map && p->map != MAP_FAILED)
    munmap((void *)p->map, p->bytes);
  if (p->fd >= 0)
    close(p->fd);
  memset(p, 0, sizeof(*p));
  p->fd = -1;
}

int ink_file_pread(const char *path, uint64_t offset, void *dst, size_t len) {
  int fd;
  size_t got = 0;
  if (!path || !dst || len == 0)
    return -1;
  fd = open(path, O_RDONLY);
  if (fd < 0)
    return -2;
  while (got < len) {
    ssize_t n = pread(fd, (unsigned char *)dst + got, len - got,
                      (off_t)(offset + (uint64_t)got));
    if (n < 0) {
      close(fd);
      return -3;
    }
    if (n == 0) {
      close(fd);
      return -4;
    }
    got += (size_t)n;
  }
  close(fd);
  return 0;
}
#else
int ink_pack_open(ink_pack *p, const char *path) {
  (void)p;
  (void)path;
  return -100;
}
void ink_pack_close(ink_pack *p) {
  if (!p)
    return;
  memset(p, 0, sizeof(*p));
  p->fd = -1;
}
int ink_file_pread(const char *path, uint64_t offset, void *dst, size_t len) {
  (void)path;
  (void)offset;
  (void)dst;
  (void)len;
  return -100;
}
#endif

const ink_pack_section *ink_pack_get_section(const ink_pack *p,
                                              uint32_t section_id) {
  int i;
  if (!p || !p->ok)
    return NULL;
  for (i = 0; i < INK_STRATA_NUM_SECTIONS; i++) {
    if (p->section[i].section_id == section_id)
      return &p->section[i];
  }
  return NULL;
}

int ink_expert_entry_unpack(ink_expert_entry *e, const void *raw32) {
  const unsigned char *u;
  if (!e || !raw32)
    return -1;
  u = (const unsigned char *)raw32;
  memcpy(&e->expert_id, u + 0, 2);
  e->gu_code_id = u[2];
  e->dn_code_id = u[3];
  memcpy(&e->cluster_id, u + 4, 2);
  memcpy(&e->flags, u + 6, 2);
  memcpy(&e->body_offset, u + 8, 8);
  memcpy(&e->body_bytes, u + 16, 4);
  memcpy(&e->dn_offset, u + 20, 4);
  memcpy(&e->aux_offset_0, u + 24, 4);
  memcpy(&e->aux_offset_1, u + 28, 4);
  return 0;
}

int ink_pack_parse_rank_map(const void *rank_map, size_t bytes, int n_expect,
                            ink_expert_entry *out, int *out_n) {
  const unsigned char *u;
  int i;
  size_t need;

  if (!rank_map || !out || n_expect <= 0)
    return -1;
  need = (size_t)n_expect * INK_STRATA_EXPERT_ENTRY_SIZE;
  if (bytes < need)
    return -2;
  u = (const unsigned char *)rank_map;
  for (i = 0; i < n_expect; i++) {
    if (ink_expert_entry_unpack(&out[i],
                                u + (size_t)i * INK_STRATA_EXPERT_ENTRY_SIZE) !=
        0)
      return -3;
  }
  if (out_n)
    *out_n = n_expect;
  return 0;
}

void ink_model_bind_pack(ink_model *m, const ink_pack *p) {
  if (!m)
    return;
  if (!p || !p->ok) {
    m->pack = NULL;
    m->pack_bytes = 0;
    return;
  }
  m->pack = p->map;
  m->pack_bytes = p->bytes;
}

static const char *find_key(const char *json, size_t n, const char *key) {
  char pat[128];
  size_t klen, plen;
  size_t i;

  if (!json || !key)
    return NULL;
  klen = strlen(key);
  if (klen + 3 >= sizeof(pat))
    return NULL;
  pat[0] = '"';
  memcpy(pat + 1, key, klen);
  pat[1 + klen] = '"';
  pat[2 + klen] = ':';
  pat[3 + klen] = '\0';
  plen = 3 + klen;
  for (i = 0; i + plen <= n; i++) {
    if (memcmp(json + i, pat, plen) == 0)
      return json + i + plen;
  }
  return NULL;
}

int ink_json_find_string(const char *json, size_t n, const char *key, char *out,
                         size_t out_cap) {
  const char *p;
  size_t i = 0;

  if (!out || out_cap == 0)
    return -1;
  out[0] = '\0';
  p = find_key(json, n, key);
  if (!p)
    return -2;
  while (p < json + n && (*p == ' ' || *p == '\t'))
    p++;
  if (p >= json + n || *p != '"')
    return -3;
  p++;
  while (p < json + n && *p != '"' && i + 1 < out_cap) {
    if (*p == '\\' && p + 1 < json + n) {
      p++;
      out[i++] = *p++;
      continue;
    }
    out[i++] = *p++;
  }
  out[i] = '\0';
  return (p < json + n && *p == '"') ? 0 : -4;
}

int ink_json_find_int(const char *json, size_t n, const char *key, long *out) {
  const char *p;
  long v = 0;
  int sign = 1;

  if (!out)
    return -1;
  p = find_key(json, n, key);
  if (!p)
    return -2;
  while (p < json + n && (*p == ' ' || *p == '\t'))
    p++;
  if (p < json + n && *p == '-') {
    sign = -1;
    p++;
  }
  if (p >= json + n || *p < '0' || *p > '9')
    return -3;
  while (p < json + n && *p >= '0' && *p <= '9') {
    v = v * 10 + (*p - '0');
    p++;
  }
  *out = v * sign;
  return 0;
}
