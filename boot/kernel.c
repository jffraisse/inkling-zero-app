#include "console.h"
#include "ink_arena.h"
#include "ink_decode.h"
#include "ink_fixture.h"
#include "ink_layer.h"
#include "ink_pack.h"
#include "ink_shmup.h"
#include "ink_tok.h"
#include "prompt_threejs.h"

#include <stddef.h>
#include <stdint.h>

extern unsigned int g_mb_magic;
extern unsigned int g_mb_info;
extern const char ink_manifest_json[];
extern const char ink_manifest_json_end[];
extern const unsigned char ink_detok_bin[];
extern const unsigned char ink_detok_bin_end[];
extern const unsigned char ink_prompt_ids_bin[];
extern const unsigned char ink_prompt_ids_bin_end[];

#define ARENA_PHYS 0x04000000UL
#define ARENA_SIZE (512UL * 1024UL * 1024UL)

/* boot.S identity-maps 0..20 GiB — NVDIMM probes in that window. */
static const unsigned long long nv_probes[] = {
    0x100000000ULL, /* first NVDIMM (fixture or SQ-15) */
    0x103A00000ULL, /* SQ-15 when fixture(~58 MiB) is first */
    0x140000000ULL, 0x180000000ULL, 0x200000000ULL, 0x400000000ULL,
    0x457400000ULL, /* SQ-15 then fixture ≈ end of 14 GiB pack */
    0};

static inline unsigned char inb(unsigned short port) {
  unsigned char ret;
  __asm__ __volatile__("inb %1, %0" : "=a"(ret) : "Nd"(port));
  return ret;
}

static int serial_poll(void) { return inb(0x3FD) & 0x01; }

static char serial_getc(void) {
  while (!serial_poll()) {
  }
  return (char)inb(0x3F8);
}

static int looks_strata(const unsigned char *p) {
  return p[0] == 'S' && p[1] == 'T' && p[2] == 'R' && p[3] == 'A' &&
         p[4] == 'T' && p[5] == 'A';
}

static int looks_inkz(const unsigned char *p) {
  return p[4096] == 'I' && p[4097] == 'N' && p[4098] == 'K' && p[4099] == 'Z' &&
         p[4100] == '0' && p[4101] == '1';
}

/* Scan NVDIMMs: keep largest STRATA pack + any INKZ fixture. */
static void scan_nvdimms(const void **out_pack, unsigned long long *out_pack_addr,
                         const void **out_fx, unsigned long long *out_fx_addr) {
  int i;
  unsigned long long best_bytes = 0;
  *out_pack = 0;
  *out_fx = 0;
  if (out_pack_addr)
    *out_pack_addr = 0;
  if (out_fx_addr)
    *out_fx_addr = 0;
  for (i = 0; nv_probes[i]; i++) {
    const unsigned char *p = (const unsigned char *)nv_probes[i];
    ink_pack cand;
    unsigned long long mx;
    int si;
    console_write("probe ");
    console_write_hex64(nv_probes[i]);
    console_write("\n");
    if (!looks_strata(p))
      continue;
    console_write("  STRATA\n");
    if (looks_inkz(p) && !*out_fx) {
      *out_fx = p;
      if (out_fx_addr)
        *out_fx_addr = nv_probes[i];
      console_write("  INKZ candidate\n");
    }
    if (ink_pack_bind(&cand, p, 4096) != 0)
      continue;
    mx = 4096;
    for (si = 0; si < INK_STRATA_NUM_SECTIONS; si++) {
      unsigned long long e =
          cand.section[si].file_offset + cand.section[si].byte_length;
      if (e > mx)
        mx = e;
    }
    /* Fixture copies SQ-15 4KiB hdr (same TOC) — prefer non-INKZ pack. */
    if (looks_inkz(p)) {
      if (!*out_pack) {
        *out_pack = p;
        if (out_pack_addr)
          *out_pack_addr = nv_probes[i];
        best_bytes = mx;
      }
      continue;
    }
    if (mx >= best_bytes) {
      best_bytes = mx;
      *out_pack = p;
      if (out_pack_addr)
        *out_pack_addr = nv_probes[i];
    }
  }
}

static void run_layer_guest(const ink_fixture *fx, ink_arena *arena) {
  ink_layer0_stats st;
  int rc, i;
  console_write("layer0...\n");
  ink_arena_reset(arena);
  rc = ink_layer0_from_fixture(fx, arena, &st);
  if (rc != 0 || !st.ok) {
    console_write("PACK LAYER GUEST FAIL rc=");
    console_write_dec((unsigned long)(rc < 0 ? -rc : rc));
    console_write("\n");
    return;
  }
  console_write("router ids=");
  for (i = 0; i < 8; i++) {
    if (i)
      console_putc(',');
    console_write_dec((unsigned long)st.router_ids[i]);
  }
  console_write("\n=== PACK LAYER GUEST PASS ===\n");
}

static void emit_decode_result(const char *tag, const char *out,
                               const ink_decode_stats *st, const char *pass_tag) {
  console_write("out=");
  console_write(out);
  console_write("\n");
  console_write("---BEGIN ARTIFACT tag=");
  console_write(tag);
  console_write("---\n");
  console_write(out);
  console_write("\n---END ARTIFACT---\n");
  console_write("PERF tag=");
  console_write(tag);
  console_write(" prompt_bytes=");
  console_write_dec((unsigned long)st->prompt_bytes);
  console_write(" gen_tokens=");
  console_write_dec((unsigned long)st->gen_tokens);
  console_write(" prefill_cycles=");
  console_write_dec((unsigned long)st->prefill_cycles);
  console_write(" gen_cycles=");
  console_write_dec((unsigned long)st->gen_cycles);
  console_write("\n=== ");
  console_write(pass_tag);
  console_write(" ===\n");
}

static void run_decode_prompt(const ink_fixture *fx, ink_arena *arena,
                              const char *prompt, const char *tag, int n_new) {
  char out[160];
  ink_decode_stats st;
  int n;
  ink_arena_reset(arena);
  console_write("decode ");
  console_write(tag);
  console_write("...\n");
  n = ink_decode_ascii_ex(arena, fx, prompt, out, (int)sizeof(out), n_new, &st);
  if (n < 1 || !st.ok) {
    console_write("DECODE FAIL\n");
    return;
  }
  emit_decode_result(tag, out, &st, "DECODE ASCII PASS");
}

/* Real SQ-15 pack decode (libink forward) — freestanding, pas Strata/:8080. */
static void run_decode_pack_prompt(const ink_pack *pack, ink_arena *arena,
                                   const char *prompt, const char *tag,
                                   int n_new) {
  char out[160];
  ink_decode_stats st;
  size_t man_n;
  int n;
  if (!pack || !pack->ok) {
    console_write("decode pack SKIP (no pack)\n");
    return;
  }
  man_n = (size_t)(ink_manifest_json_end - ink_manifest_json);
  ink_arena_reset(arena);
  console_write("decode-pack ");
  console_write(tag);
  console_write("...\n");
  n = ink_decode_pack_ex(arena, pack, ink_manifest_json, man_n, prompt, out,
                         (int)sizeof(out), n_new, &st);
  if (n < 1 || !st.ok) {
    console_write("DECODE PACK FAIL\n");
    return;
  }
  emit_decode_result(tag, out, &st, "DECODE PACK PASS");
}

static void run_decode(const ink_fixture *fx, ink_arena *arena) {
  run_decode_prompt(fx, arena, "hi", "hi", 32);
}

static void run_decode_threejs(const ink_fixture *fx, ink_arena *arena) {
  run_decode_prompt(fx, arena, ink_prompt_threejs, "threejs", 48);
}

static unsigned char g_tok_scratch[8UL << 20];

static void run_decode_threejs_pack(const ink_pack *pack, ink_arena *arena) {
  char out[4096];
  ink_decode_stats st;
  ink_tok_table tok;
  ink_tok_ids pids;
  size_t man_n, detok_n, ids_n;
  int n;
  if (!pack || !pack->ok)
    return;
  man_n = (size_t)(ink_manifest_json_end - ink_manifest_json);
  detok_n = (size_t)(ink_detok_bin_end - ink_detok_bin);
  ids_n = (size_t)(ink_prompt_ids_bin_end - ink_prompt_ids_bin);
  if (ink_tok_bind_detok(&tok, ink_detok_bin, detok_n, g_tok_scratch,
                         sizeof(g_tok_scratch)) != 0 ||
      ink_tok_bind_ids(&pids, ink_prompt_ids_bin, ids_n) != 0) {
    console_write("tok bind FAIL — fallback ASCII pack\n");
    run_decode_pack_prompt(pack, arena, ink_prompt_threejs, "threejs-pack", 2);
    return;
  }
  console_write("decode-pack-tok threejs...\n");
  ink_arena_reset(arena);
  /* n_new: full-vocab unembed + forward_48 per token (~3s/tok host). */
  n = ink_decode_pack_tok_ex(arena, pack, ink_manifest_json, man_n, &pids, &tok,
                             out, (int)sizeof(out), 16, &st);
  if (n < 1 || !st.ok) {
    console_write("DECODE PACK TOK FAIL n=");
    console_write_dec((unsigned long)(n < 0 ? -n : n));
    console_write(" ok=");
    console_write_dec((unsigned long)st.ok);
    console_write("\n");
    return;
  }
  emit_decode_result("threejs-pack-tok", out, &st, "DECODE PACK TOK PASS");
}

static const char *mb_cmdline(void) {
  const unsigned int *info;
  if (!g_mb_info)
    return 0;
  info = (const unsigned int *)(unsigned long)g_mb_info;
  if ((info[0] & 4u) == 0)
    return 0;
  return (const char *)(unsigned long)info[4];
}

static int cmdline_has(const char *needle) {
  const char *cmd = mb_cmdline();
  int i, j;
  if (!cmd || !needle || !needle[0])
    return 0;
  for (i = 0; cmd[i]; i++) {
    for (j = 0; needle[j] && cmd[i + j] == needle[j]; j++) {
    }
    if (!needle[j])
      return 1;
  }
  return 0;
}

void kernel_main(void) {
  ink_pack pack;
  ink_fixture fx;
  ink_arena arena;
  const void *nv;
  unsigned long long nv_addr = 0;
  int fx_ok = 0;
  int smoke = 0;
  int play = 0;

  console_init();
  /* VNC shows VGA: keep logs on serial only so the screen stays clean. */
  console_set_vga(0);
  console_write("inkling-zero>\n");
  console_write("mb=");
  console_write_hex64((unsigned long long)g_mb_magic);
  console_write("\n");
  smoke = cmdline_has("smoke");
  play = cmdline_has("play");
  if (smoke)
    console_write("mode=smoke\n");
  if (play)
    console_write("mode=play\n");

  ink_arena_init(&arena, (void *)ARENA_PHYS, ARENA_SIZE);
  console_write("arena ok\n");

  {
    const void *fx_nv = 0;
    unsigned long long fx_addr = 0;
    scan_nvdimms(&nv, &nv_addr, &fx_nv, &fx_addr);
    if (!nv && fx_nv) {
      nv = fx_nv;
      nv_addr = fx_addr;
    }
    if (!nv) {
      console_write("NVDIMM STRATA not found\n");
    } else {
      console_write("NVDIMM STRATA pack @");
      console_write_hex64(nv_addr);
      console_write("\n");
      if (ink_pack_bind(&pack, nv, 4096) == 0) {
        unsigned long long mx = 4096;
        int si;
        for (si = 0; si < INK_STRATA_NUM_SECTIONS; si++) {
          unsigned long long e =
              pack.section[si].file_offset + pack.section[si].byte_length;
          if (e > mx)
            mx = e;
        }
        pack.bytes = (size_t)mx;
        pack.map = nv;
        pack.ok = 1;
        console_write("ink_pack_bind OK sections=");
        console_write_dec(pack.num_sections);
        console_write(" pack_bytes=");
        console_write_dec((unsigned long)pack.bytes);
        console_write("\n");
      } else {
        console_write("ink_pack_bind FAIL\n");
        pack.ok = 0;
      }
    }
    if (fx_nv) {
      /* Fixture image ≈ 58 MiB ; hint must cover INKZ total. */
      if (ink_fixture_open(&fx, fx_nv, 128UL << 20) == 0) {
        fx_ok = 1;
        console_write("INKZ fixture OK @");
        console_write_hex64(fx_addr);
        console_write(" n=");
        console_write_dec(fx.n);
        console_write("\n");
      } else {
        console_write("INKZ fixture open FAIL\n");
      }
    } else if (nv) {
      console_write("INKZ fixture not found (pack-only NVDIMM)\n");
    }
  }

  /* --play : skip long decode, jump straight to VGA shmup (loop). */
  if (play) {
    console_write("autoplay shmup\n");
    for (;;) {
      console_set_vga(1);
      console_vga_clear(0x01);
      ink_shmup_run(0, 0);
      console_set_vga(0);
      console_write("shmup round done — replay\n");
    }
  } else if (fx_ok) {
    run_layer_guest(&fx, &arena);
    run_decode(&fx, &arena);
    run_decode_threejs(&fx, &arena);
    if (pack.ok)
      run_decode_threejs_pack(&pack, &arena);
  } else if (nv) {
    run_decode(NULL, &arena);
    run_decode_threejs(NULL, &arena);
    if (pack.ok)
      run_decode_threejs_pack(&pack, &arena);
  }

  if (smoke) {
    console_set_vga(1);
    ink_shmup_run(1, 90);
    console_set_vga(0);
    console_write("=== SMOKE_DONE ===\n");
    __asm__ __volatile__("movw $0x2000, %%ax; movw $0x604, %%dx; outw %%ax, %%dx"
                         :
                         :
                         : "ax", "dx");
    for (;;)
      __asm__ __volatile__("hlt");
  }

  console_write("shell: layer|decode|threejs|game|q|prompt\n");
  for (;;) {
    char line[128];
    int n = 0;
    console_write("inkling-zero> ");
    for (;;) {
      char c = serial_getc();
      if (c == '\r' || c == '\n') {
        console_write("\n");
        break;
      }
      if ((c == 8 || c == 127) && n > 0) {
        n--;
        console_write("\b \b");
        continue;
      }
      if (n + 1 < (int)sizeof(line)) {
        line[n++] = c;
        console_putc(c);
      }
    }
    line[n] = 0;
    if (n == 1 && line[0] == 'q') {
      console_write("halt\n");
      for (;;)
        __asm__ __volatile__("hlt");
    }
    if (n == 0)
      continue;
    if (line[0] == 'l' && fx_ok)
      run_layer_guest(&fx, &arena);
    else if (line[0] == 'd')
      run_decode(fx_ok ? &fx : NULL, &arena);
    else if (line[0] == 't')
      run_decode_threejs(fx_ok ? &fx : NULL, &arena);
    else if (line[0] == 'g') {
      console_set_vga(1);
      console_vga_clear(0x01);
      ink_shmup_run(0, 0);
      console_set_vga(0);
    } else {
      char out[128];
      ink_arena_reset(&arena);
      if (ink_decode_ascii(&arena, fx_ok ? &fx : NULL, line, out,
                           (int)sizeof(out), 48) > 0) {
        console_write(out);
        console_write("\n");
      } else {
        console_write("decode err\n");
      }
    }
  }
}
