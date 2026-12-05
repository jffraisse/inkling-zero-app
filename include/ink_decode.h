#ifndef INK_DECODE_H
#define INK_DECODE_H

#include "ink_arena.h"
#include "ink_fixture.h"
#include "ink_pack.h"
#include "ink_tok.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_decode_stats {
  int prompt_bytes;
  int gen_tokens;
  uint64_t prefill_cycles;
  uint64_t gen_cycles;
  int ok;
} ink_decode_stats;

/* Synth Inkling-shaped decode → printable ASCII (no tokenizer table).
 * Uses 48 visits with tiny deterministic synth FFN; proves guest graph path.
 * If fx non-NULL, layer0 uses real SQ-15 fixture once then continues synth.
 */
int ink_decode_ascii(ink_arena *arena, const ink_fixture *fx,
                     const char *prompt, char *out, int max_out, int n_new);

/* Same + RDTSC timing into *st (nullable). */
int ink_decode_ascii_ex(ink_arena *arena, const ink_fixture *fx,
                        const char *prompt, char *out, int max_out, int n_new,
                        ink_decode_stats *st);

/* Real SQ-15 trunk path (embed mix + forward_48 + unembed ASCII window).
 * Same libink ABI as freestanding guest — not Strata HTTP / OC profiles.
 */
int ink_decode_pack_ex(ink_arena *arena, const ink_pack *pack, const char *man,
                       size_t man_n, const char *prompt, char *out, int max_out,
                       int n_new, ink_decode_stats *st);

/* BPE prompt ids + full-vocab blocked unembed + detok table. */
int ink_decode_pack_tok_ex(ink_arena *arena, const ink_pack *pack, const char *man,
                           size_t man_n, const ink_tok_ids *prompt_ids,
                           const ink_tok_table *tok, char *out, int max_out,
                           int n_new, ink_decode_stats *st);

#ifdef __cplusplus
}
#endif
#endif
