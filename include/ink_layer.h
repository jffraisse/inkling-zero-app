#ifndef INK_LAYER_H
#define INK_LAYER_H

#include "ink_abi.h"
#include "ink_arena.h"
#include "ink_fixture.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ink_layer0_stats {
  double l2_in;
  double l2_out;
  int router_ids[INK_TOP_K];
  int ok;
} ink_layer0_stats;

/* Run simplified layer0 from INKZ fixture (real SQ-15 weights). */
int ink_layer0_from_fixture(const ink_fixture *fx, ink_arena *arena,
                            ink_layer0_stats *st);

#ifdef __cplusplus
}
#endif
#endif
