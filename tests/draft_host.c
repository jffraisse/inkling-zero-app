#include "ink_abi.h"

#include <stdio.h>

int main(void) {
  ink_model m;
  ink_ctx c;
  int draft[8], n = 0, acc = 0;
  ink_model_init_defaults(&m);
  ink_ctx_init(&c, 64, NULL, 0);
  c.n_past = 10;
  if (ink_draft_propose(&m, &c, 4, draft, &n) != 0 || n != 4) {
    printf("propose FAIL\n");
    return 1;
  }
  if (ink_draft_verify(&m, &c, draft, n, &acc) != 0 || acc != 4) {
    printf("verify FAIL acc=%d\n", acc);
    return 1;
  }
  draft[2] = -1;
  if (ink_draft_verify(&m, &c, draft, n, &acc) != 0 || acc != 2) {
    printf("reject FAIL acc=%d\n", acc);
    return 1;
  }
  printf("=== DRAFT PASS propose=%d accept_prefix=2 ===\n", n);
  return 0;
}
