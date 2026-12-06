#!/usr/bin/env bash
# Fast L5p0 prelude sweep (qp=0..11, strictly within chat-header match vs Strata).
# Runs on Linux host with nvdimm/sq15-aligned.strata and /tmp/strata_attn_v5.
#
# Usage: ./host/sweep_l5_prelude.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${PY:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

ST_DIR="${ST_DIR:-/tmp/strata_attn_v5}"
IDS="${IDS:-fixtures/refs/prompt_n32.ids}"
N_TOK="${N_TOK:-12}"

make -s build/ablate_host

BASE_ENV=(
  INK_DYN_SCONV_HF=1
  INK_MOE_SF4_DENOM=2688
  INK_NO_ATTN_CLAMP=1
  INK_DUMP_L5_KV_SERIES=1
)

echo "=== 1. Baseline HF+spec + prelude sublayer dumps (n=${N_TOK}) ==="
env "${BASE_ENV[@]}" INK_DUMP_PRELUDE_SUBLAYERS=0,1,2,4,8 \
  ./build/ablate_host --n="$N_TOK" --ids="$IDS" >/dev/null 2>&1

if [ -d /tmp/strata_v5_minctx1 ]; then
  echo ""
  echo "=== 2. lstsq in_q* comparison: RAW_WQ (biased) vs SCALED_CLIP (fixed) + prelude decomp ==="
  "$PY" host/lstsq_inq_star.py --raw-wq || true
  echo ""
  "$PY" host/lstsq_inq_star.py --with-rel --decompose-prelude || true
else
  echo "(skip lstsq_inq_star.py: /tmp/strata_v5_minctx1 not found)"
fi

if [ ! -f "$ST_DIR/K.f32" ] || [ ! -f "$ST_DIR/V.f32" ]; then
  echo "missing $ST_DIR/{K,V}.f32 — cannot run K/V series sweep" >&2
  exit 1
fi

echo ""
echo "=== 3. Targeted L0-L4 sweep on L5p0 K/V (post-sconv/post-rms, ST=$ST_DIR, qp=0,1,2,4,8) ==="
printf "%-28s  %6s %6s | %6s %6s | %6s %6s | %6s %6s | %6s %6s\n" \
  "config" "K0" "V0" "K1" "V1" "K2" "V2" "K4" "V4" "K8" "V8"

run_case() {
  local label="$1"
  shift
  env "${BASE_ENV[@]}" "$@" \
    ./build/ablate_host --n="$N_TOK" --ids="$IDS" >/dev/null 2>&1
  "$PY" - "$label" "$ST_DIR" <<'PY'
import sys
from pathlib import Path
import numpy as np

label, st_dir = sys.argv[1], Path(sys.argv[2])
KV = 1024
fk = np.fromfile("/tmp/fs_l5_series_k.f32", dtype=np.float32).reshape(-1, KV)
fv = np.fromfile("/tmp/fs_l5_series_v.f32", dtype=np.float32).reshape(-1, KV)
sk = np.fromfile(st_dir / "K.f32", dtype=np.float32).reshape(-1, KV)
sv = np.fromfile(st_dir / "V.f32", dtype=np.float32).reshape(-1, KV)

def c(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

vals = []
for p in (0, 1, 2, 4, 8):
    vals.extend([c(fk[p], sk[p]), c(fv[p], sv[p])])

print(
    f"{label:<28s}  "
    f"{vals[0]:6.3f} {vals[1]:6.3f} | "
    f"{vals[2]:6.3f} {vals[3]:6.3f} | "
    f"{vals[4]:6.3f} {vals[5]:6.3f} | "
    f"{vals[6]:6.3f} {vals[7]:6.3f} | "
    f"{vals[8]:6.3f} {vals[9]:6.3f}"
)
PY
}

run_case "base (HF+spec FULL)"
run_case "SKIP_MOE"                 INK_SKIP_MOE=1
run_case "MOE_ROUTE_SCALE=1.0"      INK_MOE_ROUTE_SCALE=1.0
run_case "MOE_ROUTE_SCALE=2.0"      INK_MOE_ROUTE_SCALE=2.0
run_case "MOE_ROUTE_SCALE=4.0"      INK_MOE_ROUTE_SCALE=4.0
run_case "SCONV_REVERSE (all)"      INK_SCONV_REVERSE=1
run_case "KV_SCONV_REVERSE (L0-4)"  INK_KV_SCONV_REVERSE=1
run_case "POST_SCONV_REVERSE"       INK_POST_SCONV_REVERSE=1
run_case "ATTN_SCALE=inv_d"         INK_ATTN_SCALE=inv_d
run_case "REL_TRANSPOSE=1"          INK_REL_TRANSPOSE=1
run_case "SINK_SUB=1"               INK_SINK_SUB=1
run_case "SKIP_KV_SCONV_LOCAL=1"    INK_SKIP_KV_SCONV_LOCAL=1
run_case "SKIP_ATTN_SCONV_LOCAL=1"  INK_SKIP_ATTN_SCONV_LOCAL=1
run_case "SKIP_MLP_SCONV=1"         INK_SKIP_MLP_SCONV=1
run_case "SKIP_MOE + SCONV_REV"     INK_SKIP_MOE=1 INK_SCONV_REVERSE=1
run_case "SKIP_MOE + KV_SCONV_REV"  INK_SKIP_MOE=1 INK_KV_SCONV_REVERSE=1
run_case "SKIP_MOE + POST_SCONV_REV" INK_SKIP_MOE=1 INK_POST_SCONV_REVERSE=1
