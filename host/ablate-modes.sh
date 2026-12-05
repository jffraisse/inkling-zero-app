#!/usr/bin/env bash
# Dyn-sconv modes on short refs (plan classique dans le harnais Alex).
# Défaut: SKIP_MOE @ n=1,8 — rapide. FULL_MOE=1 pour multi-n complet (lent).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PACK="${INK_PACK:-nvdimm/sq15-aligned.strata}"
OUT="$ROOT/build/ablate-modes"
mkdir -p "$OUT"

if [[ ! -f "$PACK" ]]; then
  echo "missing pack $PACK"; exit 3
fi
make -C "$ROOT" build/ablate_host >/dev/null

modes=(${MODES:-old hf lag0 llama})
# NS="1 8" by default; FULL_MOE=1 keeps same unless NS overridden (32 is slow).
if [[ -n "${NS:-}" ]]; then
  # shellcheck disable=SC2206
  ns=($NS)
elif [[ "${FULL_MOE:-0}" == "1" ]]; then
  ns=(1 8)
else
  ns=(1 8)
fi

summary="$OUT/summary.tsv"
echo -e "mode\tn\tbest\t2140\t220\tgap" >"$summary"

for mode in "${modes[@]}"; do
  for n in "${ns[@]}"; do
    ids="fixtures/refs/prompt_n${n}.ids"
    log="$OUT/${mode}_n${n}.log"
    echo "=== mode=$mode n=$n FULL_MOE=${FULL_MOE:-0} ==="
    env_vars=(INK_STRICT=1)
    case "$mode" in
      hf) env_vars+=(INK_DYN_SCONV_HF=1) ;;
      lag0) env_vars+=(INK_DYN_SCONV_LAG0=1) ;;
      llama) env_vars+=(INK_DYN_SCONV_LLAMA=1) ;;
      old) ;;
    esac
    if [[ "${FULL_MOE:-0}" != "1" ]]; then
      env_vars+=(INK_SKIP_MOE=1)
    fi
    env "${env_vars[@]}" ./build/ablate_host --n="$n" --ids="$ids" --pack="$PACK" \
      | tee "$log"
    # parse probes
    line=$(grep 'after_prefill_n=' "$log" | tail -1 || true)
    best=$(echo "$line" | sed -n 's/.*best=\([0-9]*\).*/\1/p')
    p2140=$(echo "$line" | sed -n 's/.*probe2140=\([-0-9.]*\).*/\1/p')
    p220=$(echo "$line" | sed -n 's/.*probe220=\([-0-9.]*\).*/\1/p')
    gap=$(python3 -c "print(round(float('$p220')-float('$p2140'),4))" 2>/dev/null || echo "?")
    echo -e "${mode}\t${n}\t${best}\t${p2140}\t${p220}\t${gap}" >>"$summary"
  done
done

echo "=== summary ==="
column -t -s $'\t' "$summary" 2>/dev/null || cat "$summary"
echo "Ne pas lander hf sans FULL_MOE=1 multi-n (voir docs/FORWARD-PARITY.md)."
