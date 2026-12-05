#!/usr/bin/env bash
# Banc de validation — trois verdicts séparés (Alex / plan classique).
#   decode_ok  : forward host termine (INK_STRICT)
#   match_ref  : top-1 == strata_top1 si renseigné dans expected.json
#   artifact_runs : hors scope ici (voir GATEWAY_PROOF=1)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PACK="${INK_PACK:-nvdimm/sq15-aligned.strata}"
EXPECT="$ROOT/fixtures/refs/expected.json"
OUT_DIR="$ROOT/build/validate"
MODE="${VALIDATE_MODE:-smoke}" # smoke | full
mkdir -p "$OUT_DIR"

if [[ ! -f "$PACK" ]]; then
  echo "VERDICT decode_ok=SKIP reason=missing_pack path=$PACK"
  echo "VERDICT match_ref=SKIP"
  echo "VERDICT artifact_runs=SKIP"
  echo "Place SQ-15 at $PACK (or INK_PACK=…) — non versionné."
  exit 3
fi

make -C "$ROOT" build/ablate_host >/dev/null

declare -a PROMPTS=()
if [[ "$MODE" == "full" ]]; then
  PROMPTS=(n1 n8 n32)
elif [[ "$MODE" == "n135" ]]; then
  PROMPTS=(n135)
else
  # smoke: n1 only, SKIP_MOE for vitesse harnais (STRICT compte les stand-ins)
  PROMPTS=(n1)
fi

decode_fail=0
match_fail=0
match_pending=0

for id in "${PROMPTS[@]}"; do
  ids="fixtures/refs/prompt_${id}.ids"
  n="${id#n}"
  log="$OUT_DIR/${id}.log"
  echo "=== validate $id n=$n mode=$MODE ==="
  env_extra=()
  if [[ "$MODE" == "smoke" ]]; then
    env_extra+=(INK_SKIP_MOE=1)
  fi
  # shellcheck disable=SC2086
  if ! env INK_STRICT=1 "${env_extra[@]}" ./build/ablate_host \
      --n="$n" --ids="$ids" --pack="$PACK" | tee "$log"; then
    echo "VERDICT decode_ok=FAIL prompt=$id"
    decode_fail=1
    continue
  fi
  echo "VERDICT decode_ok=PASS prompt=$id"

  best=$(grep -oE 'VERDICT decode_ok=PASS best=[0-9]+' "$log" | head -1 | grep -oE '[0-9]+$' || true)
  strata=$(python3 - "$EXPECT" "$id" <<'PY'
import json,sys
exp=json.load(open(sys.argv[1]))
pid=sys.argv[2]
for p in exp["prompts"]:
  if p["id"]==pid:
    v=p.get("strata_top1")
    print("" if v is None else v)
    break
else:
  print("")
PY
)
  if [[ -z "$strata" ]]; then
    echo "VERDICT match_ref=PENDING prompt=$id host_best=${best:-?} (remplir strata_top1)"
    match_pending=1
  elif [[ "$best" == "$strata" ]]; then
    echo "VERDICT match_ref=PASS prompt=$id top1=$best"
  else
    echo "VERDICT match_ref=FAIL prompt=$id host=$best strata=$strata"
    match_fail=1
  fi
done

echo "VERDICT artifact_runs=SKIP (use make gateway-prove)"

if (( decode_fail )); then
  exit 1
fi
if (( match_fail )); then
  exit 2
fi
echo "=== validate $MODE done (pending_match=$match_pending) ==="
exit 0
