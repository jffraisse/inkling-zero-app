#!/usr/bin/env bash
# Dump Strata visit=5 at first qp where L>=MINCTX (q/sink/gate + K/V cache).
# Probe binary does NOT export in_v/cur — only q,K,V,sink,gate,rel,attn_out,...
# Usage: ./host/strata_dump_visit5_minctx.sh 1 2 3 5 9
# Out: /tmp/strata_v5_minctx${MINCTX}/
set -euo pipefail
KEY=$(cat "${HOME}/.strata_api_key")
IMG="${STRATA_IMAGE:-ghcr.io/niko1221/strata:0.2.23-cuda13}"
PY="${PY:-/home/jeff/Work/inkling-zero-app/.venv/bin/python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROMPT_JSON=/tmp/chat_threejs.json
"$PY" - <<PY > "$PROMPT_JSON"
import json
from pathlib import Path
content = Path("$ROOT/fixtures/tokenizer/PROMPT-threejs-compact.md").read_text()
print(json.dumps({
  "model": "inkling-2-mini-sq-15",
  "messages": [{"role": "user", "content": content}],
  "max_tokens": 1, "temperature": 0, "reasoning_effort": "none",
}))
PY

recreate() {
  local minctx="$1"
  docker rm -f strata >/dev/null
  # Prefill chunk must be 1 or MINCTX first-fire is overwritten by a 16-token
  # visit-major dump (meta ends as L=16). Also precreate dump dir before start:
  # clearing it after the engine is up yields empty dumps.
  docker run --rm -v strata-data:/data alpine sh -c \
    'rm -rf /data/state/ink_attn_raw; mkdir -p /data/state/ink_attn_raw; chmod 777 /data/state/ink_attn_raw'
  local exact_args=()
  if [ "${STRATA_INK_EXACT:-0}" = "1" ]; then
    exact_args+=(-e STRATA_INK_EXACT=1)
  fi
  docker run -d --name strata --restart unless-stopped --gpus all -p 8080:8080 \
    --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
    -v strata-data:/data \
    -e FAMILY=inkling-2-mini -e MODEL=SQ-15 -e API_KEY="$KEY" \
    -e CONTEXT=32k -e KV=fp8 -e VISION=off -e DRAFTING=off \
    -e STRATA_SET="chunk=1" \
    -e STRATA_INK_NO_GRAPH=1 \
    "${exact_args[@]}" \
    -e STRATA_INK_ATTN_PROBE=/data/state/ink_attn_probe.log \
    -e STRATA_INK_ATTN_PROBE_DUMP=/data/state/ink_attn_raw \
    -e STRATA_INK_ATTN_PROBE_DUMP_VISIT=5 \
    -e STRATA_INK_ATTN_PROBE_MINCTX="$minctx" \
    -e STRATA_INK_ATTN_PROBE_EVERY=1 \
    -e STRATA_INK_ATTN_PROBE_MAXREC=20000 \
    "$IMG" >/dev/null
  # Wait until API up AND latest engine start has --chunk 1 + probe ON
  # (ON is logged to docker.engine.log, not the JSON probe file).
  for _ in $(seq 1 120); do
    if curl -sf -H "Authorization: Bearer $KEY" http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
      if docker exec strata sh -c \
          'tail -n 80 /data/state/strata/launch/docker.engine.log 2>/dev/null \
           | grep -q "\-\-chunk 1" \
           && tail -n 80 /data/state/strata/launch/docker.engine.log 2>/dev/null \
           | grep -q "\[attn-probe\] ON"'; then
        return 0
      fi
    fi
    sleep 5
  done
  echo "strata not ready (chunk=1 / probe ON)" >&2; return 1
}

for minctx in "$@"; do
  echo "=== MINCTX=$minctx ==="
  recreate "$minctx"
  curl -sS http://127.0.0.1:8080/v1/chat/completions \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d @"$PROMPT_JSON" | "$PY" -c 'import sys,json; print(json.load(sys.stdin).get("usage"))'
  out=/tmp/strata_v5_minctx${minctx}
  mkdir -p "$out"
  docker cp strata:/data/state/ink_attn_raw/. "$out/"
  cat "$out/meta.json"; echo
done
