#!/usr/bin/env bash
# Inkling Zero-App — QEMU/KVM via Docker (pattern zero-app-os-demo).
#   --smoke     headless serial, auto halt
#   --play      VNC + noVNC : jeu VGA shmup (touche `g` au shell)
#   --sq15      NVDIMM SQ-15 14 Go
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ELF="$ROOT/os/inkling-zero.elf"
FIX="$ROOT/nvdimm/inkling-fixture.bin"
IMG="${INK_QEMU_IMAGE:-tianon/qemu:native}"
PY_IMG="${ZERO_APP_PY_IMAGE:-python:3.12-alpine}"
SMP="${SMP:-4}"
MEM="${MEM:-3G}"
MAXMEM="${MAXMEM:-8G}"
SMOKE=0
SQ15=0
PLAY=0
VNC_PORT="${VNC_PORT:-5902}"
NOVNC_PORT="${NOVNC_PORT:-6082}"
QEMU_NAME="${QEMU_NAME:-inkling-zero-qemu}"
PROXY_NAME="${PROXY_NAME:-inkling-zero-novnc}"
NOVNC_DIR="${NOVNC_DIR:-$HOME/Work/zero-app-os-demo/vendor/noVNC}"

for a in "$@"; do
  case "$a" in
    --smoke) SMOKE=1 ;;
    --sq15) SQ15=1 ;;
    --play) PLAY=1 ;;
  esac
done

[ -f "$ELF" ] || { echo "manque $ELF — make elf" >&2; exit 1; }
[ -e /dev/kvm ] || { echo "pas de /dev/kvm" >&2; exit 1; }
command -v docker >/dev/null || { echo "docker requis" >&2; exit 1; }

INKZ_FIX="$ROOT/nvdimm/inkling-fixture.bin"
INKZ_DEMO=""
INKZ_ZSIZE=0
if [ "$SQ15" = 1 ]; then
  FIX="$ROOT/nvdimm/sq15-aligned.strata"
  if [ ! -f "$FIX" ]; then
    echo "manque $FIX — rebuild aligned SQ-15" >&2
    exit 1
  fi
  if [ ! -f "$INKZ_FIX" ]; then
    echo "manque $INKZ_FIX — make fixture (INKZ sidecar pour layer0)" >&2
    exit 1
  fi
  MEM=3G
  MAXMEM=32G
  INKZ_DEMO="/demo/nvdimm/$(basename "$INKZ_FIX")"
  INKZ_ZSIZE=$(stat -c '%s' "$INKZ_FIX")
fi

[ -f "$FIX" ] || { echo "manque $FIX — make fixture" >&2; exit 1; }
ZSIZE=$(stat -c '%s' "$FIX")
DEMO_FIX="/demo/nvdimm/$(basename "$FIX")"
mkdir -p "$ROOT/build"

docker rm -f "$QEMU_NAME" "$PROXY_NAME" >/dev/null 2>&1 || true
docker pull -q "$IMG" >/dev/null

# --sq15 : fixture INKZ first (@4 GiB) + SQ-15 pack second (@~4 GiB+58 MiB).
NVDIMM_OBJS=()
if [ "$SQ15" = 1 ]; then
  NVDIMM_OBJS=(
    -object "memory-backend-file,id=zfix,mem-path=${INKZ_DEMO},size=${INKZ_ZSIZE},readonly=on,share=on"
    -device nvdimm,id=nvfx,memdev=zfix,unarmed=on
    -object "memory-backend-file,id=zmodel,mem-path=${DEMO_FIX},size=${ZSIZE},readonly=on,share=on"
    -device nvdimm,id=nv1,memdev=zmodel,unarmed=on
  )
else
  NVDIMM_OBJS=(
    -object "memory-backend-file,id=zmodel,mem-path=${DEMO_FIX},size=${ZSIZE},readonly=on,share=on"
    -device nvdimm,id=nv1,memdev=zmodel,unarmed=on
  )
fi

if [ "$PLAY" = 1 ]; then
  if [ ! -f "$NOVNC_DIR/vnc.html" ]; then
    echo "manque noVNC ($NOVNC_DIR) — clone zero-app-os-demo vendor" >&2
    exit 1
  fi
  ln -sfn vnc.html "$NOVNC_DIR/index.html" 2>/dev/null || true
  VNC_INDEX=$((VNC_PORT - 5900))
  URL="http://127.0.0.1:${NOVNC_PORT}/vnc.html?autoconnect=1&resize=scale&path=websockify"
  echo "Inkling Zero-App PLAY (Docker+$IMG)"
  echo "  1) laisse ce terminal ouvert"
  echo "  2) ouvre : $URL"
  echo "  3) le shmup démarre tout seul (WASD, space, 1/2/3, q)"
  echo "  Ctrl-C = stop"
  docker pull -q "$PY_IMG" >/dev/null
  docker run -d --name "$QEMU_NAME" \
    --device /dev/kvm \
    -p "127.0.0.1:${VNC_PORT}:${VNC_PORT}" \
    -v "$ROOT:/demo:ro" \
    "$IMG" \
    qemu-system-x86_64 -enable-kvm -cpu host \
      -machine pc,nvdimm=on \
      -smp "$SMP" \
      -m "${MEM},slots=4,maxmem=${MAXMEM}" \
      -vga std \
      -display "vnc=0.0.0.0:${VNC_INDEX}" \
      "${NVDIMM_OBJS[@]}" \
      -kernel /demo/os/inkling-zero.elf \
      -append play \
      -no-reboot \
    >/dev/null
  for i in $(seq 1 100); do
    if ss -ltn 2>/dev/null | grep -q "127.0.0.1:${VNC_PORT}"; then break; fi
    sleep 0.2
  done
  docker run -d --name "$PROXY_NAME" \
    --network host \
    -v "$NOVNC_DIR:/novnc:ro" \
    "$PY_IMG" \
    sh -c "pip install -q websockify && exec websockify --web=/novnc 0.0.0.0:${NOVNC_PORT} 127.0.0.1:${VNC_PORT}" \
    >/dev/null
  for i in $(seq 1 120); do
    if curl -sf -o /dev/null "http://127.0.0.1:${NOVNC_PORT}/vnc.html"; then break; fi
    sleep 0.5
  done
  echo "ready: $URL"
  trap 'docker rm -f "$PROXY_NAME" "$QEMU_NAME" >/dev/null 2>&1 || true' EXIT INT TERM
  docker logs -f "$QEMU_NAME" || true
  exit 0
fi

QEMU_ARGS=(
  qemu-system-x86_64 -enable-kvm -cpu host
  -machine pc,nvdimm=on
  -smp "$SMP"
  -m "${MEM},slots=4,maxmem=${MAXMEM}"
  "${NVDIMM_OBJS[@]}"
  -kernel /demo/os/inkling-zero.elf
  -no-reboot
  -nographic -serial mon:stdio
)
if [ "$SMOKE" = 1 ]; then
  QEMU_ARGS+=(-append smoke)
fi

if [ "$SMOKE" = 1 ]; then
  if [ "$SQ15" = 1 ]; then
    echo "SMOKE Docker QEMU (${IMG}) sq15=$(basename "$FIX") + inkz=$(basename "$INKZ_FIX")…"
  else
    echo "SMOKE Docker QEMU (${IMG}) file=$(basename "$FIX") size=$ZSIZE…"
  fi
  set +e
  timeout "${SMOKE_TIMEOUT:-120}"s docker run --rm --name "$QEMU_NAME" \
    --device /dev/kvm \
    -v "$ROOT:/demo:ro" \
    "$IMG" \
    "${QEMU_ARGS[@]}" \
    >"$ROOT/build/qemu-smoke.log" 2>&1
  rc=$?
  set -e
  if [ "$SQ15" = 1 ]; then
    if grep -aq "pack_bytes=" "$ROOT/build/qemu-smoke.log" && \
       grep -aq "INKZ fixture OK" "$ROOT/build/qemu-smoke.log" && \
       grep -aq "PACK LAYER GUEST PASS" "$ROOT/build/qemu-smoke.log" && \
       grep -aq "PERF tag=threejs" "$ROOT/build/qemu-smoke.log"; then
      echo "=== QEMU SQ-15 14G PASS ==="
      grep -aE "STRATA|INKZ|PACK LAYER|PERF |DECODE ASCII|DECODE PACK|GAME SHMUP|SMOKE_DONE" "$ROOT/build/qemu-smoke.log" | head -50
      if grep -aq "DECODE PACK TOK PASS" "$ROOT/build/qemu-smoke.log"; then
        echo "=== DECODE PACK TOK GUEST PASS ==="
        exit 0
      fi
      if grep -aq "DECODE PACK PASS" "$ROOT/build/qemu-smoke.log"; then
        echo "=== DECODE PACK GUEST PASS (ASCII) ==="
        echo "WARN: DECODE PACK TOK not in log" >&2
        exit 1
      fi
      echo "WARN: DECODE PACK / TOK not in log (guest forward may have failed)" >&2
      exit 1
    fi
  elif grep -aq "PACK LAYER GUEST PASS" "$ROOT/build/qemu-smoke.log" && \
       grep -aq "STRATA magic OK" "$ROOT/build/qemu-smoke.log" && \
       grep -aq "GAME SHMUP PASS" "$ROOT/build/qemu-smoke.log"; then
    echo "=== QEMU SMOKE PASS ==="
    grep -aE "STRATA magic|PACK LAYER|DECODE ASCII|PERF |GAME SHMUP|SMOKE_DONE" "$ROOT/build/qemu-smoke.log" | head -50
    python3 - "$ROOT/build/qemu-smoke.log" <<'PY' || true
import os, re, sys
log = open(sys.argv[1], errors="replace").read()
mhz = float(os.environ.get("INK_TSC_MHZ", "5582"))
for m in re.finditer(
    r"PERF tag=(\S+) prompt_bytes=(\d+) gen_tokens=(\d+) prefill_cycles=(\d+) gen_cycles=(\d+)",
    log,
):
    tag, pb, gt, pc, gc = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
    pref_s = pc / (mhz * 1e6)
    gen_s = gc / (mhz * 1e6) if gc else 0.0
    print(
        f"PERF_HOST tag={tag} prefill_s={pref_s:.3f} gen_s={gen_s:.3f} "
        f"prefill_tok_s={pb/pref_s:.1f} gen_tok_s={gt/gen_s:.1f} tsc_mhz={mhz}"
    )
PY
    exit 0
  fi
  echo "=== QEMU SMOKE FAIL (rc=$rc) ===" >&2
  tail -80 "$ROOT/build/qemu-smoke.log" >&2 || true
  exit 1
fi

echo "Inkling Zero-App via Docker+$IMG (serial)"
echo "  NVDIMM=$FIX ($ZSIZE) → $DEMO_FIX"
echo "  shell: g = shmup · ou ./host/run-qemu.sh --play pour VNC"
echo "  Ctrl-C stop"
docker run --rm -it --name "$QEMU_NAME" \
  --device /dev/kvm \
  -v "$ROOT:/demo:ro" \
  "$IMG" \
  "${QEMU_ARGS[@]}"
