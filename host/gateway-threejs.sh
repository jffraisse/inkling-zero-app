#!/usr/bin/env bash
# Passerelle inkling-zero : guest raisonne (prompt Three.js) → apply hôte → verify WebGL.
# Usage :
#   ./host/gateway-threejs.sh           # SQ-15+INKZ + smoke + apply + verify testThree-shmup2
#   ./host/gateway-threejs.sh --fixture # petite fixture seule
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST_PROJ="${THREE_PROJECT:-$HOME/Work/testThree-shmup2}"
VERIFY="${VERIFY_PLAYABLE:-$HOME/Work/opencode-replay/threejs-shmup/verify-playable.sh}"
LOG="$ROOT/build/qemu-smoke.log"
OUT_MD="$ROOT/build/gateway-threejs-last.md"
APPLY_DIR="$HOST_PROJ/.inkling-zero"
TSC_MHZ="${INK_TSC_MHZ:-5582}"
SQ15=1
for a in "$@"; do
  case "$a" in
    --fixture) SQ15=0 ;;
    --sq15) SQ15=1 ;;
  esac
done

mkdir -p "$ROOT/build"
printf '%s\n' "$HOME/Work/configs-5080/opencode/inkling-zero.jsonc" \
  >"${OPENCODE_ACTIVE_OVERLAY_FILE:-$HOME/.config/opencode/active-overlay}"

echo "=== GATEWAY inkling-zero / Three.js ==="
echo "  guest : inkling-zero-app QEMU ($([ "$SQ15" = 1 ] && echo 'sq15+inkz' || echo fixture))"
echo "  hôte  : $HOST_PROJ"
echo "  profil: inkling-zero (active-overlay)"

make -C "$ROOT" elf >/dev/null
[ "$SQ15" = 1 ] && make -C "$ROOT" fixture >/dev/null
ARGS=(--smoke)
[ "$SQ15" = 1 ] && ARGS=(--sq15 --smoke)
SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-180}" "$ROOT/host/run-qemu.sh" "${ARGS[@]}"

python3 - "$LOG" "$OUT_MD" "$APPLY_DIR" "$TSC_MHZ" <<'PY'
import json, re, sys, time
from pathlib import Path

log_path, out_path, apply_dir_s, mhz_s = sys.argv[1:5]
mhz = float(mhz_s)
apply_dir = Path(apply_dir_s)
log = open(log_path, errors="replace").read()
lines = [
    "# inkling-zero · gateway Three.js",
    f"guest_log: {log_path}",
    "",
]
arts = [
    (m.group(1), m.group(2).strip())
    for m in re.finditer(
        r"---BEGIN ARTIFACT tag=(\S+)---\n(.*?)\n---END ARTIFACT---",
        log,
        re.S,
    )
]
if not arts:
    arts = [
        (m.group(1), m.group(2).strip())
        for m in re.finditer(r"decode (\S+)\.\.\.\nout=(.*)\nPERF tag=", log)
    ]

perf = {
    m.group(1): m
    for m in re.finditer(
        r"PERF tag=(\S+) prompt_bytes=(\d+) gen_tokens=(\d+) "
        r"prefill_cycles=(\d+) gen_cycles=(\d+)",
        log,
    )
}

guest_threejs_ok = False
threejs_body = ""
threejs_kind = "missing"
for tag, body in arts:
    lines += [f"## artifact:{tag}", "---BEGIN ARTIFACT---", body, "---END ARTIFACT---", ""]
    if tag == "threejs":
        guest_threejs_ok = True
        threejs_body = body
        synth = not re.search(
            r"\b(import|function|const|three|canvas)\b", body, re.I
        )
        threejs_kind = "synth" if synth else "code-ish"
        lines.append(f"artifact_kind: {threejs_kind}")
        lines.append("")

perf_host = {}
for tag, m in perf.items():
    pb, gt, pc, gc = map(int, m.group(2, 3, 4, 5))
    pref_s = pc / (mhz * 1e6)
    gen_s = gc / (mhz * 1e6) if gc else 0.0
    perf_host[tag] = {
        "prompt_bytes": pb,
        "gen_tokens": gt,
        "prefill_s": round(pref_s, 3),
        "gen_s": round(gen_s, 3),
        "prefill_tok_s": round(pb / pref_s, 1) if pref_s else 0,
        "gen_tok_s": round(gt / gen_s, 1) if gen_s else 0,
    }
    lines += [
        f"## PERF {tag}",
        f"prompt_bytes={pb} gen_tokens={gt}",
        f"prefill_s={pref_s:.3f} gen_s={gen_s:.3f}",
        f"prefill_tok_s={pb/pref_s:.1f} gen_tok_s={gt/gen_s:.1f}",
        "",
    ]

inkz_ok = "INKZ fixture OK" in log
layer_ok = "PACK LAYER GUEST PASS" in log
lines += [
    f"inkz_fixture: {'PASS' if inkz_ok else 'FAIL'}",
    f"pack_layer: {'PASS' if layer_ok else 'FAIL/skip'}",
    f"guest_threejs_decode: {'PASS' if guest_threejs_ok or 'PERF tag=threejs' in log else 'FAIL'}",
    "",
]

# --- apply to host sandbox ---
apply_dir.mkdir(parents=True, exist_ok=True)
(apply_dir / "last-artifact-threejs.txt").write_text(threejs_body + "\n", encoding="utf-8")
meta = {
    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "artifact_kind": threejs_kind,
    "inkz_fixture": inkz_ok,
    "pack_layer": layer_ok,
    "perf": perf_host,
}
applied = "metadata-only"
if threejs_kind == "code-ish" and threejs_body.strip():
    dest = apply_dir / "guest-artifact.js"
    dest.write_text(threejs_body + "\n", encoding="utf-8")
    applied = str(dest)
else:
    # synth: do not overwrite game sources; leave breadcrumb for the sandbox
    (apply_dir / "README.md").write_text(
        "# inkling-zero gateway drop\n\n"
        f"artifact_kind: `{threejs_kind}`\n\n"
        "Guest decode is synthetic — host WebGL project unchanged; "
        "verify-playable checks the existing sandbox.\n",
        encoding="utf-8",
    )
    applied = str(apply_dir / "last-artifact-threejs.txt")
meta["applied_path"] = applied
(apply_dir / "last-perf.json").write_text(json.dumps(meta, indent=2) + "\n")
lines += [
    "## host apply",
    f"dir: {apply_dir}",
    f"kind: {threejs_kind}",
    f"applied: {applied}",
    "",
]

open(out_path, "w").write("\n".join(lines) + "\n")
print(f"wrote {out_path}")
print(f"applied → {applied} ({threejs_kind})")
if not (guest_threejs_ok or "PERF tag=threejs" in log):
    raise SystemExit("guest threejs decode missing")
if "sq15" in open(log_path, errors="replace").read().lower() or True:
    # For default gateway (sq15), require INKZ+layer once dual-nvdimm is on.
    if not inkz_ok:
        print("WARN: INKZ fixture not OK in guest log", file=sys.stderr)
PY

echo "=== HOST sandbox verify ==="
set +e
"$VERIFY" "$HOST_PROJ"
vrc=$?
set -e
{
  echo ""
  echo "## host verify"
  echo "project: $HOST_PROJ"
  echo "exit: $vrc  (0=PASS_MIN layout — pas « jouable »)"
} >>"$OUT_MD"

# Require guest INKZ on default sq15 path
if [ "$SQ15" = 1 ]; then
  if ! grep -aq "INKZ fixture OK" "$LOG"; then
    echo "=== GATEWAY FAIL (INKZ fixture still missing on SQ-15) ===" >&2
    exit 1
  fi
  if ! grep -aq "PACK LAYER GUEST PASS" "$LOG"; then
    echo "=== GATEWAY FAIL (PACK LAYER missing) ===" >&2
    exit 1
  fi
fi

if [ "$vrc" -eq 0 ]; then
  echo "=== GATEWAY PASS (INKZ+layer+threejs guest + host apply + PASS_MIN) ==="
  echo "  détail: $OUT_MD"
  echo "  apply:  $APPLY_DIR"
  exit 0
fi
echo "=== GATEWAY FAIL (host verify rc=$vrc) ===" >&2
exit "$vrc"
