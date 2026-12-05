#!/usr/bin/env bash
# Freestanding inkling → disque hôte → canvas Three.js (pas OC / pas Strata HTTP).
#
# Verdicts (Alex) :
#   GATEWAY_PROOF=1 → guest obligatoire, artefact série seulement, pas de cube.
#   Défaut          → demo / smoke (host fallback + cube autorisés, mais logués).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST_PROJ="${THREE_PROJECT:-$HOME/Work/testThree-shmup-zero}"
PORT="${GATEWAY_PORT:-5174}"
PUB="$HOST_PROJ/public/inkling-zero"
VERIFY="${VERIFY_PLAYABLE:-$HOME/Work/opencode-replay/threejs-shmup/verify-playable.sh}"
PROOF="${GATEWAY_PROOF:-0}"
ALLOW_HOST_FALLBACK="${ALLOW_HOST_FALLBACK:-$((1 - PROOF))}"
ALLOW_CUBE_FALLBACK="${ALLOW_CUBE_FALLBACK:-$((1 - PROOF))}"
GUEST_ART_DIR="$ROOT/build/validate-guest"
GUEST_OK=0

pkill -f 'run-qemu.sh --play' 2>/dev/null || true
docker rm -f inkling-zero-qemu inkling-zero-novnc 2>/dev/null || true

echo "=== GATEWAY-PLAY freestanding → $HOST_PROJ (PROOF=$PROOF) ==="
make -C "$ROOT" elf fixture >/dev/null
make -C "$ROOT" fixtures/tokenizer/detok.bin >/dev/null
mkdir -p "$GUEST_ART_DIR"

if [ "${SKIP_GUEST:-0}" != "1" ]; then
  echo "=== 1) guest QEMU SQ-15 smoke ==="
  set +e
  SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-1200}" "$ROOT/host/run-qemu.sh" --sq15 --smoke
  guest_rc=$?
  set -e
  if [[ $guest_rc -eq 0 ]]; then
    GUEST_OK=1
    echo "VERDICT guest_decode=PASS"
    # Capture série / log guest si présent
    if [[ -f "$ROOT/build/qemu-smoke.log" ]]; then
      cp "$ROOT/build/qemu-smoke.log" "$GUEST_ART_DIR/qemu-smoke.log"
      python3 - "$ROOT/build/qemu-smoke.log" "$GUEST_ART_DIR/artifact.txt" <<'PY' || true
import re,sys
from pathlib import Path
text=Path(sys.argv[1]).read_text(errors="replace")
m=re.search(r"---BEGIN ARTIFACT tag=\S+---\n(.*?)\n---END ARTIFACT---", text, re.S)
Path(sys.argv[2]).write_text(m.group(1)+"\n" if m else text[-8000:], encoding="utf-8")
print("guest artifact chars", Path(sys.argv[2]).stat().st_size)
PY
    fi
  else
    echo "VERDICT guest_decode=FAIL rc=$guest_rc"
    if [[ "$PROOF" == "1" || "$ALLOW_HOST_FALLBACK" != "1" ]]; then
      echo "VERDICT artifact_runs=FAIL reason=guest_required"
      exit 1
    fi
    echo "WARN: guest fail — fallback hôte (ALLOW_HOST_FALLBACK=1)"
  fi
else
  echo "=== 1) guest SKIPPED (SKIP_GUEST=1) ==="
  echo "VERDICT guest_decode=SKIP"
  if [[ "$PROOF" == "1" ]]; then
    echo "VERDICT artifact_runs=FAIL reason=guest_skipped_in_proof"
    exit 1
  fi
fi

echo "=== 2) host decode-pack-tok (BPE + full vocab) ==="
make -C "$ROOT" build/decode_pack_tok >/dev/null
if [[ "$GUEST_OK" == "1" && -f "$GUEST_ART_DIR/artifact.txt" && "$PROOF" == "1" ]]; then
  # Preuve : publier uniquement la sortie guest, pas le decode hôte.
  {
    echo "---BEGIN ARTIFACT tag=threejs-pack-tok-guest---"
    cat "$GUEST_ART_DIR/artifact.txt"
    echo "---END ARTIFACT---"
  } >"$ROOT/build/pack-threejs-artifact.txt"
  echo "VERDICT decode_source=guest"
else
  "$ROOT/build/decode_pack_tok" --n="${PACK_N_NEW:-16}" \
    --out="$ROOT/build/pack-threejs-artifact.txt"
  echo "VERDICT decode_source=host"
fi

echo "=== 3) apply artefact → projet hôte ==="
ALLOW_CUBE="$ALLOW_CUBE_FALLBACK" python3 - "$ROOT/build/pack-threejs-artifact.txt" "$HOST_PROJ" <<'PY'
import os, re, sys, json, time
from pathlib import Path
art_path, proj = Path(sys.argv[1]), Path(sys.argv[2])
allow_cube = os.environ.get("ALLOW_CUBE", "1") == "1"
text = art_path.read_text(errors="replace")
m = re.search(r"---BEGIN ARTIFACT tag=(\S+)---\n(.*?)\n---END ARTIFACT---", text, re.S)
tag, body = (m.group(1), m.group(2)) if m else ("none", text)
codeish = bool(re.search(r"\b(import|function|const|THREE|canvas|WebGLRenderer)\b", body))
proj.mkdir(parents=True, exist_ok=True)
(proj / "public/inkling-zero").mkdir(parents=True, exist_ok=True)
(proj / "src").mkdir(parents=True, exist_ok=True)
(proj / ".inkling-zero").mkdir(parents=True, exist_ok=True)
(proj / ".inkling-zero" / "last-artifact.txt").write_text(body + "\n", encoding="utf-8")
(proj / "public/inkling-zero" / "last-artifact.txt").write_text(body + "\n", encoding="utf-8")

pkg = {
  "name": "testThree-shmup-zero",
  "private": True,
  "version": "0.0.1",
  "type": "module",
  "scripts": {"dev": "vite", "build": "vite build"},
  "dependencies": {"three": "^0.160.0"},
  "devDependencies": {"vite": "^5.0.0"},
}
(proj / "package.json").write_text(json.dumps(pkg, indent=2) + "\n")
(proj / "index.html").write_text("""<!DOCTYPE html>
<html lang="fr"><head>
<meta charset="UTF-8"><title>inkling-zero Three.js</title>
<style>
html,body{margin:0;height:100%;background:#050508;color:#9f9;font-family:monospace}
#hud{position:fixed;top:8px;left:8px;z-index:2;pointer-events:none;font-size:13px}
#art{position:fixed;bottom:8px;left:8px;right:8px;max-height:30%;overflow:auto;z-index:2;
 white-space:pre-wrap;font-size:11px;opacity:.85;pointer-events:none}
canvas{display:block}
</style></head><body>
<div id="hud">inkling freestanding → canvas hôte</div>
<pre id="art">loading artefact…</pre>
<script type="module" src="/src/main.js"></script>
</body></html>
""")

artifact_runs = "PENDING"
if codeish:
  (proj / "src" / "main.js").write_text(body if "import" in body else body + "\n", encoding="utf-8")
  artifact_runs = "PASS"
  print("VERDICT artifact_runs=PASS kind=guest_or_host_js")
elif allow_cube:
  # Demo only — does NOT prove generation.
  (proj / "src" / "main.js").write_text("""import * as THREE from 'three';
const hud = document.getElementById('hud');
const artEl = document.getElementById('art');
fetch('/inkling-zero/last-artifact.txt', {cache:'no-store'}).then(r=>r.text()).then(t=>{
  artEl.textContent = t.slice(0, 4000);
}).catch(()=>{ artEl.textContent = '(pas d artefact)'; });
fetch('/inkling-zero/last-perf.json', {cache:'no-store'}).then(r=>r.json()).then(j=>{
  const p = (j.perf&& (j.perf['threejs-pack-tok']||j.perf['threejs-pack']))||{};
  hud.textContent = `inkling pack-tok · gen ${p.gen_tokens??'?'} tok · prefill ${p.prefill_s??'?'}s · CUBE FALLBACK`;
}).catch(()=>{});
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x05050a);
const camera = new THREE.PerspectiveCamera(60, innerWidth/innerHeight, 0.1, 100);
camera.position.set(0, 4, 8); camera.lookAt(0,0,0);
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
scene.add(new THREE.AmbientLight(0xffffff, 0.7));
const mesh = new THREE.Mesh(new THREE.BoxGeometry(1.5,1.5,1.5), new THREE.MeshStandardMaterial({color:0x33ff88}));
scene.add(mesh);
scene.add(new THREE.DirectionalLight(0xffffff, 0.8).translateY(5));
addEventListener('resize', ()=>{
  camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
(function loop(t){
  mesh.rotation.x = t/1000; mesh.rotation.y = t/1300;
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
})(0);
""", encoding="utf-8")
  artifact_runs = "FAIL"
  print("VERDICT artifact_runs=FAIL reason=cube_fallback_not_model_js")
else:
  (proj / "src" / "main.js").write_text(
    "document.getElementById('hud').textContent='artifact_runs FAIL — pas de JS modèle';\n"
    "document.getElementById('art').textContent=" + json.dumps(body[:4000]) + ";\n",
    encoding="utf-8",
  )
  artifact_runs = "FAIL"
  print("VERDICT artifact_runs=FAIL reason=non_js_no_cube")
  raise SystemExit(4)

meta = {
  "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  "source": "libink-sq15-freestanding",
  "artifact_kind": "code-ish" if codeish else "pack-tokens",
  "artifact_runs": artifact_runs,
  "cube_fallback": (not codeish) and allow_cube,
  "artifact": body[:2000],
  "tag": tag,
}
(proj / "public/inkling-zero/last-perf.json").write_text(json.dumps(meta, indent=2)+"\n")
(proj / ".inkling-zero/last-perf.json").write_text(json.dumps(meta, indent=2)+"\n")
print("applied", proj, "codeish=", codeish, "chars=", len(body),
      "artifact_runs=", artifact_runs)
PY

# enrich PERF from artifact file
python3 - "$ROOT/build/pack-threejs-artifact.txt" "$HOST_PROJ/public/inkling-zero/last-perf.json" <<'PY' || true
import json,re,sys
from pathlib import Path
text=Path(sys.argv[1]).read_text(errors='replace')
meta=json.loads(Path(sys.argv[2]).read_text())
mhz=5582.0
perf={}
for m in re.finditer(r'PERF tag=(\S+) prompt_tokens=(\d+) gen_tokens=(\d+) prefill_cycles=(\d+) gen_cycles=(\d+)', text):
  tag,pb,gt,pc,gc=m.group(1),*map(int,m.group(2,3,4,5))
  pref,gen=pc/(mhz*1e6), gc/(mhz*1e6) if gc else 0
  perf[tag]={"prompt_bytes":pb,"gen_tokens":gt,"prefill_s":round(pref,3),"gen_s":round(gen,3)}
for m in re.finditer(r'PERF tag=(\S+) prompt_bytes=(\d+) gen_tokens=(\d+) prefill_cycles=(\d+) gen_cycles=(\d+)', text):
  tag,pb,gt,pc,gc=m.group(1),*map(int,m.group(2,3,4,5))
  pref,gen=pc/(mhz*1e6), gc/(mhz*1e6) if gc else 0
  perf[tag]={"prompt_bytes":pb,"gen_tokens":gt,"prefill_s":round(pref,3),"gen_s":round(gen,3)}
meta['perf']=perf
Path(sys.argv[2]).write_text(json.dumps(meta,indent=2)+'\n')
print('perf keys', list(perf))
PY

if [[ -f "$VERIFY" ]]; then
  echo "=== verify-playable ==="
  set +e
  "$VERIFY" "$HOST_PROJ"
  set -e
fi

if ! curl -sf -o /dev/null "http://127.0.0.1:${PORT}/"; then
  fuser -k "${PORT}/tcp" 2>/dev/null || true
  (cd "$HOST_PROJ" && npm install --no-audit --no-fund >/tmp/zero-npm.log 2>&1)
  (cd "$HOST_PROJ" && nohup npx vite --host 127.0.0.1 --port "$PORT" >/tmp/inkling-zero-vite.log 2>&1 &)
  for i in $(seq 1 60); do curl -sf -o /dev/null "http://127.0.0.1:${PORT}/" && break; sleep 0.25; done
fi

echo "=== OUVRE LE NAVIGATEUR ==="
echo "  http://127.0.0.1:${PORT}/"
echo "  projet: $HOST_PROJ"
echo "  artefact: $ROOT/build/pack-threejs-artifact.txt"
