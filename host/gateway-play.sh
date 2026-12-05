#!/usr/bin/env bash
# Freestanding inkling → disque hôte → canvas Three.js (pas OC / pas Strata HTTP).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST_PROJ="${THREE_PROJECT:-$HOME/Work/testThree-shmup-zero}"
PORT="${GATEWAY_PORT:-5174}"
PUB="$HOST_PROJ/public/inkling-zero"
VERIFY="${VERIFY_PLAYABLE:-$HOME/Work/opencode-replay/threejs-shmup/verify-playable.sh}"

pkill -f 'run-qemu.sh --play' 2>/dev/null || true
docker rm -f inkling-zero-qemu inkling-zero-novnc 2>/dev/null || true

echo "=== GATEWAY-PLAY freestanding → $HOST_PROJ ==="
make -C "$ROOT" elf fixture >/dev/null
make -C "$ROOT" fixtures/tokenizer/detok.bin >/dev/null

if [ "${SKIP_GUEST:-0}" != "1" ]; then
  echo "=== 1) guest QEMU SQ-15 smoke ==="
  SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-1200}" "$ROOT/host/run-qemu.sh" --sq15 --smoke || true
else
  echo "=== 1) guest SKIPPED (SKIP_GUEST=1) ==="
fi

echo "=== 2) host decode-pack-tok (BPE + full vocab) ==="
make -C "$ROOT" build/decode_pack_tok >/dev/null
"$ROOT/build/decode_pack_tok" --n="${PACK_N_NEW:-16}" \
  --out="$ROOT/build/pack-threejs-artifact.txt"

echo "=== 3) apply artefact → projet hôte ==="
python3 - "$ROOT/build/pack-threejs-artifact.txt" "$HOST_PROJ" <<'PY'
import re, sys, json, time
from pathlib import Path
art_path, proj = Path(sys.argv[1]), Path(sys.argv[2])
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

if codeish:
  (proj / "src" / "main.js").write_text(body if "import" in body else body + "\n", encoding="utf-8")
else:
  # Skeleton canvas + show guest/host artefact text (generation not yet JS).
  (proj / "src" / "main.js").write_text("""import * as THREE from 'three';
const hud = document.getElementById('hud');
const artEl = document.getElementById('art');
fetch('/inkling-zero/last-artifact.txt', {cache:'no-store'}).then(r=>r.text()).then(t=>{
  artEl.textContent = t.slice(0, 4000);
}).catch(()=>{ artEl.textContent = '(pas d artefact)'; });
fetch('/inkling-zero/last-perf.json', {cache:'no-store'}).then(r=>r.json()).then(j=>{
  const p = (j.perf&& (j.perf['threejs-pack-tok']||j.perf['threejs-pack']))||{};
  hud.textContent = `inkling pack-tok · gen ${p.gen_tokens??'?'} tok · prefill ${p.prefill_s??'?'}s`;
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

meta = {
  "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  "source": "libink-sq15-freestanding",
  "artifact_kind": "code-ish" if codeish else "pack-tokens",
  "artifact": body[:2000],
  "tag": tag,
}
(proj / "public/inkling-zero/last-perf.json").write_text(json.dumps(meta, indent=2)+"\n")
(proj / ".inkling-zero/last-perf.json").write_text(json.dumps(meta, indent=2)+"\n")
print("applied", proj, "codeish=", codeish, "chars=", len(body))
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
