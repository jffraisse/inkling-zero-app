# Profil `inkling-zero` — bifurcation

Doc bifurcation. **Voie active = freestanding only** (`make gateway-play`) — pas OpenCode / Strata `:8080` comme produit.

Même philosophie que llm.asm / zero-app-os (guest sans OS + artefact live), avec Inkling plus gros et **exécution hôte WebGL** (pas micro-assembleur Ring-0).

## Split

| Côté | Où | Rôle |
| --- | --- | --- |
| Raisonnement | Docker + QEMU Multiboot (`make qemu` / série) | pack SQ-15, decode `libink`, PERF, artefacts texte |
| Exécution | Machine hôte | Fichiers, Vite/Chromium/WebGL, verify, playtest |
| Réf logits | Strata `:8080` (hors produit) | viser top-1 `import` / 2140 — voir [`FORWARD-PARITY.md`](FORWARD-PARITY.md) |

Le shmup VGA freestanding (`make play`, noVNC `:6082`) reste un **smoke hors OS**, pas le rendu cible.

## Activer

```bash
~/Work/configs-5080/apply.sh inkling-zero
opencode   # overlay inkling-zero.jsonc via active-overlay
# nouvelle session — /models → local/strata-inkling
```

## Contrat artefacts

Série guest (émis par `run_decode_prompt`) :

```
---BEGIN ARTIFACT tag=threejs---
… sortie decode …
---END ARTIFACT---
```

Harnais visuel Three.js : `make gateway-play` (pas `make play` / noVNC)

1. Guest Docker/QEMU `--sq15 --smoke` : INKZ + SQ-15 → layer0 + PERF + ARTIFACT  
2. Apply disque hôte → `testThree-shmup2/.inkling-zero/` + miroir `public/inkling-zero/`  
3. `verify-playable.sh` puis **Vite** → canvas WebGL navigateur  
4. HUD coin droit = PERF guest ; jeu = Three.js hôte  
5. Rapport `build/gateway-threejs-last.md`

`make play` (VGA/noVNC) = smoke hors-OS seulement, **hors** profil bifurcation UI.

`PERF` / `DECODE ASCII PASS` = inférence OK, **pas** jouabilité.  
Artefact synth → pas d’overwrite de `src/` ; verify = jambe exécution hôte.

## ≠ autres profils

| Profil | Usage |
| --- | --- |
| `inkling` | Quotidien OC : édition directe workspace |
| `inkling-zero` | Passerelle guest raisonne / hôte exécute |
| `agent` / `iq3` | Qualité outil sans Zero-App |
