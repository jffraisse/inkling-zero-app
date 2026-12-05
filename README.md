# Inkling Zero-App

Un guest **Multiboot freestanding** qui fait tourner le forward d’**Inkling 2 Mini** sur CPU (poids en NVDIMM), puis **bifurque** : le guest raisonne et émet un artefact texte ; l’hôte (Vite / WebGL) l’exécute.

Philosophie héritée de [llm.asm](https://github.com/alesha-pro/llm.asm) / `zero-app-os` — pas d’OS guest, pas de chat API produit. Les benches GPU et le rendu « vrai » restent chez Strata / Maya ; ici on prouve le chemin **CPU + pack + gateway**.

```
┌─────────────────────┐         artefact          ┌──────────────────┐
│  QEMU / KVM guest   │  ── BEGIN ARTIFACT ──►    │  Hôte Vite/WebGL │
│  libink + SQ-15     │                           │  Three.js shmup  │
│  (raisonne)         │                           │  (exécute)       │
└─────────────────────┘                           └──────────────────┘
```

## Où on en est

| | |
| --- | --- |
| Codec MoE / unembed / 48 visites | **fermé** (SF4 FWHT + denom 4032, etc.) |
| Banc de validation (3 verdicts) | **en place** — [`docs/VALIDATE.md`](docs/VALIDATE.md) |
| Gateway guest → Vite | smoke `make gateway-play` ; preuve stricte `make gateway-prove` |
| Top-1 freestanding = Strata `import` (2140) | **ouvert** — meilleur score @135 ≈ 18.6, argmax encore ≠ 2140 |
| `:8080` | **réf logits seulement**, pas le chemin produit |

Ce repo = **banc de validation** du cœur C `libink` (hôte ↔ guest), pas un moteur d’apps.  
Détail parité : [`docs/FORWARD-PARITY.md`](docs/FORWARD-PARITY.md).

## Démarrer

Prérequis : GCC, QEMU/KVM, Python 3. Fixture légère d’abord ; SQ-15 (~14 Go aligné) pour le forward réel.

```bash
cd ~/Work/inkling-zero-app

make fixture      # nvdimm/inkling-fixture.bin (STRATA + INKZ layer0)
make layer-fs     # bind host == spike
make decode       # 48 visites → ASCII
make elf          # os/inkling-zero.elf
make qemu         # smoke série (+ shmup bot)
```

### Gateway Three.js (le test qui compte)

```bash
make gateway-play   # guest prompt → verify hôte → Vite
# SKIP_GUEST=1 pour rejouer seulement la jambe hôte
```

Canvas cible : `~/Work/testThree-shmup-zero` (pas `shmup2`).  
`make play` / noVNC = **smoke VGA texte** (`ink_shmup.c`) — même brief jeu, **pas** le rendu WebGL.

### Interactif

```bash
./host/run-qemu.sh              # série : l / d / t / g / prompt / q
./host/run-qemu.sh --sq15       # poids live SQ-15
./host/run-qemu.sh --play       # mode jeu
```

Profil OpenCode bifurcation (guest raisonne / hôte WebGL) :  
`~/Work/configs-5080/apply.sh inkling-zero` — voir [`docs/PROFIL-inkling-zero.md`](docs/PROFIL-inkling-zero.md).

## Layout

| Chemin | Rôle |
| --- | --- |
| `boot/` | Multiboot, console, `kernel_main` |
| `libink/` | Forward freestanding (attn, MoE, unembed, decode) |
| `include/` | ABI publique |
| `host/` | QEMU, packing fixture, gateway Vite |
| `tests/` | Harnais host (layer, visits, parity S6…) |
| `fixtures/tokenizer/` | BPE Inkling + prompt Three.js |
| `nvdimm/` | Fixture locale / SQ-15 (**non versionné** — trop gros) |
| `vendor/llm.asm/` | Référence lecture seule (pattern zero-app) |

Kernels / bind pack : sibling [`inkling-abi-spike`](../inkling-abi-spike/) (`ink_pack_bind`, SF4, Q8_ROW…).

## Validation

```bash
make validate              # smoke n=1 + INK_STRICT (SKIP_MOE) — decode_ok
VALIDATE_MODE=full make validate   # n1/n8/n32 full MoE (lent)
make ablate-modes          # hf / lag0 / llama vs old @1/@8
FULL_MOE=1 make ablate-modes
make gateway-prove         # guest obligatoire, pas de cube
```

Refs : `fixtures/refs/` — remplir `strata_top1` dans `expected.json` pour `match_ref`.

## Commandes utiles

| Cible | Effet |
| --- | --- |
| `make visits48` | sconv / sink / rel / MoE ×48 |
| `make parity-s6` | déquant S6_K == `host/s6_codec.py` |
| `make tok-export` | tokenizer → `detok.bin` + ids prompt |
| `make decode-pack-tok` | decode pack + BPE |
| `make gateway` | artefact guest + verify hôte (sans play) |
| `make draft` | propose / verify préfixe |

## Docs

- [`PROOF.md`](PROOF.md) — claims livrés / ouverts  
- [`TESTS.md`](TESTS.md) — journal des smokes  
- [`docs/VALIDATE.md`](docs/VALIDATE.md) — contrat 3 verdicts  
- [`docs/FORWARD-PARITY.md`](docs/FORWARD-PARITY.md) — parité vs Strata  
- [`docs/PROFIL-inkling-zero.md`](docs/PROFIL-inkling-zero.md) — contrat bifurcation  
