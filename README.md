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

## Où on en est (2026-12-06)

**Livrable produit : pas prêt.** Top-1 freestanding ≠ Strata `import` (2140) ; `gateway-prove` après parité host.

| | |
| --- | --- |
| Codec MoE / unembed / embed / Wv·Wq / attn_res / L0≡flint | **fermé** (digit-perfect) |
| Harnais host `ablate_host` | **OK** — @32 FULL ~**10 s** (×60–90) ; OpenMP + MoE fused |
| Parité L5p0 **pos0** vs Strata (post-K/V, HF+spec) | K/V/q ≈ **0.93 / 0.89 / 0.89** — *pas* le faux plafond V_pre≈0.69 |
| `in_q*` lstsq (Wq/Ws @ pack) vs FS `inq` | **0.55–0.61** @pos0 — hors span `{bank,cur}` |
| Dérive multi-pos / L11 pos0 | V_pre et q chutent dès pos1 ; L11 V≈**0.36** |
| Top-1 @135 FULL | 2140≈**18.6**, best encore **220** / 63 |
| `:8080` | **réf logits seulement**, pas le chemin produit |

### Ce qui a changé (avis agent)

1. **Biais de mesure** : `strata_attn_v5/{K,V}` = POST-sconv/POST-rms. Comparer `V_pre` → plafond artificiel ~0.69. Juger **K/V post**.
2. **`static_w` SQ-15 = lag0 current (HF)** ; L0–4 `*.weight` restent tap3=curr. Garder `INK_DYN_SCONV_HF` pour bissect tenseurs (pas lander sur gap 220−2140).
3. Probe Docker **sans** `in_v`/`cur` ; multi-pos via `MINCTX` first-fire (`host/strata_dump_visit5_minctx.sh`).
4. Bug ouvert = **contenu résiduel L0–4** (FS/flint ≠ Strata) : même @pos0, `inq*` Strata n’est pas dans le résiduel FS.

Handoff court : [`docs/HANDOFF-2026-12-06.md`](docs/HANDOFF-2026-12-06.md).  
Journal : [`docs/FORWARD-PARITY.md`](docs/FORWARD-PARITY.md) (tête = point d’étape soir).  
Validate : [`docs/VALIDATE.md`](docs/VALIDATE.md).

Ce repo = **banc de validation** du cœur C `libink` (hôte ↔ guest), pas un moteur d’apps.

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

- [`docs/HANDOFF-2026-12-06.md`](docs/HANDOFF-2026-12-06.md) — **état + suite** (pour relecture externe)  
- [`docs/FORWARD-PARITY.md`](docs/FORWARD-PARITY.md) — journal parité vs Strata  
- [`PROOF.md`](PROOF.md) — claims livrés / ouverts  
- [`TESTS.md`](TESTS.md) — journal des smokes  
- [`docs/VALIDATE.md`](docs/VALIDATE.md) — contrat 3 verdicts  
- [`docs/PROFIL-inkling-zero.md`](docs/PROFIL-inkling-zero.md) — contrat bifurcation  

### Repro parité L5 (host, ~10–40 s)

```bash
# pos0 K/V/q vs Strata visit5 (Docker DUMP_VISIT=5 MINCTX=1)
INK_DYN_SCONV_HF=1 INK_MOE_SF4_DENOM=2688 INK_NO_ATTN_CLAMP=1 \
  INK_DUMP_ATTN_TENSORS=0 INK_DUMP_ATTN_ALL=1 \
  ./build/ablate_host --n=1 --ids=fixtures/refs/prompt_n1.ids

# courbe post-K/V + lstsq in_q*
INK_DYN_SCONV_HF=1 INK_MOE_SF4_DENOM=2688 INK_NO_ATTN_CLAMP=1 \
  INK_DUMP_L5_KV_SERIES=1 \
  ./build/ablate_host --n=32 --ids=fixtures/refs/prompt_n32.ids
.venv/bin/python host/corr_l5_kv_series.py --pos 0,1,2,4,8,16,31
.venv/bin/python host/lstsq_inq_star.py   # besoin dumps /tmp/strata_v5_minctx* + fs_L5_p*
```

**RAM** : ne pas lancer un 2ᵉ `strata-inkling` host tant que Docker Strata tourne ; pack SQ-15 en `fromfile`/`memmap` seulement (règle `memory-budget`).  
