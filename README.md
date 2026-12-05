# Inkling Zero-App

Archi **sans OS guest** (pattern [llm.asm](https://github.com/alesha-pro/llm.asm) / `zero-app-os-demo`) pour **Inkling 2 Mini** :

- Multiboot ELF freestanding (C + stub GAS)
- Poids en **NVDIMM** (`memory-backend-file`)
- Kernels depuis [`inkling-abi-spike`](../inkling-abi-spike/) (`ink_pack_bind`, SF4, Q8_ROW…)
- **Bifurcation** : guest raisonne → artefact texte ; hôte Vite/WebGL exécute (`make gateway-play`)

**Prod / benches GPU** = Strata / Maya. Ici = preuve guest CPU.  
**Pas** une API chat produit (`:8080` = réf logits seulement).

Parité forward / MoE SF4 : [`docs/FORWARD-PARITY.md`](docs/FORWARD-PARITY.md) (probe2140, défauts FWHT + denom 4032).

## Build

```bash
cd ~/Work/inkling-zero-app
make fixture      # nvdimm/inkling-fixture.bin (STRATA + INKZ layer0)
make layer-fs     # host bind == make layer spike
make decode       # 48 visites → ASCII
make elf          # os/inkling-zero.elf
make qemu         # smoke QEMU/KVM serial (+ shmup bot)
make play           # smoke VGA only (noVNC) — pas le test Three.js
make gateway        # guest prompt Three.js + verify hôte
make gateway-play   # **test Three.js** : guest/host pack-tok → testThree-shmup-zero → Vite
make tok-export     # tokenizer Inkling → detok.bin + prompt ids
make decode-pack-tok
```

Projet canvas neuf : `~/Work/testThree-shmup-zero` (pas `shmup2`). `SKIP_GUEST=1` pour skip QEMU.


Interactif série : `./host/run-qemu.sh` puis `l`/`d`/`t`/`g` (jeu) / prompt / `q`.

SQ-15 live : `./host/run-qemu.sh --sq15` · jeu : `./host/run-qemu.sh --play`.

> Three.js ne tourne pas sans navigateur : le shmup freestanding est **VGA texte** (`ink_shmup.c`), même brief (armes / score / vies).

Profil OpenCode **bifurcation** (guest raisonne / hôte WebGL) :  
`~/Work/configs-5080/apply.sh inkling-zero` — détail [`docs/PROFIL-inkling-zero.md`](docs/PROFIL-inkling-zero.md).

## Layout

| Chemin | Rôle |
| --- | --- |
| `boot/` | Multiboot + console + `kernel_main` |
| `libink/` | ABI freestanding |
| `vendor/llm.asm/` | référence lecture seule |
| `nvdimm/` | image fixture (ou SQ-15) |
| `host/run-qemu.sh` | lanceur KVM |

Docs : [`TESTS.md`](TESTS.md) · [`PROOF.md`](PROOF.md) · [`docs/FORWARD-PARITY.md`](docs/FORWARD-PARITY.md) · [`docs/PROFIL-inkling-zero.md`](docs/PROFIL-inkling-zero.md) · index [`../CHANTIERS.md`](../CHANTIERS.md).
