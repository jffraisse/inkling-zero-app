# TESTS — inkling-zero-app

| Date | Commande | Résultat | Note |
| --- | --- | --- | --- |
| 2026-12-01 | scaffold + `vendor/llm.asm` | **PASS** | P0 |
| 2026-12-01 | `make fixture` / `layer-fs` / `decode` | **PASS** | bind + layer0 + ASCII |
| 2026-12-01 | `./host/run-qemu.sh --smoke` | **PASS** | PACK LAYER GUEST |
| 2026-12-01 | `make visits48` | **PASS** | 48 visites + sconv/sink/rel + embed Q8 |
| 2026-12-01 | `make draft` | **PASS** | propose/verify préfixe |
| 2026-12-01 | `./host/run-qemu.sh --sq15 --smoke` | **PASS** | NVDIMM **14 Go** aligné ; `pack_bytes≈14G` |
| 2026-12-01 | `make qemu` + prompt Three.js | **PASS** | `PERF tag=threejs` prompt_bytes=2294 · prefill≈1.48 s (~1555 tok/s synth) · gen≈0.03 s (~1675 tok/s) |
| 2026-12-01 | shmup freestanding VGA | **PASS** | `ink_shmup.c` · smoke `GAME SHMUP PASS` · play `make play` → noVNC `:6082` + `g` |
| 2026-12-01 | profil `inkling-zero` | **DOC** | bifurcation guest/hôte · `configs-5080/profiles/inkling-zero.env` · **RETAINED=no** |
| 2026-12-01 | `inkling-zero` + prompt Three.js | **PASS** | `--sq15 --smoke` · `PERF tag=threejs` 2294 B → 48 tok · prefill≈1.41 s (~1630 tok/s) · gen≈0.029 s (~1662 tok/s) · out synth · `INKZ fixture open FAIL` (decode sans layer0) · log `build/qemu-smoke.log` |
| 2026-12-01 | `make gateway` (bifurcation) | **PASS** | guest markers `BEGIN ARTIFACT` + PERF threejs · hôte `testThree-shmup2` **PASS_MIN** (warn=0) · `build/gateway-threejs-last.md` |
| 2026-12-01 | SQ-15 + sidecar INKZ | **PASS** | dual NVDIMM fixture@`0x100000000` + pack@`0x103a00000` · `INKZ fixture OK n=17` · `PACK LAYER GUEST PASS` · gateway apply → `testThree-shmup2/.inkling-zero/` |
| 2026-12-01 | `make gateway-play` Three.js | **PASS** | guest reason Docker → disque `public/inkling-zero/` → Vite `:5174` canvas (pas noVNC) · HUD PERF guest |
| 2026-12-02 | decode **pack** SQ-15 freestanding | **PASS** | `ink_decode_pack_ex` (embed+forward_48+unembed) · guest `DECODE PACK PASS` · host `make decode-pack` · **pas** Strata/:8080 / OC |
| 2026-12-02 | BPE tok + full vocab unembed | **PASS** | `make tok-export` · `decode-pack-tok` · prompt_ids=694 · gen=4 → `!!##` (detok OK ; qualité limitée sans QKV/KV) · projet hôte `testThree-shmup-zero` + Vite `:5175` |
| 2026-12-02 | Controllers QKV + aq offset-1 + bank `[v12]` | **PASS** | packing msgs HF ; QKV aide MoE ; `INK_CTRL_MLP` **NO-GO** (toxique) |
| 2026-12-02 | MoE SF4 FWHT + denom 4032 | **PASS*** | host `/tmp/ablate2` : probe2140 @1/@8/@32/@135 = 14.1/10.0/15.3/**18.6** ; @32/@135 ≥ `INK_SKIP_MOE` ; top-1 ≠ 2140 |
| 2026-12-02 | Ablation SF4 denom sweep | **DOC** | 2688/4032/4800/5376 — défaut **4032** ; voir `docs/FORWARD-PARITY.md` |
| 2026-12-02 | `INK_SKIP_MOE` + skip sconv/ctrl @1 | **NOTE** | probe2140≈20.4 best=82 — plafond attn hors MoE |
| 2026-12-02 | Prefill compact @135 denom 4032 | **PASS*** | full 18.6 > SKIP_MOE 16.2 > SKIP_SF4 15.4 ; best=`220` |

\* Preuve host bind pack (pas encore re-smoke QEMU guest avec ces défauts).

| 2026-12-05 | `INK_STRICT` + `make validate` | **PASS** | smoke n=1 SKIP_MOE ; `match_ref=PENDING` (strata_top1 vide) · `docs/VALIDATE.md` |
| 2026-12-05 | gateway verdicts / `gateway-prove` | **DOC** | plus de `\|\| true` silencieux ; cube = `artifact_runs=FAIL` |
| 2026-12-05 | `make ablate-modes` | **HARNESS** | hf/lag0/llama/old sur `fixtures/refs` |
| 2026-12-05 | Strata `:8080` n135 top-1 | **PASS** | user-only + `reasoning_effort=none` → `import`=**2140** (ptok=135) · `fixtures/refs/expected.json` |
| 2026-12-05 | `FULL_MOE=1` ablate-modes @1/@8 | **NO-GO land** | old meilleur 2140 ; hf/lag0/llama empirent — garder dyn-sconv **old** ; suite = bissect V |
| 2026-12-05 | Bissect V @135 SKIP stages | **DOC** | V_pre≻V_mid sur L11/L17 (sconv casse) ; V_pre~0.3 → in_v/Wv ; `INK_SKIP_V_RMS` NO-GO @8 |
| 2026-12-05 | in_v ablations + `MIX_RAW_AQ` multi-n | **NO-GO land** | raw_aq ↑@1/@8 ↓@32 ; V_pre L17p2 empiré ; vinorm/qn/ctrl_v false-friends |
| 2026-12-05 | Golden `Wv@in_v` ≡ FS `v_pre` | **PASS** | BF16 `[KV,H]` digit-perfect (`max_abs≈3e-6`) ; Strata `V` = post-rms (L2/tête≈√128) |
| 2026-12-05 | Dig `in_q`/`in_v` dumps + vs Strata | **DOC** | gemv OK ; FULL@135 n’↑ pas q/V_pre vs Strata (L17p2 V_pre 0.21) ; sink≈0.9 vs q≈0.45 ; `host/corr_in_qv.py` |
| 2026-12-05 | Golden `attn_res` mix ≡ flint | **PASS** | bank+cur+aq → mixq/mixv digit-perfect ; RAW/no-offset FAIL ; bank_rev no-op |
| 2026-12-05 | Golden embed→L5 bank + skip L0–4 | **PASS***/**DOC** | bank≡embed digit ; skip prelude n’↑ pas q↔Strata |
| 2026-12-05 | Bissect `q` vs Strata (codec/clip/probe) | **PASS***/**DOC** | Wq BF16+clip digit ; ST dump post-clip ; sink masses≠logits ; plafond0.59 = drift `in_q` (LS in_q*↔FS 0.31) — pas bug Wq |
| 2026-12-05 | Dig `in_q`/`cur` L5 + skip L0–4 | **DOC** | rms(mix)≡inq ; in_q* hors span ≤0.36 ; skip0–4 biaisé (`n_bank=0`) ; id-prelude q=0.578≈base ; suite = L0 SWA |
| 2026-12-05 | Dig L0 / `NO_ATTN_CLAMP` | **DOC** | clamp neutre sur q L5 ; structure local≡flint |
| 2026-12-05 | `SKIP_ATTN_LAYER` 0–4 @135 | **DOC** | **L0 only** ↑q 0.59→**0.74** ; L1–4 skip ≤0.62 — smoke gun attn L0 |
| 2026-12-05 | L0 dump Q8 + `BLOCK_KEEP_RES` | **DOC**/NO-GO | gemv L0 digit-perfect ; keep_res q0.75 mais best=150509 @8 — false-friend ; `INK_DUMP_LOCAL` |
| 2026-12-05 | Golden attn L0 @n=1 + ablations | **PASS***/**DOC** | GQA+gate+sconv digit @1 tok ; multi-tok poison ; L0_KEEP_RES/SKIP_*_L0 NO-GO land |
| 2026-12-05 | Golden L0 multi-pos série @135 | **PASS** | `INK_DUMP_L0_SERIES` ; py séquentiel corr=1 max_abs≲2e-5 — pas bug cache/sconv FS |

Prompt : compact Three.js → `fixtures/tokenizer/prompt_threejs.ids` / `boot/prompt_threejs.h`  
Logs : `build/qemu-smoke.log` (`PERF` guest + `PERF_HOST` host) · ablate host stdout

Preuve : [`PROOF.md`](PROOF.md) · validation [`docs/VALIDATE.md`](docs/VALIDATE.md) · parité [`docs/FORWARD-PARITY.md`](docs/FORWARD-PARITY.md) · spike [`../inkling-abi-spike/`](../inkling-abi-spike/).
