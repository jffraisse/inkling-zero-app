# Preuve — Inkling Zero-App (suite portage)

## Livré

| # | Claim | Preuve |
| --- | ---: | --- |
| 1–6 | Plan Zero-App initial | `TESTS.md` P0–P5 |
| 7 | NVDIMM SQ-15 **14 Go** aligné 2 MiB | `nvdimm/sq15-aligned.strata` ; guest `pack_bytes≈14G` |
| 8 | Page tables 0..20 GiB | `boot/boot.S` |
| 9 | 48 visites + MoE SF4/S3/S4/S5 | `make visits48` — sconv/sink/rel/moe ×48 (~3 s) |
| 10 | Attn extras API | `ink_sconv_step` / `ink_attn_add_rel_bias` / `ink_attn_sink_logit` |
| 11 | Embed Q8_ROW | `ink_embed_token` |
| 12 | Draft propose/verify | `make draft` |
| 13 | Unembed **S6_K** + softcap | `make parity-s6` — déquant == `host/s6_codec.py` ; row0 live pack |
| 14 | Logits rows | `ink_unembed_s6_rows` / `ink_unembed_logits` |
| 15 | Controllers QKV + bank `[v12]` + aq offset-1 | packing HF entrelacé ; MLP ctrl **off** (`INK_CTRL_MLP` toxique) |
| 16 | MoE S*_K : FWHT + `sq_xd` | fold `1/sq_xd` sur down ; gate\|\|up |
| 17 | MoE SF4 : FWHT + swap `up\|\|gate` + denom **4032** | ferme gap SKIP_SF4 ; @32 full ≥ SKIP_MOE (probe2140) |

## Parity Strata (codec)

| Check | Résultat |
| --- | --- |
| `ink_sk_dequant(S6_K)` vs `tools/squant/codecs.py decode_sk` | **PASS** max_abs=0 (row0 unembed SQ-15) |
| `host/s6_codec.py` vs C / codecs.py | **PASS** (~1e-8 / 0) |
| `make visits48` MoE×48 | **PASS** moe=48 |
| Greedy token vs API :8080 | **NO-GO** — pas le chemin produit ; réf logits seulement |

## Parity forward (logits / 1er token)

Détail + tables d’ablation : [`docs/FORWARD-PARITY.md`](docs/FORWARD-PARITY.md).

| Métrique | État (2026-12-02) |
| --- | --- |
| probe2140 full MoE @1 / @8 / @32 / @135 | **14.1 / 10.0 / 15.3 / 18.6** (FWHT-SF4 + denom 4032) |
| @32 / @135 full vs `INK_SKIP_MOE` | **15.3 ≥ 14.0** ; **18.6 ≥ 16.2** (MoE net-positif) |
| Top-1 = Strata **2140** (`import`) | **NO-GO** — @135 best=`220` (score 26.8) vs 2140=18.6 |
| Artefact JS → Vite | scaffold hôte OK ; overwrite `src/` seulement si codeish |

## Partiel / ouvert

| Item | État |
| --- | --- |
| Token parity e2e | Forward + sconv + normes QKV + MoE SF4/S* ; **pas** encore top-1 2140 / JS |
| Decode pack freestanding | causal KV + kv/post sconv ; hôte Vite ; `PACK_PREFILL_MAX` host |
| Tokenizer Inkling | `fixtures/tokenizer/` · `detok.bin` + `prompt_threejs.ids` |
| Post-sconv + QKV norms | **livré** — aide MoE, blesse SKIP_MOE (voir FORWARD-PARITY) |
| MLP controller | câblé ; **désactivé** par défaut |
| Draft DFlash kernels | interface câblée ; pas les poids `dspark_*` |
| Golden SF4 vs Strata float | ouvert (4032 empirique softcap) |

## Prod

**Strata / Maya GPU** = benches. Ce repo = preuve freestanding + bind pack + gateway hôte WebGL.
