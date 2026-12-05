# Forward parity — freestanding vs Strata

Cible produit : **même prompt compact (~135 toks)** → top-1 freestanding ≈ Strata **`import` (id 2140)**, puis artefact JS → hôte Vite (`testThree-shmup-zero`).  
`:8080` / OpenCode = **référence logits seulement**, pas le chemin produit.

Harness host (rapide) : `/tmp/ablate2` lié à `nvdimm/sq15-aligned.strata` + `fixtures/tokenizer/prompt_threejs.ids`  
(guest QEMU = même `libink/`, plus lent).  
Par défaut : probes seuls (2140/220/82/63/24529) — pas de scan vocab. `INK_DUMP_TOP=1` pour top-32 complet (lent).  
Full MoE @32 ≈ 10 min/run ; `INK_SKIP_MOE=1` @32 ≈ 20 s pour isoler attn.  
Par défaut : probes seuls (2140/220/82/63/24529) — pas de scan vocab. `INK_DUMP_TOP=1` pour top-32 complet (lent).  
Full MoE @32 ≈ 10 min/run ; `INK_SKIP_MOE=1` @32 ≈ 20 s pour isoler attn.

## Défauts MoE (2026-12-02)

| Réglage | Valeur | Note |
| --- | --- | --- |
| SF4 activations | **FWHT64** (`s_xform=2`) | comme S*_K ; `INK_MOE_NO_SF4_FWHT` pour off |
| SF4 `up\|\|gate` | half-swap → `gate\|\|up` | `INK_MOE_NO_SF4_SWAP` casse (24529) |
| SF4 scale | header `denom=2688` → **4032** effectif | softcap-situ ; override `INK_MOE_SF4_DENOM` |
| S*_K | FWHT + fold `1/sq_xd` sur down | `INK_MOE_NO_SQ_XD` / `INK_MOE_NO_SK_FWHT` |
| situ caps | gate **4** / up **25** | `mlp_gate_softcap` / `mlp_up_softcap` SQ-15 |
| Controllers QKV | **on** (bank `[v12]`, aq offset-1, msgs entrelacés) | |
| Controller MLP | **off** | `INK_CTRL_MLP` toxique (@8 probe2140≈−2.7) |
| sconv | **on** (aide MoE ; blesse SKIP_MOE) | |
| Attn residual clamp ±50 | **on** | pas dans HF/quartz ; `INK_NO_ATTN_CLAMP` ↑@8 (10→13) mais ↓@32 (15→10) |

## probe2140 (logit id `import`) — table de marche

Prompt compact Three.js ; `best` = argmax logits après prefill `n` toks.

| Config | n=1 | n=8 | n=32 | n=135 |
| --- | ---: | ---: | ---: | ---: |
| Full MoE (défaut : FWHT-SF4 + denom 4032, clamp±50) | **14.1** | **10.0** | **15.3** | **18.56** |
| Full + denom 2688 (hdr brut) + FWHT | 12.4 | 8.3 | 7.8 | ~13.5‡ |
| Full + denom 5376 + FWHT | 14.2 | 11.1 | 3.2 | — |
| Full + denom 4800 + FWHT | 15.7 | 11.5 | 7.0 | — |
| `INK_MOE_SKIP_SF4` | 14.9 | 9.8 | 2.3 | 15.4 |
| `INK_SKIP_MOE` | 15.2 | 12.5 | 14.0 | 16.2 |
| Ancien (pre-FWHT-SF4, denom 2688) | ~7.9 | 0.3 | — | ~11 |

‡ FWHT-SF4 + denom 5376 @135 ≈13.5 (avant land 4032).  
@32 et **@135 full 4032 ≥ SKIP_MOE** (15.3 > 14.0 ; **18.6 > 16.2**) — MoE net-positif sur le prompt cible.

Top-1 freestanding reste en général **220** (espace) / parfois **63**, **pas 2140**.

## Sweep denom SF4 (pourquoi 4032)

`scale = amax / denom` entre dans **situ** (softcaps non linéaires) → denom ≠ simple gain de route.

| denom | n=1 | n=8 | n=32 | Verdict |
| ---: | ---: | ---: | ---: | --- |
| 2688 (hdr) | 12.4 | 8.3 | 7.8 | trop « chaud » court ; OK moyen @32 |
| **4032** | 14.1 | 10.0 | **15.3** | **défaut** — stable multi-n |
| 4800 | **15.7** | **11.5** | 7.0 | meilleur court ; casse @32 |
| 5376 | 14.2 | 11.1 | 3.2 | bon @8 ; mauvais @32 |

## Ablations SF4 / S*_K (résumé)

| Essai | Effet |
| --- | --- |
| `INK_MOE_NO_SF4_SWAP` | revive 24529 — swap requis |
| `INK_SF4_NIBBLE_HILO` / `SF4_INTERLEAVE` / transpose | empirent |
| `INK_MOE_MID_FWHT` (had_d) | empire |
| `INK_MOE_SF4_W` (scale route) | ≠ denom (après situ) ; 0.5/1.5 empirent @1 |
| SF4_ONLY | faible (~5–6) même avec FWHT |
| S*_K sans `sq_xd` | catastrophe |
| S*_K sans FWHT / avec swap | léger mal |
| S*_K swiglu vs situ | ≈ neutre @1 |

## Plafond hors MoE (attn)

`INK_SKIP_MOE=1 INK_SKIP_CTRL=1 INK_SKIP_SCONV=1` @1 → probe2140≈**20.4**, best=**82** (plus 220).  
@8 ceiling → probe2140≈**20.9** ; **ceiling+`INK_SKIP_OUTQ`** → **22.0** (meilleur plafond vu).  
→ sconv / ctrl aident le MoE mais **plafonnent** le chemin sans experts. Sink/rel restent nécessaires. OUTQ (mix final) est net-négatif sur le plafond.

## Top-1 attack (post-MoE 4032)

Gains @8 souvent **inversés @32** — ne pas lander sans multi-n.

| Config | n=8 | n=32 | Note |
| --- | ---: | ---: | --- |
| Full (défaut, clamp ±50) | 10.0 | **15.3** | best 220→63 |
| `INK_NO_ATTN_CLAMP` | **13.3** | 10.0 | ↑court ↓long |
| `INK_SKIP_OUTQ` | 11.8 | 15.0 | neutre/↓ @32 |
| `INK_SKIP_KV_SCONV` | 11.8 | 14.6 | ↑@8 ↓@32 |
| `INK_CTRL_MSG_OUT` | 12.4 | 12.1 | ↑@8 ↓@32 |
| `INK_SKIP_CTRL` / `ONE_PASS` | −1.5 | — | QKV **requis** @8 |
| `INK_DYN_SCONV_HF=1` | 6.4 | — | layout HF pire sur ce pack |
| `INK_DYN_SCONV_LLAMA=1` | 6.0 | — | static ggml + dyn tap-major lag0 ; pire |
| `INK_DYN_SCONV_HYBRID=1` | 10.2 | 14.8 | ≈@8 ; ↓@32 vs old |
| `INK_MIX_RAW=1` (all mixes) | **14.1** | 12.2 | ↑@8 ↓@1/@32 |
| `INK_MIX_RAW_AQ=1` | **13.1** | 7.9 | ↑@1/@8 ↓@32 — ne pas lander |
| `INK_MIX_RAW_MLP=1` | −2.0 | — | toxique |
| `INK_CTRL_SWAP_QM=1` | 10.8 | 14.4 | ↑@8 ↓@32 |
| `INK_SCONV_MODE=3` | 11.3 | 6.0 | ↑@8 ↓@32 |
| `INK_SCONV_REVERSE` / `TRANSPOSE` | ≪0 | — | taps défaut OK (ggml tap3=curr) |
| `INK_REL_TRANSPOSE=1` | 0.2 | — | layout rel OK (pas transpose) |
| `INK_CTRL_JOINT_NORM` | 12.5 | 14.9 | ↑@8 ↓@32 ; HF/llama = normes **séparées** (défaut OK) |
| ceiling+SKIP_OUTQ | **22.0** | **18.6** | plafond ; best encore 220/63 |

Écart plafond→top-1 : ~7–11 pts softcap. Hors MoE/sconv/ctrl.  
Ref Strata `:8080` confirme toujours `import…` sur ce prompt (logprobs API non exposés par le moteur).

## Env utiles (ablate host)

```bash
# baselines
INK_SKIP_MOE=1 /tmp/ablate2 8
INK_MOE_SKIP_SF4=1 /tmp/ablate2 8

# SF4 scale / FWHT
INK_MOE_SF4_DENOM=2688 /tmp/ablate2 32   # hdr brut
INK_MOE_NO_SF4_FWHT=1 /tmp/ablate2 8

# stats routing SF4 vs S*_K
INK_MOE_SF4_STATS=1 /tmp/ablate2 1

# controllers / top-1
INK_CTRL_MLP=1           # ne pas activer (toxique)
INK_SKIP_CTRL=1
INK_SKIP_SCONV=1
INK_SKIP_OUTQ=1
INK_SKIP_KV_SCONV=1
INK_CTRL_MSG_OUT=1
INK_DYN_SCONV_HF=1       # ablation layout dyn HF (regresse @8)
INK_NO_ATTN_CLAMP=1      # ↑@8 ↓@32 — ne pas lander
INK_SINK_SCALE=1.5       # ↑2140 SKIP_MOE @8/@32 ; full MoE @8 préfère 0.5 — multi-n avant land
INK_DUMP_SINK_MASS=<pos> # stderr: masse softmax sink / couche à ce pos (~0.29 mean @8)
```

Liste complète : `rg 'getenv\("INK_' libink`.

## Architecture (rappel)

```
Hôte (disque SQ-15, Vite/WebGL)
  │ volumes NVDIMM + ELF
  ▼
Docker/QEMU → guest Multiboot (libink forward)
  │ ARTIFACT / tokens série
  ▼
Hôte applique → testThree-shmup-zero
```

Détail bifurcation : [`PROFIL-inkling-zero.md`](PROFIL-inkling-zero.md).

## Gold mid-prompt (@55, id 149920 = ` from`)

Full MoE ~16 min/run. Best reste **220** (`Ġ`) partout.

| Config | probe2140 | probe_gold | best | Note |
| --- | ---: | ---: | ---: | --- |
| base (full) | 17.84 | 19.22 | 220 (27.18) | miss gold |
| `INK_SKIP_SINK` | 16.73 | 18.80 | 220 | sink utile |
| `INK_SKIP_REL` | 9.39 | 19.75 | 220 | 2140 s’effondre |
| `INK_SKIP_MOE` | **20.92** | **21.65** | 220 | MoE blesse @55 |
| skip_moe+sink | 18.97 | 21.51 | 220 | |
| `INK_NO_ATTN_CLAMP` | 16.80 | 21.60 | 220 | ↑gold ↓2140 |

@32 gold=63 `` ` `` : full **HIT**. @55 : miss (espace gagne ~8 pts sur gold).

## Produit @135 (2026-12-03, ~57.5 min)

`ablate2 135 2140` → probe2140=**18.56** best=**220** (26.83) gap≈**8.3**. Confirme table.

SKIP_MOE n-sweep (gap 220−2140) : min≈**4.7 @80** ; @135 SKIP=**7.3** (2140=16.2) ; full MoE ↑2140 (+2.4) mais ↑220 davantage → gap ranking inchangé. Derniers toks = `end_message` + `message_model` + `content_text`.

SKIP_MOE n-sweep (gap 220−2140) : min≈**4.7 @80** ; @135 SKIP=**7.3** (2140=16.2) ; full MoE ↑2140 (+2.4) mais ↑220 davantage → gap ranking inchangé. Derniers toks = `end_message` + `message_model` + `content_text`.

## Sink / mix (ne pas lander)

| Essai | @8 full | @32 full | Note |
| --- | ---: | ---: | --- |
| `INK_SINK_SCALE=0.5` | 12.3↑ | **9.9↓** | false-friend |
| `INK_SINK_SCALE=1.5` | — | 15.6≈ / perd gold | false-friend |
| masse sink mean @8 | ~0.29 | — | utile (skip_sink↓) |
| `INK_MIX_BANK_REV` | ≡base | — | order-invariant (attn depth) |
| `INK_MIX_RAW_OUTQ` | — | 15.47≈ | neutre/+faible |
| `INK_NO_SOFTCAP` | gap↑ | — | softcap aide un peu |

Cosine hidden↔embed @8 SKIP : 220=0.24 ≫ 2140=0.09 (prior ponctuation dans le résiduel). @32 ceiling encore best=63 malgré cos≈0 → géométrie **unembed** domine le top-1.

Ceiling @135 (`SKIP_MOE+CTRL+SCONV`) : 2140=**22.47** best=220 (29.82) gap≈7.3 — même hors MoE le top-1 ne bascule pas. `+SKIP_OUTQ` → 22.60 (neutre).  
Ceiling @32 top vocab : `` ` `` / `.` / `-` / `Ġ` / `/` / `:` … — **2140 absent du top-19** (prior ponctuation pur).

Isolation @135 (SKIP_MOE ≈1–2 min ; full skip_ctrl ≈59 min) :

| Config | 2140 | best | gap |
| --- | ---: | ---: | ---: |
| full (base) | 18.56 | 220 (26.83) | 8.27 |
| `SKIP_MOE` | 16.16 | 220 (23.48) | 7.32 |
| `SKIP_MOE+SKIP_CTRL` | **21.84** | 220 (26.64) | **4.80** |
| `SKIP_MOE+SKIP_SCONV` | 22.16 | 220 (29.58) | 7.42 |
| ceiling | 22.47 | 220 (29.82) | 7.35 |
| `SKIP_CTRL` (MoE on) | 18.23 | **63** (25.38) | 7.15 |

Ctrl aide le chemin MoE (skip_ctrl ↓2140) ; sans MoE, ctrl/sconv plafonnent fort. Softcap monotone → n’explique pas le top-1.

`INK_CTRL_ONLY` @32 : q/k/v seuls empirent ; skip_ctrl → 2140=6.1. Les 3 gates ensemble sont requis.  
`INK_CTRL_SCALE` @8 : 1.5 ↑2140 (10.0→11.0) ; 0.5/0.25 ↓. @32 : **toute** scale≠1 ↓ (1.25→9.9, 1.5→13.2) — false-friend. Strata `:8080` (135 toks) confirme `import…`.

Sconv split @32 full : `SKIP_POST_SCONV` / `SKIP_ATTN_SCONV` catastrophiques ; `SKIP_KV_SCONV` léger ↓ (15.3→14.6).  
Probes `Ġimport`(150195) ≈ `import`(2140) @135 SKIP — pas un problème d’espace leading.  
`INK_SKIP_FINAL_NORM` détruit les logits (@8/@32). Hparams manifest OK : `rms_norm_eps=1e-6`, softcap 30, qk/rel clips, situ 4/25, loop 3×[6,18), SWA 1024.

## Layer probe (étape A) — `INK_PROBE_LAYER=<pos>`

SKIP_MOE @32 pos=31 : **gap 220−2140 > 0 sur les 48 visites** (jamais d’inversion).  
Min gap≈**5.0** à L12 pass1 ; redémarages pass (L06 p1/p2) **rouvrent** le gap (~17). OUTQ @32 : best→63 (gold HIT), gap 2140 reste ~13.5.

SKIP_MOE @80 pos=79 : fin loop **L17 p2 gap≈0.36** (2140≈11.7 ≈ 220≈12.1) → **presque**.  
Coda : L18 (block start) collapse logits ; L19–21 **ré-amplifient 220** (gap→12) ; L22–23 remontent 2140→19 mais gap final≈4.7.  
`INK_SKIP_CODA` : ↓2140 absolu (coda utile) mais ne flip pas.  
→ **B ciblé = coda L18–21 / hand-off post-loop**, pas une couche prelude.

`INK_CODA_KEEP_RES` (add au block-start L18+) : aide SKIP_MOE @80 (gap 4.7→2.1) mais **toxique full MoE** (@8 10→2.4 ; @80 18→7.2) + casse gold @32 — **ne pas lander**.

Full MoE @32 layer probe L18 : attn 2140=4.3 → **post-MoE 0.6** (MoE L18 ↓2140) ; mix mlp w3(L17)≈0.28 w4(cur)≈0.39 — bank pas ignoré.  
`INK_SKIP_MOE_CODA` : ↓2140 @8/@32/@80 — coda MoE net-nécessaire malgré blessure locale L18.  
→ B : pas skip coda ; viser **qualité du signal L17 entrant** + mix/aq coda, ou golden unembed (D).

## Golden unembed (étape D)

`make parity-s6` **PASS** (fixture + live row0 vs Python).  
Rows 220/2140/63/82 : C dequant ≡ Python (L2 match).  
Hidden SKIP_MOE @1/@32 → `ink_unembed_logits` ≡ Python `dot(norm(x), W_row)` + softcap approx (**digit-perfect**).  
Softcap approx vs `tanh` (`INK_SOFTCAP_TANH`) : @32 SKIP 2140 14.04→13.93, ranking inchangé.  
→ **unembed/S6/final-norm/softcap hors cause** du top-1 220 vs 2140 ; bug = résiduel forward.

## Résiduel / coda (post-D)

Strata relancé avec probe (moteur **0.1.73**) :  
`STRATA_INK_ATTN_PROBE=/data/state/ink_attn_probe.log` · `DUMP_VISIT` · `NO_GRAPH=1`.  
Chat `reasoning_effort=none` → **135 toks** / `import`.  
Numérotation probe : `visit` = **slot full-attn** (5,11,17,23 + loop 29,35,41,47) — **pas** L18 SWA.  
`visit 47` = L17 pass2. Raw dump = 1er hit (souvent selfcheck nc=25) ; le **log** couvre le prompt.  

| Ref @135 last tok | sink_mean L17p2 | note |
| --- | ---: | --- |
| Strata probe visit47 qp=134 | **0.280** | masses JSON `probe.log` (pas le dump `mass64.f32` selfcheck nc=25) |
| FS `SKIP_MOE` L17p2 | **0.155** | corr/tête vs Strata ≈ **0.00** (confirmé 2026-12-05) |
| FS L17p2 logits | 2140>220 (**gap −2.86**) | coda → best 220 |
| `SINK_SCALE` 1.5/2 | mass↑ 0.24/0.39 | **casse** gap L17 (−2.9→+6/+11) |
| `SINK_TRANSPOSE` / `SINK_SUB` | @8 SUB≈9.82 (base 10.0) | layout sink rows OK ; SUB≠gain |
| `CODA_MATCH_NORM` @135 SKIP | — | L18–21 : 2140>220/63 ; **L22→63** ; OUTQ best **63** |
| `CODA_KEEP_RES` @135 SKIP | — | gap final 7.3→**2.2** (best 220) |
| MN + skip L22/23 / `SKIP_ATTN`22 | 135 SKIP | ↓ | 82 / 24529 — pas de sauvetage |
| `MATCH_NORM` + full MoE | **80** | 11.6 | **best 220** — MoE **détruit** le flip |
| `CODA_MATCH_POST` | 8/32 full | ↓2140 | false-friend (≠ quartz) |
| `MOE_SCALE` L18 | 80 full | 18.06→**18.41** (0.5) / 18.35 (0.75) / 18.29 (0.25) | léger ↑2140 ; best **toujours 220** |
| `MOE_SCALE` L18=0.5 | 8 / 32 | 10.39↑ / 14.4↓ | pas multi-n stable |
| `CODA_MATCH_POST` | 80 full | 11.96 | ≡ toxic comme MN+MoE |
| `SK_SWIGLU` | 8 / **32** | 11.26↑ / **13.24↓** (base 15.27) | **false-friend** ; ne pas lander |
| `SITU_GATE_CAP=2` | 8 / **32** / 80 | 12.52↑ / **12.26↓** / 18.97↑ | **false-friend** multi-n |
| skip MoE L18/19/22/23 | 80 full | 18.13 / **18.48** / 18.41 / 17.81 | L19 meilleur léger ; best 220 |
| `SKIP_MOE_CODA` | 80 full | 18.26 | 220↑ davantage → ranking pire |
| `MID_FWHT` / `NO_SF4_FWHT` | 8 | 8.95↓ / 6.91↓ | non |
| `NO_SK_FWHT` | 8 / **32** / **80** | 13.59↑ / **7.24↓** / **14.99↓** | **false-friend** ; FWHT S*_K requis |
| `SK_SWAP` / `NO_SQ_XD` | 8 full | 7.82 / **−9.05** | swap↓ ; sq_xd **obligatoire** |
| `MOE_SCALE` L18 + SK_SWIGLU | 32 | 12.99↓ | combo pire |

Host : `INK_SKIP_MOE_*` · `INK_SKIP_LAYER(S)` · `INK_SKIP_ATTN_LAYER` · `INK_CODA_MATCH_NORM`/`POST`.

| Essai | n | 2140 | best/gap | Note |
| --- | ---: | ---: | --- | --- |
| softcap `TANH` | 32 SKIP | 13.93 | ranking≡ | hors cause |
| `SKIP_MOE_LAYER=18` | 32 full | 13.74↓ | ↓ | MoE L18 nécessaire |
| `SKIP_LAYER=18` | 80 SKIP | gap **2.45** | base 4.71 | |
| `CODA_KEEP_RES` | 80 SKIP | gap **2.09** | toxique full | |
| **`CODA_MATCH_NORM`** | **80 SKIP** | **14.56** | **best=2140** (gap −0.76) | **1er flip top-1** |
| `CODA_MATCH_NORM` | 80 full | 11.6 | best **220** | MoE annule |
| `CODA_MATCH_NORM` | 32 SKIP/full | 11.6 / 9.6 | best 220 | false-friend hors @80 |
| `CODA_MATCH_NORM` | 8 full | 5.3↓ | ↓ | |

Probe @80 SKIP L17p2→L18 attn : gap 0.36→**−6.47** (2140 gagne) mais **l2 2.2e4→217** (×100).  
`MATCH_NORM` conserve le flip sous SKIP ; **incompatible MoE** (quartz : `ffn_inp=attn` puis `+moe`, pas rescale pré-MoE).  
@135 SKIP+MN : L22 promeut **63** (pas de récup L23/OUTQ, contrairement @80).  
Sink L17p2 heads FS↔Strata corr≈**0** ; `SINK_SCALE` pour matcher la mean **casse** le lead L17.  
→ Ne pas lander `MATCH_NORM`/`POST`. Wipe block-start = quartz.  
Piste produit : **qualité MoE coda (L18+)** + géométrie sink L17.

## Golden MoE (2026-12-05) — expert path **fermé**

| Étape | Résultat |
| --- | --- |
| Dequant S3/SF4 fixture ↔ Strata `codecs.py` | **digit-perfect** (`max_abs=0`) |
| situ + FWHT64 (S3 fixture) C↔Python | **PASS** (rel≈1.7e-5) |
| Router L18 gate.weight/bias ↔ flint sigmoid+bias+norm×8 | **PASS** (ids+weights) |
| Live pack L18 e29 S3_K dequant+sq_xd+situ ↔ Strata | **PASS** (`max_abs=0` / situ 2.7e-8) |
| Live pack L18 e110 SF4 (swap+FWHT+situ) | **PASS** (situ 1.6e-8) |

→ Bug top-1 **en aval des poids expert** : `xn` (mix/attn/bank) ou géométrie sink/attn ; pas le kernel situ/dequant/router.

L18 @8 : mix SF4/S*_K ≈3/5 ; L20–23 **100% S*_K** (chemin golden).

## Probe Strata visit ↔ FS (2026-12-05) — mapping corrigé

`MINCTX=100` → raw dump au **qp=134**. Cross-corr Q/sink sur 8 slots :

| visit | FS match | Q corr | sink corr |
| ---: | --- | ---: | ---: |
| 5 | L5p0 | 0.59 | 0.97 |
| 11 | L11p0 | 0.64 | 0.93 |
| 17 | L17p0 | 0.56 | 0.92 |
| 23 | L11p1 | 0.58 | 0.92 |
| 29 | L17p1 | 0.52 | 0.92 |
| 35 | L11p2 | 0.61 | 0.93 |
| 41 | L17p2 | 0.46 | 0.86 |
| **47** | **L23p0** | **0.61** | **0.91** |

**visit 47 = L23 coda**, pas L17p2 (ancienne hyp. fausse → faux « Q corr≈0 »).

K/V/Y courant @135 SKIP (matched) :

| slot | K corr | V corr | Y/`attn_out` |
| --- | ---: | ---: | ---: |
| L5p0 | 0.51 | 0.36 | 0.20 |
| L17p2 (v41) | 0.26 | 0.19 | 0.17 |
| L23p0 (v47) | 0.36 | 0.31 | 0.40 |

Q/sink restent utilisables ; **K/V puis Y dérivent** (V pire).  
`Wq`/`W_sink @ in_q` ≡ FS digit-perfect. Piste : **KV sconv / V rms / in_k,in_v (aq)** — pas sink_proj.

Ablations @135 SKIP (corr tensors / ranking) :

| Essai | Effet corr | Produit |
| --- | --- | --- |
| `INK_SKIP_KV_SCONV` | Y L17↑ un peu | 2140 16.2→16.5 ; **220↑ davantage** (gap pire) |
| `INK_AQ3_SHARE` | V L23→−0.01 | toxique (best 24529) |
| `INK_AQ3_PERM=021` (swap K/V) | — | @8 SKIP ↑2140 ; **@32 ↓** — false-friend |

→ Garder mixes Q/K/V séparés + KV sconv on. Prochain : **layout `kv_sconv_dynamic` / V rms** vs quartz.

Dyn sconv modes @135 SKIP (corr vs Strata + ranking) :

| mode | K/V/Y L17p2 | 2140 | gap 220−2140 |
| --- | ---: | ---: | ---: |
| **old** (défaut) | 0.26 / 0.19 / 0.17 | 16.2 | 7.3 |
| **hf** (lag0=curr, dyn head-major ≈ quartz) | **0.46 / 0.25 / 0.25** | **20.4** | 8.2 |
| hybrid | 0.46 / 0.26 / 0.25 | 19.0 | 9.8 |
| llama | 0.25 / 0.17 / 0.17 | 19.6 | **6.2** |
| lag0 | 0.24 / 0.15 / 0.16 | 17.1 | **4.7** |

`hf` aligne le mieux K/V/Y et monte 2140, mais 220 monte plus (gap pire). `lag0`/`llama` réduisent le gap sans flip. **Ne pas lander `hf` sans multi-n full MoE.**

## FULL_MOE multi-n sur refs (2026-12-05) — **pas de land**

`FULL_MOE=1 NS='1 8' make ablate-modes` (`INK_STRICT`, probes) :

| mode | n | best | 2140 | gap 220−2140 |
| --- | ---: | ---: | ---: | ---: |
| **old** | 1 | 220 | **14.13** | 14.2 |
| **old** | 8 | 220 | **10.04** | 15.5 |
| hf | 1 | 220 | 12.91 | 14.7 |
| hf | 8 | 220 | 6.45 | **20.5** (pire) |
| lag0 | 1 | 220 | 13.51 | 13.5 |
| lag0 | 8 | **82** | 1.46 | 13.5 (2140 effondré) |
| llama | 1 | 220 | 11.78 | 15.1 |
| llama | 8 | 220 | 6.02 | 14.3 |

→ Garder défaut **old**. Enchaîner bissect **V** (entrée proj → sortie → sconv → rms), pas un autre mode dyn-sconv.

Réf Strata n135 : chat user-only + `reasoning_effort=none` → top-1 **2140** (`fixtures/refs/expected.json`).

## Bissect V @135 SKIP (2026-12-05)

Dumps FS `INK_DUMP_ATTN_ALL` @ pos=134 : `v_pre` (post-`Wv`) → `v_mids` (post KV-sconv) → `v` (post `value_rms`) vs Strata `V[-1]`.

| slot | V_pre | V_mid | V_rms | K | Y |
| --- | ---: | ---: | ---: | ---: | ---: |
| v5 L5p0 | 0.32 | 0.33 | **0.36** | 0.51 | 0.20 |
| v11 L11p0 | **0.26** | 0.19 | 0.14 | 0.44 | 0.17 |
| v17 L17p0 | **0.26** | 0.09 | 0.18 | 0.29 | 0.07 |
| v41 L17p2 | **0.30** | 0.12 | 0.19 | 0.26 | 0.17 |
| v47 L23p0 | **0.35** | 0.24 | 0.31 | 0.36 | 0.40 |

- Sur L11/L17/L23 : **KV-sconv casse la corr V** (pre ≫ mid). RMS ensuite peu change (L17p2 mid≈rms headwise).
- Même `V_pre` plafonne ~0.3 → écart **avant** sconv : `in_v` / mix aq / `Wv` (ou layout).
- `INK_SKIP_V_RMS` @8 : 2140 ≈ neutre ; 220 monte (gap pire) — **ne pas lander**.
- Suite : corriger **in_v** (aq / value-norm) puis revoir v_sconv ; dumps `*_inv.f32` / `*_v_pre.f32` via `INK_DUMP_ATTN_ALL`.

## Ablations in_v / aq (2026-12-05)

Flags nouveaux : `INK_SKIP_V_INORM`, `INK_V_USE_QN`, `INK_SKIP_CTRL_V`, `INK_V_FROM_X` (+ `INK_MIX_RAW_AQ` déjà là).

| tag | @8 SKIP 2140 | @8 full 2140 | gap full | Verdict |
| --- | ---: | ---: | ---: | --- |
| base | 12.5 | **10.0** | 15.5 | — |
| skip_vinorm | 10.6 | 2.8 | 18.6 | NO-GO |
| v_use_qn | 11.9 | 3.5 | 15.6 | NO-GO |
| skip_ctrl_v | 13.8 | 8.3 | 13.5 | false-friend SKIP |
| v_from_x | 10.8 | 7.2 | **10.7** | 2140↓ |
| **mix_raw_aq** | 13.9 | **13.1** | **13.8** | voir multi-n |

`INK_MIX_RAW_AQ` multi-n full (sauf @135 SKIP) :

| n | base 2140 | mix_raw 2140 | gap base→mix |
| ---: | ---: | ---: | --- |
| 1 | 14.1 | **16.1** | 14.2→**9.9** |
| 8 | 10.0 | **13.1** | 15.5→**13.8** |
| 32 | **15.3** | 7.9 | pire @32 |
| 135 SKIP | 16.2 | 18.4 | gap 7.3→8.3 |

→ **Ne pas lander `INK_MIX_RAW_AQ`** : false-friend court / mid cassé @32.  
V_pre corr sous mix_raw (SKIP @135) : pas un flip structurel vs base — le gain logits ≠ alignement V.

## Ouvert

1. Top-1 **2140** @135 — gap ~8.3 softcap vs 220 ; plafond ~22.5@135. Hors SF4/unembed/expert-kernel.
2. **in_v / Wv** toujours ouvert — ablations aq/norm/ctrl V ci-dessus NO-GO ou false-friends.
3. v_sconv : dégrade corr V post-gemv ; ne pas retoucher sans in_v OK.
4. Gap @8 full→SKIP_MOE ; @55 MoE blesse mid-prompt.
5. MLP controller après top-1.
6. Smoke guest QEMU FWHT-SF4 + 4032.
7. Préfixes courts : `strata_top1` TBD — voir [`VALIDATE.md`](VALIDATE.md).
