# Forward parity — freestanding vs Strata

Cible produit : **même prompt compact (~135 toks)** → top-1 freestanding ≈ Strata **`import` (id 2140)**, puis artefact JS → hôte Vite (`testThree-shmup-zero`).  
`:8080` / OpenCode = **référence logits seulement**, pas le chemin produit.

Harness host : `build/ablate_host` · pack `nvdimm/sq15-aligned.strata` · ids `fixtures/tokenizer/prompt_threejs.ids` (n=135) / `fixtures/refs/prompt_n{N}.ids`.  
Par défaut : probes seuls (2140/220/82/63/24529) — pas de scan vocab. `INK_DUMP_TOP=1` pour top-32 complet (lent).  
Timing host approx : SKIP_MOE @135 ≈ 80 s ; FULL MoE @8 ≈ 3 min ; @32 ≈ 10–15 min ; @80 ≈ 40 min ; @135 ≈ 1–2 h.

## Handoff (2026-12-06) — état + suite

**Baseline FULL MoE** (best toujours ≠2140) : @8 2140=**10.04** gap≈15.5 ; @32 **15.27** (best 63) ; @80 **18.06** gap≈6.75 ; @135 **18.56** gap≈8.27 (best **220**).

### Clos (ne pas relancer)

| Piste | Verdict |
| --- | --- |
| Dump Strata L0 via probe | **NO-GO** (visits = full-attn 5/11/17/23+loop seulement) |
| FS L0 multi-pos vs flint | **PASS** digit-perfect — pas de bug cache/sconv FS |
| `SKIP_ATTN_LAYER=0` / `L0_KEEP_RES` / `BLOCK_KEEP_RES` / skips sconv L0 | **false-friends** (↑q/V vs Strata, ranking NO-GO) |
| `in_v` ablations (vinorm, aq share, mix_raw, …) | **NO-GO / false-friends** ; `Wv@in_v` digit-perfect |
| L5 : écart V | = contenu **`cur`** amont (aq ignore bank) ; sconv L5 OK |
| MoE `SKIP_MOE_LAYER=17` / scale L17 / skip L3 | **false-friends** multi-n |
| `INK_DYN_SCONV_HF` FULL MoE multi-n | **false-friend** (casse @8 ; gap pire @80/@135) |

### Piste active — dyn kv_sconv L17

Collapse V L17 (@135 SKIP vs Strata `visits/v17`) : **V_pre≈0.24 → V_mids≈0.05–0.09**.  
`SKIP_KV_SCONV` et `DYN_SCONV_HF` réparent Vmids sous SKIP ; HF toxique sous FULL → **ne pas lander**.  
Code : `kv_sconv_dynamic` dans `libink/ink_forward.c` (modes 0 old / 1 HF / 2 HYBRID / 3 llama / 4 lag0).

**Prochaine action (priorité)** :
1. `INK_DYN_SCONV_HYBRID=1` — sous SKIP répare Vmids L17 (≈HF) ; @8 FULL **10.20 ≈ base** (≠ toxique HF 6.45). Multi-n FULL @32/@80/@135 **en cours**.
2. Si HYBRID faux-ami : dig **mode old** (dyn tap-major vs head-major — llama/lag0 ne réparent pas Vmids ⇒ head-major est la clé corr V).
3. Ne pas land false-friends. Objectif = flip top-1 **2140** @135 FULL.

### Artefacts utiles (`/tmp`)

| Path | Contenu |
| --- | --- |
| `fs135_skip_moe/` | dumps L5+L17 @135 SKIP base |
| `fs135_skipkv/` | idem + `SKIP_KV_SCONV` |
| `fs135_dyn_hf/` | `DYN_SCONV_HF` @135 SKIP |
| `fs135_full/` | L17 sous FULL MoE |
| `strata_attn_v5/` | Strata V/q L5 (qp=134) |
| `strata_visits/v17/` | Strata V/q visit17 |
| `dyn_hf_multin.tsv` | ranking HF vs base FULL |
| `moe_mid_sweep8.tsv` / `moe_l17_multin.tsv` | sweeps MoE |

Dump type : `INK_SKIP_MOE=1 INK_DUMP_ATTN_TENSORS=134 INK_DUMP_ATTN_ALL=1 ./build/ablate_host --n=135 --ids=fixtures/tokenizer/prompt_threejs.ids` puis `cp /tmp/fs_attn_L17_p2_*.f32 …`.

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
- Même `V_pre` plafonne ~0.3 → écart **avant** sconv : `in_v` / mix aq (pas `Wv` layout — voir ci-dessous).
- `INK_SKIP_V_RMS` @8 : 2140 ≈ neutre ; 220 monte (gap pire) — **ne pas lander**.
- Suite : corriger **in_v** (aq / value-norm) puis revoir v_sconv ; dumps `*_inv.f32` / `*_v_pre.f32` via `INK_DUMP_ATTN_ALL`.

## Golden Wv BF16 (2026-12-05) — **fermé**

`ink_bf16_gemv` sur `attn.wv_dv.weight` shape `[1024,2304]` row-major `[KV,H]` :

| Check | Résultat |
| --- | --- |
| Python `Wv@in_v` ↔ FS `v_pre` (même run `@8 SKIP`, L17p2) | **digit-perfect** (`max_abs≈3e-6`, corr≈1) |
| Layout transpose `[H,KV]` / head-permute | **FAIL** (max_abs≫) — layout C OK |
| Strata `V[-1]` head L2 | ≈√128 ≈ **11.31** → dump Strata = **post-`value_rms`**, pas `v_pre` |

→ **Ne pas chasser un bug packing BF16 / transpose V.** Écart V vs Strata reste **`in_v` (contenu)** + **v_sconv** (casse corr après gemv). Charger le pack via `fromfile`/`memmap` + offset (jamais `read_bytes` 14 Go).

## Dig `in_v` / `in_q` (2026-12-05)

Dumps FS `INK_DUMP_ATTN_ALL` : `*_inq.f32` / `*_ink.f32` / `*_inv.f32` (+ `v_pre`).  
Strata probe : **pas** de `in_v` — seulement `q` / `V` / `sink` (V = post-rms).

### Même run `@8` — gemv

| Check | Résultat |
| --- | --- |
| `Wq@in_q` (+clip) ↔ FS `q` | **digit-perfect** |
| `Wv@in_v` ↔ FS `v_pre` | **digit-perfect** |

### Corrs `in_q`↔`in_v` (structure)

| slot | @8 SKIP | @8 FULL |
| --- | ---: | ---: |
| L5 | 0.94 | 0.94 |
| L17p2 | 0.59 | **0.76** |
| L23 | **0.01** | **0.00** |

Ctrl loop (pass>0) : `@135 SKIP` L17p2 `qin↔vin` **0.43** → **0.87** si `INK_SKIP_CTRL` ; mais **V_pre↔Strata** 0.30→**0.21** (ctrl V aide un peu V_pre, pas la cause).

### FS `@135 SKIP` ↔ Strata `@135` (MoE on côté Strata)

| slot | q | sink | V_pre |
| --- | ---: | ---: | ---: |
| L5 | 0.59 | 0.97 | 0.32 |
| L17p2 | 0.46 | 0.86 | 0.30 |

Counterfactual L17p2 : `Wv@in_q` **pire** que `Wv@in_v` (0.24 vs 0.30) — **ne pas** forcer share Q→V.

### Biais MoE — mesuré `@135 FULL` vs Strata

`in_q`/`in_v` SKIP↔FULL @8 L17p2≈0.61 ; @135 L17p2≈0.44–0.46.

| slot | FULL q | FULL sink | FULL V_pre | SKIP V_pre |
| --- | ---: | ---: | ---: | ---: |
| L5 | 0.59 | 0.97 | 0.28 | 0.32 |
| L17p2 | 0.44 | **0.91** | **0.21** | 0.30 |
| L23 | 0.63 | 0.91 | 0.34 | 0.35 |

→ **FULL MoE n’améliore pas** q/V_pre vs Strata (V_pre L17p2 **pire**). Le plafond ~0.2–0.6 n’est **pas** un artefact SKIP.  
Même `in_q` : **sink≈0.9** mais **q≈0.4–0.6** → suspect stage/post-op `q` Strata (tau/clip/layout) ou drift `attn_res` dès L5 (q déjà 0.59).  
Script : `host/corr_in_qv.py --fs-dir /tmp/fs135_full`.  
**Suite** : golden `attn_res` mix (bank+aq) vs quartz/Strata ; ou dump Strata pré-`Wq` si probe étendu.

## Golden `attn_res` mix (2026-12-05) — **fermé**

Réf flint `residual_attention` (`_inkling2_ref.py`) : RMS states → scores `q·Sn/√H` → softmax → Σ w·Sn (`attn_res_normalize_values=true`).  
Dumps FS `@8 SKIP` : `*_cur.f32` / `*_bank.f32` / `*_mixq.f32` / `*_mixv.f32` (`n_bank` = 1/2/3/4 @ L5/11/17/23).

| Check | Résultat |
| --- | --- |
| Python flint ↔ FS `mixq`/`mixv` (L5…L23, passes 0–2) | **digit-perfect** (`max_abs≲7e-6`) |
| `INK_MIX_RAW` (Σ w·raw) | **FAIL** vs FS (max_abs≫) — Sn-values **requis** |
| `INK_ATTN_Q_NO_OFFSET` (aq index = layer) | **FAIL** (corr≈0.95) — offset-1 **requis** |
| `INK_MIX_BANK_REV` | **no-op** sur le mix (réordonner bank = même Σ) |

→ **Algo `attn_res` + aq offset-1 + bank push `inp_sa` @ block-start : OK.**  
**Suite** : golden embed→L5.

## Golden embed → L5 (2026-12-05)

| Check | Résultat |
| --- | --- |
| `embed(token)` Q8_ROW+`embed_norm` ↔ L5 `bank[0]` (@8 pos7) | **digit-perfect** (`max_abs≈8e-6`) |
| `INK_SKIP_LAYERS=0,1,2,3,4` @135 L5↔Strata q | **0.578** (base SKIP **0.594**) — **pas mieux** |
| Même `in_q` L5 : sink↔Strata | **0.974** |
| Même `in_q` L5 : `Wq@in_q` (clip)↔Strata q | **0.594** |
| `Wq@in_q` raw (sans clip)↔Strata q | 0.476 — clip **aide** (Strata aussi post-clip) |
| tau @ pos=134 | **1.0** (r=135/8192 < 1) — hors cause |

→ Embed + bank push **fermés**.  
`INK_SKIP_LAYERS=0..4` @135 : q↔Strata **0.578** (base 0.594) — **expérience biaisée** : dump `n_bank=0` à L5 (plus de push embed), donc pas un vrai test « prelude off ».  
Ancien signal « sink≈0.97 vs q≈0.59 **même** `in_q` » : **trompeur** — voir bissect `q` ci-dessous.

## Bissect `q` vs Strata (2026-12-05) — **fermé (pas un bug Wq)**

L5p0 @135 SKIP · dump Strata `strata_attn_v5` (qp=134) · pack BF16 `wq_du` / F32 `attn_sink_proj` / `q_l2_clip.scale`.

| Check | Résultat |
| --- | --- |
| Codec `wq_du` BF16 row `[3072,2304]` | **OK** — transpose / byteswap / col-major **pire** |
| `Wq@FS_inq` + `q_l2_clip` ↔ FS `q` | **digit-perfect** (`max_abs≈1e-5`) |
| Clip vs Strata | raw↔ST **0.476** → post-clip **0.594** — Strata dump = **post-`q_l2_clip`** (têtes saturées L2=22.627) |
| tau @134 | **1.0** — hors cause |
| Layout heads | row `24×128` best ; perm/T **pire** |
| Probe `sink` JSON | **masses** softmax (≠ dump `sink.f32` = **logits** `Ws@in_q`) |
| `out.f32` (25×3072) | **selfcheck** (lignes identiques) — ignorer ; `q`/`K`/`V`/`attn_out` utiles |

### Réinterprétation « sink OK / q non »

`sink` n’a que **24** dims : corr **0.974** **ne prouve pas** `in_q` partagé (sous-espace énorme).

| Signal | Valeur |
| --- | ---: |
| FS `q` ↔ Strata `q` | **0.594** |
| FS `sink` ↔ Strata `sink` | **0.974** |
| FS `gate` (`Wg@inq`) ↔ Strata `gate` | **0.554** |
| LS `in_q*` = `lstsq(Wq, ST_q)` ↔ FS `in_q` | **0.315** |
| `Wq@in_q*` ↔ ST_q / `Ws@in_q*` ↔ ST_sink / `Wg@*` ↔ ST_gate | **0.979 / 0.981 / 0.817** |

→ Un `in_q*` **unique** explique **q+sink+gate** Strata ; le `in_q` FS n’en est qu’à corr≈0.31.  
Le plafond q **0.59** = **drift de contenu `in_q`/`cur`**, pas codec/layout/clip `Wq`.  
Têtes au clip des deux côtés : corr moyenne **0.72** (direction fausse, pas juste échelle).

**Ne pas** chasser un bug packing `wq_du` / ordre heads / dump pré-clip.  
**Suite** : parité `cur` / mix entrée L5 (et SWA L0–4) vs Strata — ou étendre le probe Strata avec `in_q` brut.

## Dig `in_q` / `cur` L5 (2026-12-05)

Dump frais `@135 SKIP` → `/tmp/fs135_base` (`n_bank=1` à L5, OK).

| Check | Résultat |
| --- | --- |
| `rmsnorm(mixq, q_input_norm)` ↔ `inq` | **digit-perfect** |
| `inq` ↔ LS `in_q*` (depuis ST `q`) | **0.315** |
| `rms(bank0)` / `rms(cur)` ↔ `in_q*` | 0.292 / 0.221 |
| Meilleur mélange post-norm `α·bank+β·cur` ↔ `in_q*` | **≤0.36** — `in_q*` **hors** span FS bank+cur |
| Skip L0–4 (CSV) | `n_bank=0` (bank vide) — **expérience biaisée** |
| Skip L1–4 (garde L0) | n_bank=1 ; q↔ST **0.565** (pire que base 0.594) |
| Identité prelude (`SKIP_ATTN_LAYER=0` + skip 1–4 + SKIP_MOE) | cur≡bank≡embed ; q↔ST **0.578** ; inq* **0.292** |

→ Mix+norm L5 **OK**. `in_q*` **hors** span FS `{bank,cur}` ⇒ le résiduel FS à L5 **n’a pas** les directions Strata.  
Identité embed ne ferme pas le gap (0.578≈0.594) : Strata n’est pas à l’identité non plus ; il faut la **trajectoire L0–4**, pas l’éteindre.  
L1–4 aident un peu (skip → 0.565). **Suite** : bissect **L0 locale** (SWA / MoE prelude / sconv) vs quartz — idéalement dump Strata `cur`/`in_q`.

## Dig L0 / SWA prelude (2026-12-05) — en cours

| Check | Résultat |
| --- | --- |
| `INK_NO_ATTN_CLAMP` @135 SKIP L5↔ST | q **0.595** (base 0.594) — clamp ±50 **hors cause** L5 |
| Structure vs flint `_inkling2_ref` | L0 sans `attn_queries` ; local = `attn_norm` + sconv **static** `weight` + SWA 1024 ; block_start **sans** `x+attn` — FS aligné |
| Identité prelude | q≈0.578 : normal (Strata a aussi tourné L0–4) ; ne discrimine pas `Wq` |
| `INK_SKIP_ATTN_LAYER=0` (L1–4 on) | q↔ST **0.738** (base **0.594**) — **L0 attn toxique vs Strata** |

Ablations `SKIP_ATTN_LAYER` @135 SKIP → L5↔Strata :

| skip attn | q | sink | cur↔base |
| ---: | ---: | ---: | ---: |
| (none) | 0.594 | 0.974 | 1.000 |
| **0** | **0.738** | 0.965 | 0.674 |
| 1 | 0.574 | 0.966 | 0.728 |
| 2 | 0.581 | 0.967 | 0.781 |
| 3 | 0.617 | 0.955 | 0.844 |
| 4 | 0.526 | 0.959 | 0.941 |

→ **Smoke gun unique : attn L0** (+0.14 corr). L1/2/4 neutres ou toxiques à skip ; L3 léger +.  
L0 = `block_start` → `x := attn` (pas `x+attn`) : une attn L0 fausse **remplace** tout le résiduel.

### L0 dumps + ablations (suite)

`INK_DUMP_LOCAL=1` → `/tmp/fs135_l0` (L0+L5).

| Check | Résultat |
| --- | --- |
| Q8 `Wq@inq`+clip ↔ FS `q` L0 | **digit-perfect** |
| BF16 `Wv@inv` ↔ `v_pre` L0 | **digit-perfect** |
| `Ws@inq` ↔ sink L0 | **digit-perfect** |
| L0 `cur` ↔ L5 `bank[0]` (embed) | **1.0** |
| Global `SKIP_REL` / `KV_SCONV` / `SINK` / `ATTN_SCONV` | q L5 ≤0.60 — **pas** le levier |
| `INK_BLOCK_KEEP_RES` (x+attn partout) | q L5 **0.746** (≈sa0) mais ranking **NO-GO** (@8 best=150509 ; @135 SKIP 2140 16→11) |

→ Codec Q8/BF16 L0 **OK**. `BLOCK_KEEP_RES` = false-friend (masque une attn L0 pourrie en gardant l’embed).  
**Suite** : bissect **scores/GQA/rel/gate/O** de l’attn L0 (sortie `y`/`attn_h`), pas le residual wipe ni les skips globaux.

## Bissect sortie attn L0 (2026-12-05)

`INK_DUMP_LOCAL` + golden Python @**n=1** pos0 (`/tmp/fs1_l0`) :

| Étape | vs FS |
| --- | --- |
| KV sconv static + clip K + RMS V | **digit-perfect** |
| GQA (contiguous) + rel + sink + gate | **digit-perfect** (`max_abs≈4e-7`) |
| `INK_GQA_INTERLEAVED` | **FAIL** corr y 0.36 ; L5 q **0.26** |
| `INK_SINK_SUB` | ≡ défaut (corr q L5 0.594) |

⇒ Kernel L0 **OK à 1 token**. Le poison SA0 (+0.14 q) est **multi-token** (cache / sconv state / wipe `block_start`).

| Ablation @135 SKIP | q L5 | note ranking |
| --- | ---: | --- |
| base | 0.594 | 2140≈16.2 |
| `SKIP_ATTN_LAYER=0` | **0.738** | — |
| `INK_L0_KEEP_RES` | **0.746** | @8 FULL 2140 **4.1** — NO-GO |
| `SCONV_REVERSE` / `TRANSPOSE` | 0.51 / 0.38 | pire |
| `SKIP_ATTN_SCONV_L0` | 0.608 | @135 SKIP 2140↑18.5 ; @8↓ ; @32 FULL **4.8** — NO-GO |
| `SKIP_KV_SCONV_L0` | 0.566 | 2140 SKIP↑19.3 ; q↓ |

→ Pas de land. Le wipe `x:=attn` **amplifie** une sortie L0 qui dérive sur la séquence ; à 1 tok le chemin est golden.  
**Suite** : golden L0 **multi-pos** (série `attn_h` / K cache) vs flint séquentiel, ou dump Strata L0.

## Golden L0 multi-pos (2026-12-05) — **PASS**

`INK_DUMP_L0_SERIES=1` @135 SKIP → `/tmp/fs_l0_series_{inq,q,k,v,sink,y,h,x}.f32` (135×…).  
Replay Python séquentiel (embed→attn_norm→Q8/BF16→sconv state→GQA+rel+sink+gate→Wo→attn_sconv→fresh/clamp) :

| Tenseur | mean corr | max_abs |
| --- | ---: | ---: |
| q / k / v / sink / y / h / x | **1.000000** | **≲2e-5** |
| `inq` ↔ `rms(embed)` | — | **≲4e-6** |

⇒ **Pas de bug FS multi-token** (cache KV / sconv) vs la ref flint-style.  
`SKIP_ATTN_LAYER=0` ↑q↔Strata reste un écart **FS/flint ↔ moteur Strata** (ou quant runtime), pas une dérive d’état locale non modélisée.  
**Suite** : dump Strata L0 **NO-GO** (voir ci-dessous) ; ne pas chasser un ghost sconv FS ; piste active = **dyn kv_sconv** (handoff).

## Dump Strata L0 (2026-12-05) — **NO-GO**

Probe Strata (`DUMP_VISIT` / `strata_attn_v*`) = **slots full-attn seulement** (5,11,17,23 + loop).  
**Pas de dump L0/SWA** via l’API probe actuelle ; binaire `strata-inkling` sans env L0-series.  
→ Écart moteur L0 **non tranché** côté Strata. **Ne pas lander** `SKIP_ATTN_LAYER=0` / `L0_KEEP_RES` / `BLOCK_KEEP_RES` / skips sconv L0 (false-friends ranking).

Pivot : **V / in_v** puis **MoE** mid/coda jusqu’au flip 2140.

### Side-effect SA0 sur V (L5p0 @135 SKIP)

| config | q↔ST | V_pre↔ST | V↔ST | y↔ST |
| --- | ---: | ---: | ---: | ---: |
| base | 0.594 | 0.319 | 0.363 | 0.201 |
| `SKIP_ATTN_LAYER=0` | 0.738 | **0.445** | **0.488** | 0.359 |
| `L0_KEEP_RES` | 0.746 | 0.458 | 0.494 | 0.381 |

Même levier L0 remonte **q et V** (résiduel amont partagé) — confirme false-friend, pas un fix V isolé.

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

## Dig V L5 (2026-12-05) — contenu `in_v`

L5 aq = **1×2304** (mix partagé). @135 SKIP pos0 : `n_bank=1`, poids softmax ≈ **`[0, 1]` sur cur** → `in_v ≈ rmsnorm(cur)`.  
`Wv` digit-perfect ; LS `inv*` depuis Strata `V` (undo-rms approx) : corr↔FS `inv` **≈0.09** (quasi ortho).  
Chaîne base V_pre→V_mids→V vs ST : **0.319 / 0.328 / 0.363** — sconv L5 ne casse pas ; plafond = **résiduel `cur` amont**.  
`SKIP_REL` remonte V_pre→0.37 (sans flip). False-friends L0 →0.45+ — **pas land**.

## MoE mid sweep @8 full (2026-12-05)

`INK_SKIP_MOE_LAYER` unitaire :

| tag | 2140 | gap | note |
| --- | ---: | ---: | --- |
| base | 10.04 | 15.46 | best 220 |
| skip L0/L2/L4/L5 | ↓ ou = | — | NO-GO prelude |
| skip L1/L3/L6/L11 | 10.8–11.9 | ≈14–15 | léger ↑ |
| **skip L17** | **15.46** | **10.79** | meilleur @8 ; best encore 220 |
| skip L18 | 10.03 | 15.30 | ≈base |

### Multi-n `SKIP_MOE_LAYER=17` — **false-friend**

| n | base 2140 / gap | skip L17 2140 / gap | verdict |
| ---: | --- | --- | --- |
| 8 | 10.04 / 15.46 | **15.46 / 10.79** | ↑ court |
| 32 | 15.27 / 13.32 | 15.27 / 12.70 | ≈neutre |
| 80 | 18.06 / **6.75** | 17.83 / **9.57** | **pire gap** (220↑) |
| 135 | (full ~18.6 / ~8.3) | 20.16 / 8.17 | 2140↑ mais best 220 |

→ **Ne pas lander `SKIP_MOE_LAYER=17`.**

### Soft `INK_MOE_SCALE_LAYER=17,<f>` — **false-friend**

| f @8 | 2140 | gap |
| ---: | ---: | ---: |
| 0.25 | 11.92 | 14.45 |
| 0.5 | 12.37 | 11.47 |
| 0.75 | 9.99 | 16.20 |

| n | base 2140/gap | scale17=0.5 | verdict |
| ---: | --- | --- | --- |
| 32 | 15.27 / 13.32 | **10.88 / 16.82** | **casse @32** |
| 80 | 18.06 / 6.75 | 19.97 / 6.58 | 2140↑ léger ; best 220 |

→ **Ne pas lander `MOE_SCALE_LAYER=17,*`.** Skip/scale L17 = artefacts court-n.
`SKIP_MOE_LAYER=3` multi-n : @32 2140↓12.9 ; @80 gap 6.75→7.79 — **false-friend**.

## V L17 / kv_sconv (2026-12-06)

L17 vs Strata `visits/v17` (@135 SKIP) : **V_pre≈0.24 → V_mids≈0.05–0.09** (sconv casse) → V≈0.10–0.15.

| config @135 SKIP | L17p2 V_pre/Vm/V | L5 V | 2140 |
| --- | --- | ---: | ---: |
| base | 0.241 / 0.091 / 0.144 | 0.363 | 16.16 |
| `SKIP_KV_SCONV` | 0.262 / **0.262** / **0.240** | 0.285 | 16.48 |
| **`DYN_SCONV_HF`** | 0.235 / **0.238** / **0.203** | **0.472** | **20.43** |
| lag0 / llama | Vm reste ~0.08 | — | — |

→ Collapse L17 = **dyn kv_sconv** (pas `in_v` seul). HF répare Vmids + ↑L5 V sous SKIP.

### FULL MoE `DYN_SCONV_HF` — **false-friend**

| n | base 2140 / gap | HF 2140 / gap | verdict |
| ---: | --- | --- | --- |
| 8 | 10.04 / 15.46 | **6.45 / 20.53** | casse court |
| 32 | 15.27 / 13.32 | 14.79 / 14.19 | best 220 (base 63) |
| 80 | 18.06 / **6.75** | 19.64 / **9.09** | gap pire |
| 135 | 18.56 / **8.27** | 19.91 / **9.16** | gap pire |

→ **Ne pas lander `INK_DYN_SCONV_HF`.** Diagnostic utile (layout dyn head-major / lag0=curr) ; ranking NO-GO.  
`lag0` / `llama` : **ne** réparent **pas** Vmids L17.  
Suite immédiate : `INK_DYN_SCONV_HYBRID` (static ggml + dyn head-major) puis, si NO-GO, fixer le **mode old** — voir **Handoff** en tête de doc.

## Ouvert

1. **Flip 2140** @135 FULL — gap baseline ~8.3 vs 220.
2. **Dyn kv_sconv** — HYBRID multi-n + corr V L17 ; sinon patch mode old (pas land HF/skipkv global).
3. L0 / keep_res / skips sconv L0 / MoE skip·scale L17·L3 / mix_raw_aq — **clos false-friends**.
4. MLP controller après top-1.
5. Smoke guest QEMU FWHT-SF4 + 4032.
6. Préfixes courts : `strata_top1` TBD — voir [`VALIDATE.md`](VALIDATE.md).
