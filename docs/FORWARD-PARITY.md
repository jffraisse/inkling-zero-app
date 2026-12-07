# Forward parity — freestanding vs Strata

Cible produit : **même prompt compact (~135 toks)** → top-1 freestanding ≈ Strata **`import` (id 2140)**, puis artefact JS → hôte Vite (`testThree-shmup-zero`).  
`:8080` / OpenCode = **référence logits seulement**, pas le chemin produit.

Harness host : `build/ablate_host` · pack `nvdimm/sq15-aligned.strata` · ids `fixtures/tokenizer/prompt_threejs.ids` (n=135) / `fixtures/refs/prompt_n{N}.ids`.  
Par défaut : probes seuls (2140/220/82/63/24529) — pas de scan vocab. `INK_DUMP_TOP=1` pour top-32 complet (lent).  
Timing host approx : SKIP_MOE @135 ≈ 80 s ; FULL MoE @8 ≈ 3 min ; @32 ≈ 10–15 min ; @80 ≈ 40 min ; @135 ≈ 1–2 h.

## Point d’étape (2026-12-07 e) — **3 pistes A/B/C ; pas de soft overnight**

Relecture post-`db8b9b9` + exports `docs/diag/*` (`fea8836` sweep inclus).

- `lstsq` SCALED_CLIP+REL : `inq↔*=0.827` @pos0 (`q←*=1.000`) — l’ancien 0.55 était biaisé.
- Décomp prélude : `span(11)↔mix*=0.918` ; **`moe0=−0.486`** (direction opposée).
- Soft #32 = plafond compensation ; **ne pas lander**, **ne pas regriller**.
- Suite stricte : **A** SASS SWA L0 → **B** oracle moe0* → **C** soft demo gateway.

**Doc actionnable** : [`docs/diag/NEXT-TRACKS-2026-12-07.md`](diag/NEXT-TRACKS-2026-12-07.md)  
Handoff : [`docs/HANDOFF-2026-12-06.md`](HANDOFF-2026-12-06.md) (rév. e).

## Point d’étape (2026-12-07 d) — **STOP run ; soft≠flip ; pas gateway**

Run checklist 1→8 **interrompu** : items 7–8 (gateway / Vite) bloqués sans flip ; pas d’enchaînement overnight
au-delà du budget utile. Soft peak reconfirmé ; grille ssl partielle stoppée (0.05/0.10/0.12 < 0.15).

| config @135 | 2140 | rang | note |
| --- | ---: | --- | --- |
| base HF | ≈19.9 | hors top-32 | best=220 |
| soft peak ssl0.15+emb05+gs0.94 | **24.10** | **#32** | ne pas lander |
| soft + `SKIP_ATTN_SCONV_LAYER=0` | 22.0 | hors | skip asconv empire le soft |
| structure ssl0.15+skipasc0 (sans emb) | 21.2 | hors | multi-n ↑ vs base, pas flip |
| soft + `ATTN_SCONV_MIX=0.06` local | 6.7 | NO-GO | |

**Ne pas lander** softs. Hook diag : `INK_SINK_SCALE_LAYER`. Suite = contenu sink/asconv L0 vs Strata.

## Point d’étape (2026-12-07 c) — **2140 entre top-32 (#32) ; soft≠flip**

Combo soft HF : `SINK_SCALE_LAYER=0,0.15` + `L0_EMBED_MIX=0.5` + `GATE_LOGIT_SCALE=0.94`
@135 → 2140=**24.10 = #32** (1ʳᵉ entrée top-32). best reste **220**@28.7.
@8/@32 fragiles (8.0 / 15.5). Signal : **sink L0 trop fort** + wipe L0 toxique.

Ids≡Strata chat OK. SF4 softs false-friends. Suite : contenu attn L0 (pas land softs). Structure sans emb : skip asconv0+
sink×0.15 → @135 2140=21.2 (base 19.9) ; soft emb+gs reste requis pour top-32.

## Point d’étape (2026-12-07 b) — **ids≡Strata ; SF4 softs false-friends ; flip NO-GO**

Ids `prompt_threejs.ids` ≡ jinja `chat_template` + hdr model (135). Gap ≠ tokenize.

SF4 sous HF : W/HILO/SWIGLU/SITU_SIG_SOFT = false-friends multi-n. `SKIP_SF4` reste
le signal « SF4 toxique » (meanq≈base 0.69 — toxicité ranking, pas L5 corr).
Soft emb05+gs0.94 @135=**23.77** hors top-32 inchangé.

Suite : contenu attn L0–4 (FS≡flint≠Strata) ; ne pas lander SF4 softs ; gateway après flip.

## Point d’étape (2026-12-07) — **SF4 LUT compensés ; nibble_pair/bank false-friends ; flip NO-GO**

HF défaut confirmé : L5 KV pos0 K/V≈0.936/0.889 ; drift multi-pos inchangé (p31≈0.62/0.49).

**SF4 vs Strata host** (`kE2M1Lut` / `kE4M3Lut`) : E2M1 FS×2 et UE4M3 FS÷2 → produit **identique**.
`dequant_sf4_row` host = scales séparés + nibble pair ≠ bloc ggml 36 B pack.
`INK_SF4_NIBBLE_PAIR`+denom2688 : @135 2140↑22.2 mais @32↓7.3 — **no land**.
denom2688+situ×caps, bank_push MIX/ATTN, clip_before_sconv, NO_SF4_FWHT : fermés
(`docs/diag/residual-l0-closed-hyps.txt` §§79–85).

Soft peak inchangé : HF+emb05+gs0.94 @135 2140=**23.77** hors top-32. Base HF≈19.9.
SKIP_SF4 reste false-friend rank (signale SF4/xn, pas land).

Suite : contenu L0–4 ≠ Strata (FS≡flint multi-pos) ; relancer probe Strata ; soft≠flip.

## Point d’étape (2026-12-06 soir+14) — **land HF dyn-sconv ; soft≠flip ; denom Strata=2688**

`INK_L0_NO_BANK_PUSH` meanq **0.555** (bank requis) ; @135 2140↓7.3.  
`STRATA_INK_Q8_0_DENSE` @MINCTX=1 : dumps **bit-identiques** (no-op).  
PTX `attn_res_3x_cat_rms` `%rs5` re-confirmé = offset RMS (`ctaid.y|0`), ≠ wipe.  
Flint `_inkling2_ref.layer` : wipe `partial:=attn_sconv` @`i%block==0` + bank push `x` — FS aligné flint.

Hook `INK_L0_MOE_CUR_ATTN` (MoE:=attn_h, stream emb/keep) : meanq emb05 **0.770** / keep **0.773** ;
ranking emb05_attn @32↓ vs emb05. Skip MoE0 sous emb/keep : pire.  
Decomp-guided (emb0.21+attn↓+moe↓) : rank-foe @8.

**Ranking** emb05+`GATE_LOGIT_SCALE` : @135 peak **gs=0.95 → 2140=23.27** (gs0.85=23.00) ;
@32 meilleur **sans** scale (17.43). `DUMP_TOP` emb05@32 : 2140 hors top-32 (#1=63@29.1, #32≈24.0).

`DUMP_TOP` emb05+gs0.95 @135 : 2140=23.27 **hors top-32** (#32=2147@23.93).  
`DUMP_TOP` HF+emb05+gs0.94 @135 : 2140=**23.77** encore hors (#32=6@24.21) — soft hausse aussi les concurrents.  
Binaire Strata : float **2688** présent, **4032 absent** → denom pack=Strata ; FS 4032=hack rank.  
`DUMP_VISIT=0` vide ; `NEEDLE=0:0` reste visit5 — L0 signal NO-GO.

**Land** : `kv_sconv_dynamic` défaut = **HF** (pack `static_w` lag0=curr) ; `INK_DYN_SCONV_HYBRID` opt-in.
Base HF @135 2140≈19.9 > hybrid 17.5. Soft emb05+gs0.94 sous HF → 23.77 hors top-32.

Suite : contenu attn/MoE L0–4 ≠ Strata (inq* hors span) ; denom lander 2688 plus tard ; soft≠flip.

## Point d’étape (2026-12-06 soir+13) — **PTX wipe≡offset ; decomp embed+attn0 ; MODE1+emb=rank-foe**

PTX `k_ink_attn_res_3x_cat_rms` `%rs5` : `setp.eq %rs5,0` → `selp offset=ctaid.y|0` (RMS
résidu depth-mix) — **pas** le wipe post-attn FS. `post_qkv` bool = tau `(n+1)/8192` → **no-op**
@n≤135. Amplify wipe `LOCAL_ATTN_SCALE_LAYER=0` ×2..8 : meanq≈base — **direction embed**, pas
échelle attn. `attn0` identique base/keep/emb (corr=1) ; keep change **moe0** (‖‖ 1.37→6.73).

**lstsq decomp** mix*=inq*/q_norm sur prelude FS : span max↔mix* **0.70–0.92** (contenu sous-couches
faux, pas seulement mix). Coefs typiques : **embed>0**, **attn0≫0**, **moe0 souvent <0**.

**Corr multi-pos meanq** (qp∈{0,1,2,4,8,14}) :
| config | meanq | q0 | q8 | note |
|---|---|---|---|---|
| base HF | 0.686 | 0.884 | 0.615 | |
| emb05 | 0.766 | 0.773 | 0.838 | |
| emb05+gate_bias1 | **0.774** | 0.802 | 0.838 | |
| `SCONV_MODE_LOCAL=1` | 0.692 | **0.914** | 0.649 | |
| **m1+emb05** | **0.780** | 0.795 | 0.843 | |
| m1+emb05+gate | **0.783** | 0.808 | 0.845 | best tenseur |
| L0_KEEP / BLOCK | 0.771 | 0.764 | 0.839 | |

**Ranking hybrid** (défaut land ; HF = tenseurs) — m1+emb **casse** @8 (2140≈−2) :
| combo | @8 | @32 | @80 | @135 |
|---|---|---|---|---|
| base hybrid | 10.2 | 14.8 | 19.8 | 17.5 |
| emb05 | 8.8 | **17.4** | 20.1 | 22.2 |
| emb05+gate_scale0.85 | 7.1 | 16.1 | 20.1 | **23.0** |
| L0_KEEP / emb035 (HF) | — | ↓ | ↓ | peak≈23.2 |

2140 **hors top-32** ; soft wipe/MODE1/emb = compensation.

`MOE_SF4_INTERLEAVE` meanq **0.705** (sans emb) mais @32 2140→**6.7** — rank-foe.
PTX `sconv4_seq` = mode0 `(x+conv)/√5` ; L0 Wq Q8_ROW gemv≡FS digit-perfect @pos0.
Probe visit0 NO-GO (`DUMP_VISIT=0` off ; logs visit 5+ only).

Hook `INK_L0_MOE_CUR_KEEP` (MoE cur keep, stream wipe) : meanq↓ ; @32 2140≈18.3.
⇒ benefit keep/emb = **stream** L1+, pas MoE0 seul. Soft emb05gs @135 **23.0** hors top-32
(#32≈23.5). Suite : trajectoire multi-pos L0–4 / MoE body vs Strata, pas land soft.

## Point d’étape (2026-12-06 soir+12) — **peak pos0-only ; L0 wipe toxic multi-pos ; land≠flip**

`REL_SCALE_LOCAL=f` **seul = no-op** (`REL_SCALE`+flag). Stars MINCTX **10–15** (qp9–14) dumpés.

**Corr multi-pos mean q** (qp∈{0,1,2,4,8,14}) — critère prioritaire vs pos0 seul :
| config | meanq | q0 | q8 | q14 |
|---|---|---|---|---|
| base HF | **0.686** | 0.884 | 0.615 | 0.510 |
| sf4m1+REL0.65 (« peak ») | ↓pos0-only | **0.923** | 0.631 | 0.511 |
| MODE1 / mlp1 / route / SF4 | ≈0.68–0.69 | ↑q0 | ≈base | |
| `SKIP_ATTN_LAYER=0` | **0.757** | 0.747 | **0.829** | 0.586 |
| `L0_KEEP_RES` / `BLOCK_KEEP` | **0.771** | 0.764 | **0.839** | 0.592 |

⇒ Soft « peak » / asconv / MoE shrink = **false-friends pos0** (cassent la trajectoire).
Seul levier multi-pos fort = **neutraliser le wipe L0** (keep-res / sa0) — encore
false-friend ranking (@8 L0keep 2140≈8.7 ; @32↓). Contenu attn L0 ≠ Strata.

**inq* @L5p0** : q/gate/rel≡ST ; y0.88. Gate fermé = in_q. las≡asc post-sconv.

**Ranking** (ne pas lander) :
| combo | @8 | @32 | @80 | @135 |
|---|---|---|---|---|
| base | 6.4 | 14.8 | — | 19.9 |
| mlp1+route0.5 | 14.1 | 14.6 best=63 | 20.9 | 20.6 |
| L4_0+mlp1+route | 14.4 | 14.5 | 20.6 | 21.1 |
| +asc0.7 | 15.1 | **14.7↓** | — | **22.1** |
| L0_KEEP_RES | 8.7 | 13.9 | 17.8 | **22.6** | tenseur↑ / rank multi-n fragile |

`DUMP_TOP` land@135 : **2140 hors top-32** (#1=220@28.9 … #32@24.9).
L0keep@135 : 2140≈22.6 gap≈5.8 (mieux que land) mais @8/@32↓.

Hook `INK_L0_EMBED_MIX=α` : `x=attn+α·embed` (0≡wipe, 1≡KEEP_RES).
| α | meanq | @8 | @32 | @135 |
|---|---|---|---|---|
| 0 | 0.686 | 6.4 | 14.8 | 19.9 |
| 0.5 | **0.766** | 9.5 | **14.8** | **22.8** |
| 1.0 | 0.771 | 8.7 | 13.9 | 22.6 |

α≈0.5 = meilleur compromis multi-n+tenseur vu ; 2140 **toujours hors top-32**.

Suite : corriger **contenu attn L0** (SWA/hyp ≠ flint) ; soft embed-mix = compensation.

## Point d’étape (2026-12-06 soir+11) — **rel local trop fort ; plafond q≈0.924 ; dual≈20.6**

Hooks : `INK_SCONV_X_COEF`[+`_LOCAL`/`_ATTN`/`_MLP`], `INK_GATE_LOGIT_{BIAS,SCALE}`,
`INK_SKIP_REL_LOCAL`, `INK_REL_SCALE`[+`_LOCAL`] ; dump `*_gate.f32` sous `DUMP_ATTN_ALL`.

**Corr L5p0@pos0** :
| levier | q | y | note |
|---|---|---|---|
| base HF | 0.887 | 0.790 | |
| `SF4_ONLY`+`SCONV_MODE=1` | 0.918 | 0.849 | MoE soft |
| +`REL_SCALE_LOCAL≈0.55–0.65` | **0.924** | **0.855** | **nouveau plafond** |
| `GATE_LOGIT_SCALE≈0.85`+sf4m1 | 0.916 | 0.852 | micro |
| `SF4_TRANSPOSE` / `X_COEF` | ≤0.891 | — | false-friends / mono→MODE1 |

**Rel** : scale locale <1 remonte q/y (FS rel L0–4 trop fort vs Strata). Skip total local
aide q mais blesse y sous sf4m1. **Gate** trop fermé (mean −2.67 vs ST −1.38) = symptôme
`in_q` (rms 1.25 vs star 0.97) ; `GATE_BIAS` = rank false-friend.

**Ranking @135** (HF) :
| combo | 2140 | best | note |
|---|---|---|---|
| base | 19.9 | 220 | |
| `MLP_MODE1`+route0.5 | 20.61 | 220 | landable-ish |
| +`REL_SCALE_LAYER=4,0` | 21.07 | 220 | |
| +`ATTN_SCONV_SCALE_LOCAL=0.7` | **22.10** | 220 | asconv trop fort |
| +scale0.5 | **23.18** | 220 | corr↓ |
| SKIP/MIX asconv≪1 | 25–26 | ≠220* | false-friend ; *DUMP_TOP |

`INK_DUMP_TOP=1` : best réel souvent ∉ probes (ex. 162174). Gap false-friend≈2–3.

Ablate @135 ≈ **37 s**. MINCTX mid-fire (64–120) → qp=134 toujours.

**Rel** : dump ST=`[24,1025]` biais ; FS `r@proj` corr≈0.895, std 1.4×.
L1 scale0.5 → y**0.859** ; L4=0 aide rank avec dual. `REL_TRANSPOSE` rank-foe.
**Prelude decomp** pos0 : coef **moe0≈−0.5** (mix* veut soustraire MoE L0) ;
peak sf4m1+rs réduit ‖moe0‖ 0.028→0.008.

Suite : corriger MoE L0 (sens) + rel/asconv L0–4 **sans** skip.

## Point d’étape (2026-12-06 soir+10) — **asconv-skip = false-friend tenseur ; MODE=1 corr↑**

Hooks host : `INK_SKIP_ATTN_SCONV_LAYERS` (CSV), `INK_ATTN_SCONV_MIX`[+`_LOCAL`] (0≡skip…1≡full),
`INK_ATTN_SCONV_MODE` / `INK_MLP_SCONV_MODE` (split de `INK_SCONV_MODE`).

**Ranking smoke-gun (≠land)** : `SKIP_ATTN_SCONV_LOCAL`+`MOE_ROUTE_SCALE=0.5`+inq* → @135 **2140≈26.2** (best=`Ċ`/198, gap≈3.4) ;
soft `ATTN_SCONV_MIX≈0.06` → **2140≈26.6**. Top-32 = ponctuation (`Ċ , . Ġ`) — 2140 hors top-32.

**Verdict tenseur L5p0@pos0 vs Strata** (critère parité) :
| levier | q | K | V | y |
|---|---|---|---|---|
| base HF | 0.887 | 0.936 | 0.890 | 0.790 |
| SKIP / MIX asconv local | **0.70** | **0.56–0.65** | **0.42–0.52** | **0.22** |
| `MOE_ROUTE_SCALE=0.5` / SKIP_MOE | 0.900 | 0.945 | 0.908 | 0.816 |
| **`SCONV_MODE=1`** (attn+mlp) | **0.914** | **0.952** | **0.914** | **0.842** |
| `MLP_SCONV_MODE=1` seul | 0.894 | 0.940 | 0.900 | 0.797 |

⇒ **Ne pas lander SKIP/MIX asconv** : ranking false-friend qui **casse** L5↔Strata.
PTX Strata `k_ink_sconv4_seq` : `(x+conv)*{1/√5 | 1/3}` selon dyn NULL — **mode 0** flint ; le gain MODE=1 est compensatoire (pas l’algèbre Strata littérale).

Meilleur combo **corr-aligné** sans skip asconv : `MLP_SCONV_MODE=1`+`ROUTE=0.5`+inq* → @135 **2140≈20.65** (best=220, gap≈8).
Plafond corr L5p0 : `SF4_ONLY`+`SCONV_MODE=1` → **q=0.9176 / y=0.8486** (têtes q faibles : 15/3/0/4).
Corr L5 **décroît** avec pos (qp8 q≈0.61 base / 0.66 MODE=1).

`INK_SCONV_MODE_LOCAL=1` ≡ MODE=1 sur L0–4/local seulement : même corr L5p0 (0.914) que MODE=1 global, ranking @135+inq+route **18.9** < mode0 **20.4** — corr-friend / rank-foe.

Note PTX : `k_ink_moe_reduce8_sconv_m1` = reduce8 + `(x+conv)/√5` + add résidu — **mode 0**, le suffixe `_m1` ≠ `SCONV_MODE=1`.
`k_ink_sconv4_seq` : scale `1/√5` si dyn=NULL sinon `1/3`.

MoE mass : baisser `MOE_SCALE`/`ROUTE`/`SF4_ONLY`/`MODE=1(mlp)` ↑corr L5 (MoE FS trop fort/faux) ; `moe_*` norms sous MODE=1 s’effondrent (≈SKIP_MOE). Fix = body MoE correct, pas skip.

Dump Strata `MINCTX=135` → qp134 (meta L=135) ; inq* lstsq q←*≈0.994. Override **last-pos only** @135+mlp1+route0.5 → 2140≈20.4 (≠flip).
`INK_OVERRIDE_NEAREST` (reuse early stars) **pire** @135. Hooks : `SCONV_MODE_LOCAL`, `MLP_SCONV_MIX`, `SKIP_MOE_LAYERS`, `OVERRIDE_NEAREST`.

Suite : fermer gap attn L0–4 (~0.08 restant après MoE soft) **sans** skip asconv ; signal L0 NO-GO.

## Point d’étape (2026-12-06 soir+9) — **multi-visite + ring-check ; flip toujours NO-GO**

`--ring-check 1` (CLI cachée, value=stride) + `--prompt-ids` CSV + `--kv fp8` : **RESULT ok** (KL med 0.028, top-1 86.7% @135, `swa_win=1024`). SWA ring Strata self-consistent — pas le bug.

Overrides multi-couches (`INK_OVERRIDE_LAYERS=5,11,17` + `BY_LAYER`) : dumps visit11/17 minctx 1/2/3/5/9 ; inq* q←*≥0.97 ; attn_y*=`attn_out`.
@8 HF : inq L5 seul **2140≈13.0** ; multi L5+11+17 **pire** (≈10) ; y* multi ≈9.4. `cur*=inq*/q_norm` (mix* vrai) ≠flip (≤13.5).

@8 **SWA≡full** (n≪1024) ⇒ l’écart L0–4 n’est **pas** la géométrie fenêtre. Soft `LOCAL_ATTN_SCALE` sweep : best **1.20 → 2140≈13.12** (1.15≈12.7) ; +inq* n’améliore pas.

`STRATA_ROUTE_DUMP` : no-op inkling (dir vide). `EXACT=1` : top-1 toujours `import` ; dump MINCTX first-fire toujours brûlé (qp15/L16).

Levier MoE (soir+9b) : env correct = **`INK_MOE_ROUTE_SCALE`** (pas `INK_ROUTE_SCALE` no-op).
@8 : scale 0.25–4 ⇒ 2140≈14 (défaut 8⇒9.99) ; best reste 220. `INK_SKIP_MOE_LOCAL` @8↑2140≈15.2 mais @32↓ — false-friend.
@n=1 corr : SKIP_MOE_PRELUDE ≡ SKIP_MOE (q 0.900 / K 0.945 / V 0.908).
@135 route0.5 : 2140≈20.3 (base 19.6). LOCAL_ATTN_SCALE=1.20 @80↑21.5 ; @135↓.

Bissect attn prelude @135+route0.5 : **`SKIP_ATTN_LAYER=4` ⇒ 2140≈23.0** (best=13, gap≈5.9) — ranking-only ; **corr L5↓**.
Sous-module ranking : `SKIP_ATTN_SCONV_LOCAL`+route0.5+inq* → 2140≈26.2 — **false-friend tenseur** (soir+10).

## Point d’étape (2026-12-06 soir+8) — **plafond L5 ≠ flip 2140**

Hooks ceiling (`ink_forward.c`) : `INK_OVERRIDE_{INQ,INK,INV,CUR,ATTN_Y}_{FILE,DIR}` + `POS`/`ALL_POS`/`LAYER`/`PASS`.  
`CUR` doit aussi écrire `inp_sa` (snapshot pré-norme) sinon no-op sur `x+attn`.

Sous `INK_DYN_SCONV_HF=1` @8 :
| mode | best | 2140 | note |
|---|---|---|---|
| base HF | 220 | **6.45** | K/V L5≈0.935/0.889 |
| inq* multi-pos | 1377 | **14.22** | q/sink digit↔ST @pos couverts |
| cur*+inq* (échelle ‖cur_FS‖) | 17 | **12.60** | direction mix*=inq*/w |
| +attn_out ST | 16 | 9–13 | post-gate y |
| +QKV stars | 16 | ~11–12 | ink*/inv* last-tok |
| +SKIP_MOE | 220 | **13.93** | pas de flip |

⇒ **matcher L5 (q/K/V/y/cur-dir) ne bascule pas 2140**. Bloqueur = trajectoire L0–4 (contenu) + suite L5 MoE / L6+.  
Dump L0 raw : `DUMP_VISIT=0` → dir vide (reconfirmé). `STRATA_INK_HASH=1` émet des XXH64/visit mais pas de tenseurs.  
SASS sm120 : `cuobjdump -sass` no-op sur sm_120 (outil host) ; scale 1/√128 déjà fermé.

Soft L0–4 (pas un land) : `INK_LOCAL_ATTN_SCALE≈1.15` sous HF remonte 2140 @8≈12.9 / @80≈**21.13** (gap≈8) — meilleur levier logit court sans flip.  
`INK_MOE_SCALE` / `ROUTE_SCALE` / `SF4_ONLY` : + marginal ou bruit (@135 SF4+LOCAL → 2140≈18.7 < hybrid 19.9).

L0 signal : `DUMP_VISIT=0` + `NEEDLE=0:0` → raw vide (needle = mass/oracle only).  
`STRATA_INK_HASH` : 212 champs ; XXH64 des dumps visit5 **absents** de la ligne.  
SWA PTX sm120 : scale `1/√128`, win imm 1024, softmax via `1/ln2` — pas d’écart d’échelle évident.

Suite : contenu attn0/MoE0 ≠ FS/flint (oracle inq*) ; ne pas lander overrides L5 ni soft scale.

## Point d’étape (2026-12-06 soir+7) — **L11 inq* + route≠flip**

Visit11 qp0 : q **0.756** K **0.714** V **0.357** sink **0.903** (pire que L5).  
inq* L11 : q_hat↔ST **0.988** mais inq↔* **0.499** / cur↔* **0.398** (L5 : 0.827 / 0.537).  
Gap résiduel **s’aggrave** avant la loop ; pas un bug Wq L11.

`ROUTE_SCALE` @8 : 2140 logit ↑ à bas scale (≈14 vs 9) mais best reste **220** (gap≈−12..−15).  
`SINK_SCALE` / `SKIP_SINK` @qp0 L5 : neutre ou pire. SWA SASS scale=1/√128 confirmé.

Suite : contenu L0–4 (dump L0 toujours NO-GO) ; ne pas lander route/sink scale.

## Point d’étape (2026-12-06 soir+6) — **hyps runtime fermées @qp0**

SQ-15 inkling 0.1.73 relancé (chunk=1 + probe). Corrs inchangées : q **0.888** K **0.933** V **0.887**.

Fermé (bit-identiques ou no-op vs hybrid défaut @qp0) :
- `STRATA_INK_EXACT=1` (pos0 K/V hy↔ex≈1 ; diverge seulement multi-pos)
- `ADAPT_FETCH=0` / `SM120_PERF=0` / `INK_SM120=0` / `M1_TC=0`
- `KV=fp16` vs `fp8` (corr≥0.9997, FS inchangé)
- `INK_ATTN_SCALE=inv_d` → **pire** (confirme 1/√d)
- `STRATA_DUMP_MOE_INPUT` absent du binaire inkling

MoE léger + seulement : `ROUTE_SCALE=0.5` / `SKIP_MOE` → q≈**0.90** K≈**0.945** V≈**0.908** — pas un land.

Suite : signal L0 Strata toujours NO-GO ; piste SWA `k_ink_flash_swa_tree_shared` ≠ FS/flint (sources inkling absentes du tree).  
Diag : `docs/diag/residual-l0-closed-hyps.txt`.

## Point d’étape (2026-12-06 soir+5) — **résiduel L0–4 : pas un reweight**

Algèbre prelude OK : `curL5 = Σ(attn_i+moe_i)` (wipe L0).  
`inq*` @qp0 : base **0.827** ; `SKIP_MOE` **0.845** (petit +) ; SA0 / `L0_KEEP_RES` **↓**.  

Lstsq `mix*=star/q_norm` : span(11)↔mix* **0.918** mais oracle Wq(recon)→q↔ST seulement **0.917** (base 0.888).  
Repondérer les deltas FS **ne suffit pas** — il manque des directions (surtout **attn0** / MoE0) absentes des vecteurs actuels.

GQA kernel toujours OK. Suite : signal Strata L0 ou hyp Q8/SWA locale ≠ flint.

Diag : `docs/diag/residual-l0-inq-oracle.txt`.

---

## Point d’étape (2026-12-06 soir+4) — **GQA kernel OK ; gap = résiduel**

Replay Python `ink_attn_gqa` @L5p0 pos0 avec **q/K/V/sink Strata** + `σ(gate)` :
`y·σ(g) ↔ attn_out = **0.9967**` (sans rel). `mass64` = masse **token** (=1−sink).  
Avec tenseurs FS : y↔ST **0.80** alors que q/K/V≈0.89 — écart **aval des inputs**, pas du kernel scores/GQA/sink.

`+ FS rel` sous inputs ST **casse** (0.937) : `r` FS (mauvais `in_q`) non landable ; `SKIP_REL` n’aide pas non plus sous inputs FS.

SA0/SA1 sous HF+spec @qp≤8 **cassent** K/V pos0 (0.93→0.68) — false-friends tensoriels (le ↑q last-pos @135 SKIP reste un autre régime).  
`SKIP_MOE` reste le meilleur K/V pos0 (0.946/0.909) ; ne ferme pas la dérive pos1.

Dump L0 Strata : **toujours NO-GO**. Suite = contenu résiduel L0–4 (≠ kernel attn).  
Diag : `docs/diag/l5-gqa-kernel-replay.txt`.

---

## Point d’étape (2026-12-06 soir) — **biais V_pre corrigé**

**Mesure fausse** : `corr_v_stages.py` / handoff comparaient FS **`V_pre`** (pré-`kv_sconv_dynamic`, pré-`value_rms`) à Strata **`V[0]`** (POST-sconv + POST-rms, cache KV, `--kv fp8`). Ce plafond **0.693** ne peut **pas** atteindre 0.98 même si `V_pre` est exact — V_pre est **identique** sous old/hybrid/HF.

**Mesure juste** (n=1 FULL, spec pure 2688+`NO_ATTN_CLAMP`, ↔ ST `K[0]`/`V[0]` post) :

| mode dyn | V_pre↔ST0 | **K_post↔ST0** | **V_post↔ST0** |
| --- | ---: | ---: | ---: |
| old | 0.694 | 0.477 | 0.554 |
| hybrid (défaut libink) | 0.694 | 0.745 | 0.667 |
| **HF** (`static_w` lag0=curr) | 0.694 | **0.933** | **0.887** |

À pos=0 (state nul) la seule diff HF↔hybrid = **`static_w[0]` vs `[3]`** ⇒ pack SQ-15 `static_w` **`[4,C]` = lag0 current (HF)** ; les `*.weight` L0–4 `[C,1,4]` restent tap3=curr.  
`DYN_SCONV_HF` avait été fermé sur gap logit @8/@80 (= false-friend tant que L6–L23 + hacks 4032/±50/`CTRL_MLP=0`). **Réouvrir HF pour la parité tenseurs.**

Courbe L5p0 HF+spec (`INK_DUMP_L5_KV_SERIES`, n=32, vs `strata_attn_v5` rows) — script `host/corr_l5_kv_series.py` :

| pos | K | V | K_pre | V_pre |
| ---: | ---: | ---: | ---: | ---: |
| 0 | **0.933** | **0.887** | 0.812 | **0.694** |
| 1 | 0.849 | 0.716 | 0.656 | **0.476** |
| 2 | 0.822 | 0.668 | 0.604 | 0.447 |
| 4 | 0.796 | 0.648 | 0.649 | 0.411 |
| 8 | 0.734 | 0.628 | 0.643 | 0.422 |
| 16 | 0.780 | 0.493 | 0.607 | 0.398 |
| 31 | 0.657 | 0.493 | 0.553 | 0.338 |

### Bissect dérive multi-pos (soir suite)

| ablation (sous HF+spec) | verdict |
| --- | --- |
| `STATE_REV` (lag1→state[0]) | **pire** pos1+ (K 0.85→0.73) — ordre state newest-first **OK** |
| `SKIP_KV_SCONV` | casse pos0 (traj L0–4 changée) — pas le levier |
| hybrid vs HF | même K_pre/V_pre ; seul post change — dérive **amont** L5 |
| `SKIP_MOE` | pos0 **K 0.946 / V 0.909** (meilleur) ; V_pre pos1 **toujours** 0.48 — MoE hors cause drift |
| `SKIP_ATTN_LAYER=0` | pos0 **casse** (K 0.68) ; late pos ↑ un peu — false-friend |
| sa1 / sa2 | cassent pos0 ; sa3/sa4 ≈neutres |
| `SKIP_MLP_SCONV` | pire partout |
| `L0_KEEP_RES` | comme sa0 (casse pos0) |
| heads HF pos0 | h2–4/6 ≈0.99 ; **h1/h5** V faibles (0.70/0.61) ; pos1 **h5 V=0.32** |

→ **Pas un bug d’état lag `kv_sconv_dynamic`.** La chute pos0→pos1 est déjà dans **`V_pre`/`K_pre`** (= contenu `in_v`/`cur` après L0–4). L5 dyn HF reste le bon post-traitement.  
n32 = préfixe n135 (tok0=200002, tok1=200004). fp8-age Strata écarté (pos0 serait le plus bruité, or c’est le meilleur).

### Bissect L0–4 multi-token (soir+1)

Sous HF+spec, courbe L5 (n=8/16) — **aucun** toggle local ne ferme la chute `V_pre` pos1 :

| ablation | pos0 K/V | pos1 V_pre | note |
| --- | ---: | ---: | --- |
| base | 0.93/0.89 | 0.48 | |
| `SKIP_KV_SCONV_LOCAL` | 0.75/0.72 | 0.31 | pire |
| `SKIP_ATTN_SCONV_LOCAL` / `_L0` | ≪ | ≪ | pire |
| `SCONV_REVERSE` | 0.55/0.26 | 0.22 | NO-GO |
| `SCONV_STATE_FLIP` | ≡base | ≡base | math équivalente (no-op) |
| `SCONV_MODE=1` | ≈base | ≈0.47 | +ε négligeable |
| `SKIP_SINK` | 0.16/0.27 | — | sink requis dès pos0 |
| `SKIP_REL` | 0.93/0.87 | 0.46 | n’explique pas le drift |
| `SKIP_LAYERS=0..4` | 0.57/0.44 | — | L0–4 **nécessaires** au 0.93 |
| `INK_ATTN_SCALE=inv_d` | 0.79/0.69 | 0.40 | pire |
| `SKIP_MOE_LAYER=0..4` unitaire | ≈base | ≈0.48 | MoE unitaire hors cause |
| `GQA_INTERLEAVED` | ~0.3 | — | NO-GO |

L0 series (HF) : wipe `x≡h` digit-perfect ; `||x||` saute pos0→1 (7.7→13) — normal sous `x:=attn`.  
Géométrie : ST_V se décorréle aussi de V0 (pos1 0.65, pos4 0.32) ; FS aussi — mais cross FS↔ST chute plus vite. **h5** V déjà 0.61@pos0 → 0.32@pos1 (tête malade).

⇒ Écart **FS/flint ↔ Strata** sur la trajectoire locale multi-token, **sans levier getenv**. Besoin signal Strata amont (cur/in_v L5 multi-pos, ou L0) ou diff PTX SWA — pas un nouveau skip sconv.

### Probe Strata amont (soir+2) — visit5 via Docker

Binaire `strata-inkling` **0.1.73** : envs `STRATA_INK_ATTN_PROBE*` seulement. Dump raw = `q,K,V,sink,gate,rel,attn_out,out,mass…` — **pas** `in_v` / `cur` / `in_q` brut (NO-GO direct).

Astuce **`MINCTX`** (first-fire, pas d’overwrite) : `DUMP_VISIT=5` + `MINCTX=N` → dump à **qp=N-1**, `L=N` (K/V = N×1024 + q/sink/gate last). Script : `host/strata_dump_visit5_minctx.sh`. Conteneur laissé en `DUMP_VISIT=5 MINCTX=1`.

FS HF+spec ↔ Strata visit5 (first-fire) :

| qp | K | V | q | sink |
| ---: | ---: | ---: | ---: | ---: |
| 0 | **0.933** | **0.887** | **0.888** | **0.982** |
| 1 | 0.849 | 0.717 | 0.657 | 0.973 |
| 2 | 0.821 | 0.667 | 0.692 | 0.962 |
| 4 | 0.796 | 0.644 | 0.728 | 0.975 |
| 8 | 0.735 | 0.629 | 0.687 | 0.955 |
| 16 | 0.571 | 0.387 | 0.502 | 0.942 |

→ **q pos0 ≈0.89** (loin du 0.59 last-pos). Sink reste ≥0.94. Chute amont visible sur **q** dès pos1 (0.89→0.66), parallèle à V_pre.  
`in_v`/`cur` toujours absents du probe — proxy = q/sink + V_pre.  
Cohérence dumps : rows 0–11 first-fire ≡ old `strata_attn_v5` (≥0.998) ; **diverge dès row12** vs dump de fin de préfill (à creuser ; pour qp≤8 les deux refs OK).

### lstsq `in_q*` (soir+3) — memmap Wq/Ws, script `host/lstsq_inq_star.py`

Préimage Strata : `inq* = lstsq([Wq; λ Ws], [q_ST; λ sink_ST])` (λ=80). Reconstruct `Wq@inq*↔q_ST≈0.95`, `Ws@inq*↔sink≈1.0`.

| qp | q↔ST | inq↔inq* | cur↔inq* | best span bank+cur→rms |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.888 | **0.55–0.61** | 0.36–0.40 | **≤0.58** |
| 1 | 0.657 | **0.36–0.40** | 0.24–0.26 | ≤0.42 |
| 8 | 0.687 | **0.42** | 0.23 | — |

FS `Wq@inq+clip≡q` digit-perfect. `inq*` **hors** span FS `{bank,cur,inq}` (mix α n’atteint pas 0.98).  
⇒ Même à pos0 « joli » (K/V/q~0.9), le **`in_q` Strata n’est pas dans le résiduel FS** après L0–4. Confirme le gap prelude multi-token / contenu, pas un bug Wq. Last-pos historique inq↔*≈0.31 était le même phénomène empiré.

Visit11 pos0 (DUMP_VISIT=11 MINCTX=1, HF+spec) : K **0.714** / V **0.357** / q **0.756** / sink **0.903** — déjà pire que L5p0 (surtout V). Le gap amont **s’aggrave** avant la loop.

**Suite** : (1) signal L0 Strata ou PTX SWA (dump L0 NO-GO probe) ; (2) lstsq in_q* L11 ; (3) ne pas lander sur q=0.89 L5 pos0.

Outils : `INK_DUMP_L5_KV_SERIES=1` ; `/tmp/strata_v5_minctx{N}/` ; `/tmp/strata_v11_minctx1/` ; `host/strata_dump_visit5_minctx.sh` ; `host/lstsq_inq_star.py`.

---

## Point d’étape (2026-12-06) — croisement audit externe *(historique ; V_pre biaisé)*

**Baseline FULL MoE** (best ≠2140) : @8 2140=**10.04** gap≈15.5 ; @32 **15.27** (best 63) ; @80 **18.06** gap≈**6.75** ; @135 **18.56** gap≈**8.27** (best **220**).

**Discipline (révisée soir)** : gap logit ne ferme **pas** HF pour la parité K/V ; juger corr tenseurs. Runs `@135` FULL toujours coûteux — préférer série n=32.  
`docs/magnitude-quality/` : **pas encore dans ce clone** (`origin/main` sans ce path) — à pull/sync dès dispo.

### Suspects pos=0 (audit) vs manifeste SQ-15 — **vérifiés**

| Suspect | Manifeste / config | Code défaut | Verdict |
| --- | --- | --- | --- |
| (a) sconv local `[C,4]` vs `[4,C]` | L0 `*.weight` **`[C,1,4]`≡[C,4]** tap3=curr ; L5 `static_w` **`[4,C]`** lag0=curr (HF) | `ink_sconv_step` tap3=curr ; `kv_sconv_dynamic` mode HF pour static | **Deux conventions** ; défaut hybrid (tap3 static) **sous-aligne** K/V pos0 vs Strata |
| (b) `rel_logits_proj.proj` | **`[16,1024]`** = `[d_rel, extent]` | `rel[d*1024+dist]` (sans `INK_REL_TRANSPOSE`) | **OK pour SQ-15** ; TRANSPOSE = orientation GGUF |
| (c) `route_scale` | `text_config.route_scale` = **8.0** | `ink_router_topk_sigmoid_ex(..., 8.0f)` | **OK** (match meta) |

→ Ces 3 ne cassent **pas** pos=0 sur ce pack. Rester sur : **denom 4032**, clamp ±50, IDs prompt, MoE SF4 / résiduel L0–4 en **spec pure**.

### Harnais (étape 1) — en cours

- `rank_map` : parse **une fois / pack** (`ensure_rank_ents`).
- `getenv` hors boucles chaudes (sconv / GQA-rel / SF4 nibble / clamp) + **sconv/GQA/MoE flags once/process**.
- `ink_trunk_find` : cache hash 2048 + **warm eager** de tous les `"name"` au 1er pack.
- Host `Makefile` : `-O3 -march=native` **`-fopenmp`**.
- **SF4 fused** `ink_sf4_expert_situ` : dequant×dot sans matérialiser gu/dn (~30 Mo) ni swap malloc (layout up\|\|gate).
- **S\*_K fused** `ink_sk_expert_situ` : `ink_sk_dot` flat (superblocs partiels OK pour `dn` rows 1152∤256) + `sq_xd` sur mid. gu/dn FP32 **lazy** (jamais alloués sur chemin fused).
- OpenMP : dequant + fused mid/down (`OMP_NUM_THREADS=8`).
- **SIMD host** (`ink_dot_f32` AVX512/FMA) sur dots fused + `ink_expert_situ` + `f32_gemv` ; Q8/BF16 gemv AVX2 ; table E2M1 SF4.
- Smoke FULL OLD : @1 ≈**0.30 s** ; @8 2140≈**10.040** **2.2 s** ; @32 2140=**15.270** best=63 **10.3 s** (était 10–15 **min**) → **×60–90** vs banc lent.
- **Interdit** : 2ᵉ `strata-inkling` / `--dump-ref --native` host tant que Docker Strata tourne (OOM 2026-12-06, pic 15.9 Go).
- Critère @135 FULL &lt; ~3–5 min : **probable** (proj. ~40–90 s). Harnais étape 1 **largement OK** pour enchaîner L0→L5p0.

### L5 **pos=0** vs Strata `V[0]`/`K[0]` (FULL MoE, tok0 threejs)

Raccourci audit : mono-token (KV len=1, sconv state nul). Dumps `/tmp/fs1_*` · `INK_DUMP_ATTN_TENSORS=0`.

| config | K↔ST0 | V_pre↔ST0 | V↔ST0 | note |
| --- | ---: | ---: | ---: | --- |
| FULL (4032+clamp) | 0.467 | **0.693** | 0.527 | ≫ last-pos V_pre~0.28 |
| SKIP_MOE | 0.459 | **0.701** | 0.506 | MoE L0–4 **pas** la cause pos0 |
| spec pure 2688+noclamp | 0.477 | 0.694 | 0.554 | tenseurs ≈FULL ; logits n=1 cassés |
| SKIP_KV_SCONV_LOCAL | 0.503 | 0.560 | 0.373 | pire |
| SKIP_ATTN_SCONV | 0.384 | 0.241 | 0.226 | pire |

→ **Bug mono-token réel** (V_pre plafonne ~0.70, pas >0.98) **et** dérive inter-token (0.70→0.28).  
MoE / denom / clamp / skip-sconv local **ne** ferment **pas** le gap pos0.  
`Wv@inv≡v_pre` digit-perfect ; écart = **contenu `cur`/in_*** après L0–L4 attn (+mlp_sconv), pas packing.

Embed tok `200002` → `embed_norm` ↔ L0 `cur` / `attn_norm` ↔ `inq` : **digit-perfect**.  
Skip attn L0..L4 unitaire : **aucun** ne remonte V_pre vers 0.98 (sa0 pire 0.37 ; sa4≈full).  
⇒ Bug dans le **chemin attn local commun** (scores/GQA/rel/sink/O/sconv/gate) vs Strata — pas l’embed, pas le MoE pos0.

### Dyn kv_sconv L5 pos0 — **cause K** (2026-12-06)

`k_pre = Wk@in_k` : per-head ↔ Strata **0.70–0.95**.  
Après **dyn sconv mode old** (tap-major) : têtes **2/3/7** → corr **négative** (K total 0.47).

| mode | K↔ST0 | V↔ST0 | @8 2140 |
| --- | ---: | ---: | ---: |
| old (legacy) | 0.467 | 0.527 | 10.04 |
| **hybrid** (ggml static + dyn **head-major**) | **0.753** | **0.670** | **10.20** |
| HF (static lag0=curr + head-major) | **0.936** | **0.889** | **6.45** NO-GO |
| lag0 | 0.920 | 0.767 | 1.46 NO-GO |

Ref quartz (`gfx906-quartz/docs/inkling2.md`) : static `[4,C]` oldest-first ; dyn taps per head ; `/sqrt(9)` avec dyn.  
**Défaut libink** passé à **hybrid** (`INK_DYN_SCONV_OLD=1` pour legacy). HF reste meilleur vs Strata K/V mais false-friend ranking.  
V_pre pos0 reste **0.693** (amont `cur`) — sconv dyn ne le change pas (HF/hybrid/old : même V_pre ; seul V/K post-sconv bougent).  
Ranking défaut hybrid : @8 **10.20** ; @32 **14.77** (base old 15.27) ; @80 **en cours** (threejs `--n=80` ; env-HYBRID déjà **19.80** gap pire que base 18.06).

#### Bissect amont V_pre pos0 (n=1 FULL, hybrid défaut, ↔ Strata V0/K0)

| config | V_pre | V | K | note |
| --- | ---: | ---: | ---: | --- |
| base | **0.693** | 0.670 | 0.753 | |
| `SKIP_LAYERS=0..4` | 0.219 | 0.257 | 0.417 | identité embed → L5 **casse** |
| `SKIP_MLP_SCONV` | 0.482 | 0.477 | 0.539 | mlp_sconv **nécessaire** |
| `SKIP_MOE` / sm0–4 | ≈0.70 | ≈0.66 | ≈0.75 | MoE L0–4 **hors cause** pos0 |
| `SKIP_ATTN_LAYER=0` / `SKIP_LAYER=0` | **0.365** / 0.397 | ~0.40 | ~0.42 | **L0 attn = porteur** du 0.69 |
| sa1 / sa2 / sa3 / sa4 | 0.53 / 0.56 / 0.65 / 0.69 | — | — | L1–3 aident ; L4 ≈ neutre |
| `SKIP_LAYER=4` | 0.692 | **0.710** | **0.772** | léger + V/K — **pas land** sans @8 |
| `CTRL_MLP` / `NO_ATTN_CLAMP` | 0.693 | ≈0.67 | ≈0.75 | no-op pos0 |

→ Plafond 0.69 = trajectoire **attn L0–3** (+ mlp_sconv) vs Strata, pas MoE/denom/clamp/dyn. L0≡flint digit-perfect ⇒ écart **algo/hyp** partagé FS/flint ≠ Strata. Suite : diff L0 vs quartz/HF (scores/GQA/rel/gate/O) ou signal Strata caché.

#### Bissect L5p0 (2026-12-06 suite) — dumps + PTX Strata 0.1.73

IDs : `prompt_n1` / `prompt_n135` tok0 = **200002** (threejs).  
Dumps FULL n=1 `INK_DUMP_LOCAL` → `/tmp/fs_attn_L0{0..5}_p0_*` ; baseline **V_pre↔ST0 = 0.6933**, V=0.670, K=0.753 (hybrid défaut).  
Sink L5p0 FS ↔ Strata sink last-pos : corr **0.95** (Ws@in_q partiellement aligné) alors que V_pre plafonne — écart surtout **in_v / cur** amont.

| toggle | V_pre | V | K | note |
| --- | ---: | ---: | ---: | --- |
| base | **0.693** | 0.670 | 0.753 | |
| `INK_ATTN_SCALE=inv_d` | 0.535 | 0.505 | 0.376 | **pire** |
| `INK_SCONV_MODE=1` | **0.701** | 0.688 | 0.782 | +ε — **pas land** |
| `SCONV_MODE=1`+`AQ3_PERM=201` | **0.704** | 0.707 | 0.786 | meilleur ε — **pas land** |
| `L0_KEEP_RES` / `BLOCK_KEEP_RES` | 0.409 | 0.436 | 0.487 | **pire** @pos0 V_pre |
| `SINK_SCALE=0/0.5/2` | 0.14 / 0.68 / 0.52 | — | — | sink scale≠1 casse |
| AQ3 toutes perms | 0.693–0.696 | — | — | no-op utile |

**PTX Strata `k_ink_flash_gqa` / `k_ink_post_qkv_fused` (engine 0.1.73)** : score **`1/√128`** (`0x3DB504F3`), sconv **`1/√5`**, clip **22.627**, rms eps **1e-6**, `attn_res` score **`rsqrt(H)`** — **aligné FS/flint**. Écarte définitivement HF `1/d` et un bug d’échelle GQA/sconv « évident ».

Levier host ajouté : `INK_ATTN_SCALE=inv_sqrt|inv_d|<float>` (ablation only).

#### HF `modeling_inkling` vs SQ-15 (2026-12-06) — **écart doc, pas levier pack**

Transformers HF : `q_norm`/`k_norm` per-head + `scaling = 1/head_dim` (commentaire « RMS ⇒ 1/d »).  
Pack SQ-15 : **`q_l2_clip.scale` / `rel_l2_clip`** seulement — **zéro** tenseur `q_norm`/`k_norm` ; `swa_head_dim=128` = full ; Strata binaire expose `l2_clip_f32` + sink.  
FS/flint : L2-clip + `1/√d` — aligné pack **et** PTX Strata. **Ne pas** basculer sur HF `1/d`.

Toggles L0/mix @n=1 (tous ≤ base sauf bruit) :

| toggle | V_pre | note |
| --- | ---: | --- |
| `SKIP_SINK` | 0.14 | sink **critique** même @1 tok |
| `SCONV_REVERSE` | 0.19 | |
| `GQA_INTERLEAVED` | ≈0 | |
| `SKIP_ATTN_SCONV_L0` | 0.58 | |
| `SKIP_REL` / `SINK_SUB` / `SKIP_KV_SCONV_L0` | ≈0.69 | no-op utiles @1 |
| `MIX_RAW_AQ` / `MIX_RAW` | 0.60 / 0.55 | pire |
| `AQ3_SHARE` | 0.696 | +ε V→0.69 — pas land |
| `ATTN_Q_NO_OFFSET` / `V_FROM_X` / denom 2688 | ≈0.69 | |

### Verdict sur la piste dyn-sconv L17 (clôturée)

| mode FULL | @8 2140/gap | @32 | @80 | @135 |
| --- | --- | --- | --- | --- |
| base | 10.04 / 15.46 | 15.27 / 13.32 | 18.06 / **6.75** | 18.56 / **8.27** |
| `DYN_SCONV_HF` | **6.45 / 20.5** | 14.79 / 14.2 | 19.64 / **9.09** | 19.91 / **9.16** |
| `DYN_SCONV_HYBRID` | 10.20 / 14.6 | 14.77 / 14.0 | 19.80 / **8.62** | @135 **tué** (piste close) |

→ HF et HYBRID : sous SKIP ↑ corr V L17 Vmids ; sous FULL **gap pire @80+** (220 remonte plus que 2140). **Ne pas lander. Stop chase L17/dyn-sconv pour le flip.**

Sous SKIP, collapse L17 V_pre→Vmids (0.24→0.09) est réel — mais **symptôme aval** d’un résiduel déjà faux.

### Accord avec l’audit externe (garder)

1. **Signal déjà cassé à L5p0** (avant loop/controllers/dyn-sconv) — nos mesures :
   - SKIP @135 last : q↔ST **0.594**, V_pre **0.319**, V **0.363**, y **0.201**
   - FULL @135 last : q **0.590**, V_pre **0.276** (MoE L0–4 **n’améliore pas** L5)
   - L5 `in_v ≈ rmsnorm(cur)` (aq weight≈1 sur cur) ; LS `inv*`↔FS ≈**0.09**
2. **Golden L0 multi-pos PASS = C ≡ flint Python** (mêmes hyp.) — **pas** C ≡ Strata. Confirmé.
3. **False-friends** via probe2140 @8/@32 : ~25 documentés ; stop piloter le debug par gap 220−2140.
4. **Hacks défaut production** à retirer du chemin « spec pure » avant parité :
   - SF4 `denom` **2688→4032** (`ink_forward.c` ~138) — masque, pas math pack
   - clamp attn ±50 (absent Strata/HF)
   - `controllers.mlp` off par défaut
5. **Banc trop lent** → ablations SKIP_MOE / court-n → contamination. `getenv` en boucles chaudes (`ink_sk.c` nibble, `ink_attn_extra`, `ink_attn` rel, clamp) + `ink_trunk_find` JSON à chaque tenseur + re-parse `rank_map` / déquant FP32 massif MoE : **priorité accélérer** avant nouvelle campagne corr.
6. Comparer SKIP_MOE FS ↔ Strata FULL MoE = illusions (SA0 / L0_KEEP_RES).

### Nuances / précisions (ne pas sur-interpréter l’audit)

- Dump Strata L0 via probe : **toujours NO-GO** (visits full-attn only). Bissect L0–L5 doit passer par **pos=0** sur dumps existants + FULL MoE FS, pas un dump L0 Strata.
- `strata_attn_v5/V.f32` = **135×1024** (toutes positions) ; `q.f32` = **1×3072** (last only). Raccourci audit « pos=0 » : **V/K row0** dispo ; q pos0 à re-dumper ou dériver autrement.
- Codecs / unembed / Wv / Wq digit-perfect vs pack : **conservés** — le bug n’est pas packing BF16.
- Objectif produit (top-1 2140 → Vite) et contrat 3 verdicts : **inchangés** ; `gateway-prove` **après** parité host.

### Clos empirique (ne pas relancer)

| Piste | Verdict |
| --- | --- |
| Dump Strata L0 probe | **NO-GO** |
| FS L0 vs flint | PASS self-consistency ≠ Strata |
| SA0 / L0_KEEP_RES / BLOCK_KEEP_RES / skips sconv L0 | false-friends |
| in_v / aq / mix_raw / vinorm | NO-GO / false-friends ; Wv digit-perfect |
| MoE skip/scale L17 / skip L3 | false-friends |
| `DYN_SCONV_HF` / `HYBRID` (FULL multi-n) | false-friends (gap @80+) |
| llama / lag0 dyn | ne réparent pas Vmids L17 |

### Plan réorienté (priorité)

1. **Harness ×20–50** (avant tout nouveau sweep corr) : pré-index manifest + rank_map ; getenv→config once ; SF4 swap sans malloc ; dequant ligne ; `-O3 -march=native` (± OpenMP host). Critère : @135 FULL **&lt; ~3–5 min**, bits &lt;1e-5 vs avant.
2. **Fermer L0→L5p0 FULL MoE**, corr&gt;0.98 vs Strata — **sans** toucher L17/probe2140 :
   - IDs prompt 1:1 vs Strata (`tok_export` / BOS).
   - Bissect **pos=0** (Strata `V[0]` / `K[0]` à v5 ; FS dump pos0 FULL) → mono-token vs inter-token.
   - Mode **spec pure** : denom hdr **2688**, `INK_NO_ATTN_CLAMP`, tenter `CTRL_MLP` — vs ref HF/Quartz/Python jusqu’à match Strata.
3. Puis seulement L6–L17 / coda / controllers / kv_sconv layout → flip 2140 + `INK_DUMP_TOP`.
4. Purge getenv false-friends + guest ; **ensuite** `gateway-prove`.

### Artefacts `/tmp` utiles pour L5 pos0

| Path | Contenu |
| --- | --- |
| `strata_attn_v5/{K,V}.f32` | 135×1024 — **row0 = pos0** |
| `fs135_full/` | L5/L17 FULL last-pos |
| `fs135_skip_moe/` | L5/L17 SKIP last-pos |
| `dyn_hf_multin.tsv` / `dyn_hybrid_multin.tsv` | ranking false-friends dyn |
| `moe_mid_sweep8.tsv` / `moe_l17_multin.tsv` | sweeps MoE clos |

Dump last-pos (legacy) : `INK_DUMP_ATTN_TENSORS=134 INK_DUMP_ATTN_ALL=1` (± `INK_SKIP_MOE`).  
**Besoin nouveau** : dump FS **pos=0** sous FULL MoE (et éventuellement série pos) pour corr vs `V[0]`.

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

## Ouvert (réorienté — voir Point d’étape soir)

1. ~~Harness~~ **OK** (~10 s @32 FULL).
2. **Signal Strata amont** (probe Docker) — skips L0–4 **épuisés** sans fermer V_pre pos1.
3. Visits **v11→v17→v41→v47** en spec pure + HF, juger tenseurs (pas gap 220−2140).
4. Puis flip **2140** / `INK_DUMP_TOP` ; purge getenv ; guest ; **`gateway-prove`**.
5. Ranking HF @8/@80 reste mauvais — **ne pas lander** sur logits ; **garder** HF pour bissect K/V.
