# Next tracks — 2026-12-07 (post soft #32)

## Verdict (1 ligne)

**104 hyps fermées. Soft≠flip.** FS ≡ flint ≡ spec, mais **≠ Strata runtime sur L0–L4**. Probe L0 Strata = NO-GO. Plus de grille soft overnight. Trois pistes restantes (A → B → C).

Sources : `docs/diag/sweep-l5-prelude.txt`, `docs/diag/residual-l0-closed-hyps.txt`, `docs/diag/residual-l0-inq-oracle.txt`, `docs/diag/sq15-manifest-summary.json`.

---

## Ce que le sweep `fea8836` a tranché

### lstsq corrigé (`SCALED_CLIP+REL`)
| qp | RAW inq↔* | SCALED inq↔* | q←* | keepQ | span(11)↔mix* |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.548 | **0.827** | 1.000 | 18/24 | **0.918** |
| 1 | 0.362 | 0.550 | 1.000 | 20/24 | 0.764 |

→ L’ancien `inq↔*≈0.55` était un **artefact** (`Wq` brut sans `q_l2_clip.scale`). Le vrai plafond reweight = **~0.92** ; ~8 % de directions manquent dans les vecteurs FS `[embed, attn0..4, moe0..4]`.

### Décomp prélude @qp0 (signal fort)
```
embed=+0.212  attn0=+0.288  moe0=-0.486  attn1=+0.114  …
```
- **`moe0 = −0.49`** : contribution MoE L0 FS dans la **direction opposée** de `mix*` Strata.
- Explique pourquoi `SKIP_MOE` bat FULL à pos0 (`K/V 0.946/0.909` vs `0.933/0.887`) : retirer un MoE0 faux > le garder.

### Sweep K/V L5p0 (aucune ablation structurelle gagne)
| config | K0 | V0 | K1 | V1 |
| --- | ---: | ---: | ---: | ---: |
| base HF+spec | 0.933 | 0.887 | 0.849 | 0.716 |
| SKIP_MOE | **0.946** | **0.909** | 0.851 | 0.721 |
| SCONV_REVERSE / POST_SCONV_REVERSE | ↓↓ | ↓↓ | — | — |
| ATTN_SCALE=inv_d / REL_TRANSPOSE | ↓ | ↓ | — | — |
| SINK_SUB | =base | =base | =base | =base |

→ Orientation taps L0–4, scale attn, layout rel : **fermés**. Gap = **contenu** L0–4.

### Manifest SQ-15 (confirmé)
- `route_scale = 8.0` (= `expert_weights_scale`) — défaut `INK_MOE_ROUTE_SCALE` OK.
- `qk_l2_clip = 22.627…`, `rel_l2_clip = 8.0`, `situ` caps `4/25`.
- `attn_queries.{4,10,16,22}` = `[3,2304]` (full) ; locales = `[2304]`.

---

## Faits structurels (hyps 18–104) — ne pas retester

1. **GQA / sink / gate / sconv mode0 / score `1/√128`** : fermés (replay + PTX).
2. **L0 multi-pos FS ≡ flint** digit-perfect — pas de bug d’état local FS.
3. **Probe Strata L0 / SWA** : NO-GO définitif (`DUMP_VISIT` = full-attn only).
4. **Softs** (emb05, sink×0.15, gate scale, MODE1, SF4 skip/W/HILO, asconv mix…) = **compensation** ; meilleur = 2140 **#32@24.10** @135, best encore **220**. Ne pas lander, ne pas regriller.
5. **SF4 FS toxique vs Strata** (skip_sf4 remonte ranking) mais skip = false-friend multi-n ; LUT produit OK → bug ailleurs que la table e2m1×ue4m3.
6. **denom Strata = 2688** (pack hdr) ; 4032 = soft-spot rank local, pas la vérité Strata.

---

## Piste A — SASS / binaire Strata sur SWA L0 (priorité 1)

**Hypothèse** : le moteur Strata fait quelque chose de différent de flint sur le chemin SWA local (pré-traitement Q/K, ordering cache, padding, fusion sink/sconv) invisible depuis les dumps probe full-attn.

**Actions** (machine Linux, binaire `strata-inkling` / image Docker) :

```bash
# Extraire le binaire depuis le container si besoin
docker cp strata:/usr/local/bin/strata-inkling /tmp/strata-inkling 2>/dev/null || true

# Lister kernels SWA / local / sconv / sink
cuobjdump -symbols /tmp/strata-inkling 2>/dev/null | rg -i 'swa|local|sconv|sink|moe_reduce'
# ou
nm -C /tmp/strata-inkling 2>/dev/null | rg -i 'swa|local|sconv|sink'

# Dump SASS des kernels SWA (même si --ptx est vide)
cuobjdump --dump-sass /tmp/strata-inkling 2>/dev/null \
  | rg -n 'k_ink_flash_swa|sconv4|sink_sconv|moe_reduce8' -A2 -B2 \
  > docs/diag/strata-swa-sass-hits.txt
```

**Quoi chercher dans le SASS** :
- Constantes immédiates ≠ `1/√128` (`0x3EE4F92E` = `1/√5` déjà vu pour sconv static ; `1/3` pour dyn).
- Offsets / masks de fenêtre SWA (1024) ou padding de heads.
- Ordre d’application sink vs rel vs scale (fusion `k_ink_f32_sink_sconv_fused` = gemv batché, déjà fermé @1 tok — vérifier multi-tok).
- Différence de chemin `local` vs `full` au-delà de la fenêtre.

**Livrable** : `docs/diag/strata-swa-sass-hits.txt` + 5–10 lignes de conclusions (échelle / offset / ordre).  
**Si rien de nouveau** → passer à B sans perdre une nuit.

---

## Piste B — Oracle `moe0*` / isolation prélude sans dump L0 (priorité 2)

**Hypothèse** : `moe0` FS pointe dans la mauvaise direction (`coef ≈ −0.49`). Si on isole l’effet MoE L0 (et éventuellement L1–4) sur le dump L5 Strata, on obtient un oracle sans probe L0.

**Idée** : `cur_L1 = attn0` sous wipe L0 (pas d’add embed).  
`attn0` FS ≡ flint digit-perfect. Donc :
- `cur_L1_FS = attn0_FS`
- Si Strata a un `cur_L1*` différent, l’écart = `moe0*` (et tout ce qui suit jusqu’à L5).

**Actions** :

1. **Différence de dumps L5 sous ablations prélude** (déjà partiellement fait — formaliser) :

```bash
# A) base HF+spec n=1 → dump L5
# B) SKIP_MOE_LAYER=0 (ou SKIP_MOE_PRELUDE) → dump L5
# C) SKIP_ATTN_LAYER=0 → dump L5
# Comparer Δ(q,K,V,sink) B−A vs C−A vs Strata minctx1
INK_DYN_SCONV_HF=1 INK_MOE_SF4_DENOM=2688 INK_NO_ATTN_CLAMP=1 \
  INK_DUMP_ATTN_TENSORS=0 INK_DUMP_ATTN_ALL=1 \
  ./build/ablate_host --n=1 --ids=fixtures/refs/prompt_n1.ids
# puis mêmes dumps avec INK_SKIP_MOE_LAYER=0 / INK_SKIP_ATTN_LAYER=0
```

2. **Override inverse** (si hooks `INK_OVERRIDE_*` disponibles) :
   - Forcer `cur` post-L0 = `attn0` FS (wipe sans MoE0) et mesurer L5↔Strata.
   - Ou injecter un `moe0*` reconstruit : `moe0* ≈ α · (−moe0_FS)` (signe opposé) et scanner `α∈{0.25,0.5,1.0}`.

3. **Reporter** dans `docs/diag/moe0-oracle.txt` :
   - corr L5 (q/K/V/y) base vs skip_moe0 vs skip_attn0 vs (si fait) override signe-opposé ;
   - normes `‖moe0‖` pos0/pos1 (déjà dans `prelude-norms-pos01.txt`) ;
   - conclusion : bug MoE body L0 (SF4/S*_K runtime) vs bug attn L0 content vs les deux.

**Ne pas** relancer `L0_KEEP_RES` / `BLOCK_KEEP_RES` / embα comme « fix » — déjà false-friends ranking (hyps 49–53).

---

## Piste C — Soft minimal + ship demo (fallback produit)

**Si A et B sont bloqués** (pas de signal SASS utile, oracle MoE0 non discriminant) :

Le livrable produit = « guest qui raisonne et émet un artefact Three.js crédible », **pas** top-1 bit-identique Strata.

**Recette soft minimale** (déjà mesurée, **ne pas lander dans le défaut freestanding** — garder en env host / profil demo) :

```bash
# Host demo / gateway (après rebuild)
INK_DYN_SCONV_HF=1 \
INK_MOE_SF4_DENOM=2688 \
INK_NO_ATTN_CLAMP=1 \
INK_SINK_SCALE_LAYER=0,0.15 \
INK_L0_EMBED_MIX=0.5 \
INK_GATE_LOGIT_SCALE=0.94 \
  ./build/ablate_host --n=135 --ids=fixtures/refs/prompt_n135.ids
# Attendu : 2140 ≈ #32 @24.10 ; best=220 — génération utilisable, pas flip.
```

Puis :
```bash
# Smoke gateway (hôte) une fois le soft figé en profil
make gateway-play   # ou SKIP_GUEST=1 pour jambe Vite seule
```

Documenter le profil dans `docs/PROFIL-inkling-zero.md` (section « soft demo ») **sans** changer les défauts `libink` freestanding.

---

## Interdits (rappels)

- Pas de nouvelle grille soft overnight (emb / sink / gate / MODE1 / SF4 W…).
- Pas lander SA0 / `L0_KEEP_RES` / `BLOCK_KEEP_RES` / `SCONV_MODE=1` / `SKIP_MOE` / `ATTN_SCONV_MIX`.
- Pas 2ᵉ `strata-inkling` host tant que Docker tourne ; pack en `memmap`/`fromfile` only.
- Comparaisons multi-pos Strata : rester sur `qp < 12` vs `minctx` **ou** utiliser `strata_attn_v5` (prompt 135 aligné) — divergence row12 = payload ≠ ids si templates divergent.
- Critère de succès tenseur = **mean q sur qp0..14**, pas q0 seul.

---

## Definition of done

| Critère | Seuil |
| --- | --- |
| Flip host | top-1 = **2140** (`import`) @n∈{1,8,32,135} FULL MoE |
| Parité L5p0 | mean q(qp0..14) ≥ **0.95** ; K/V ≥ **0.95** @pos0 |
| Guest | mêmes logits que host freestanding (pas de `getenv` manquant) |
| Demo (piste C) | artefact Three.js crédible via gateway ; soft documenté, défauts libink inchangés |

---

## Fichiers à produire / mettre à jour

1. `docs/diag/strata-swa-sass-hits.txt` (piste A)
2. `docs/diag/moe0-oracle.txt` (piste B)
3. Mise à jour courte de `docs/HANDOFF-2026-12-06.md` + tête `FORWARD-PARITY.md` avec le résultat A/B
4. Si C : section soft demo dans `docs/PROFIL-inkling-zero.md`
