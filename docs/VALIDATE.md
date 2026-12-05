# Contrat de validation

Ce dépôt est un **banc de validation** `libink` (natif ↔ guest), pas un générateur d’applications.

## Trois verdicts

| Verdict | Signifie | Commande |
| --- | --- | --- |
| `decode_ok` | Forward termine (48 visites + MoE) | `make validate` |
| `match_ref` | top-1 host == `strata_top1` | idem, si renseigné dans `fixtures/refs/expected.json` |
| `artifact_runs` | Sortie **guest** exécutable, **sans** cube | `make gateway-prove` |

Un canvas qui tourne avec un cube de remplacement = **échec** `artifact_runs`, même si Vite est vert.

## Refs

`fixtures/refs/` — prompts courts (`n1` / `n8` / `n32`) dérivés du prompt Three.js.

`n135` : `strata_top1=2140` déjà renseigné (`host/strata_top1.py` — chat user-only + `reasoning_effort=none`).  
Préfixes courts : laisser `null` jusqu’à un dump moteur par IDs. Tant que `null`, `match_ref=PENDING` (pas un faux PASS).

## `INK_STRICT`

Sur l’hôte uniquement : la première visite MoE manquante **aborde** avec `layer` / `pass` / `visit`.  
`ok` final exige `moe_layers_run == 48` (les `INK_SKIP_MOE` comptent comme stand-in).  
Sans `INK_STRICT`, le comportement soft historique (`moe_layers_run > 0`) reste.

## Dyn-sconv (plan classique)

```bash
make ablate-modes              # SKIP_MOE @1/@8 — corr / gap
FULL_MOE=1 make ablate-modes   # lent ; critère de land hf/lag0
```

Ne pas merger `INK_DYN_SCONV_HF` sans multi-n **full MoE** (voir `FORWARD-PARITY.md`).

## Pack SQ-15

Non versionné (`nvdimm/`). `make validate` échoue explicitement s’il manque (`exit 3`).  
Fixture légère : `make fixture` via `INKLING_SPIKE` ou sibling `inkling-abi-spike` / fixtures locales.
