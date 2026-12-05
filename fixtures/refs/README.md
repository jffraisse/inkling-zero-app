# Refs de validation

Prompts dérivés de `fixtures/tokenizer/prompt_threejs.ids` (même framing chat).

| Fichier | n | Usage |
| --- | ---: | --- |
| `prompt_n1.ids` | 1 | smoke forward + INK_STRICT |
| `prompt_n8.ids` | 8 | multi-n rapide |
| `prompt_n32.ids` | 32 | mid (full MoE ~minutes) |
| `prompt_n135.ids` | 135 | prompt produit Three.js |
| `expected.json` | — | top-1 Strata / host / guest |

`n135` : `strata_top1=2140` via `:8080` chat user-only + `reasoning_effort=none` (`host/strata_top1.py`).  
Préfixes courts : mid-template — `strata_top1` TBD (dump moteur par IDs).  
Tenseurs intermédiaires (V in/out…) → `tensors/<id>/` (f32 raw).
