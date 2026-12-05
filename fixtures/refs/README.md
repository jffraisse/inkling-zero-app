# Refs de validation

Prompts courts dérivés de `fixtures/tokenizer/prompt_threejs.ids` (même framing chat).

| Fichier | n | Usage |
| --- | ---: | --- |
| `prompt_n1.ids` | 1 | smoke forward + INK_STRICT |
| `prompt_n8.ids` | 8 | multi-n rapide |
| `prompt_n32.ids` | 32 | mid (full MoE ~minutes) |
| `expected.json` | — | top-1 Strata / host / guest (à remplir) |

Remplir `strata_top1` depuis un dump Strata sur le même préfixe.
Les tenseurs intermédiaires (V in/out…) iront sous `tensors/<id>/` (f32 raw).
