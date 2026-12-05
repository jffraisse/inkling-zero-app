/* Tokenizer detok table + pre-encoded Three.js prompt ids (host tok_export.py). */
.section .rodata
.global ink_detok_bin
.global ink_detok_bin_end
.global ink_prompt_ids_bin
.global ink_prompt_ids_bin_end
.align 16
ink_detok_bin:
  .incbin "fixtures/tokenizer/detok.bin"
ink_detok_bin_end:
.align 16
ink_prompt_ids_bin:
  .incbin "fixtures/tokenizer/prompt_threejs.ids"
ink_prompt_ids_bin_end:
