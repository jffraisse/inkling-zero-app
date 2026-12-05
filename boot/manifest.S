/* SQ-15 trunk manifest for freestanding pack decode (no host FS). */
.section .rodata
.global ink_manifest_json
.global ink_manifest_json_end
.align 16
ink_manifest_json:
  .incbin "fixtures/sq15_sections/manifest.json"
ink_manifest_json_end:
