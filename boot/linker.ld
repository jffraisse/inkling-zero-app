ENTRY(_start)

PHDRS {
  text PT_LOAD FLAGS(5);
  data PT_LOAD FLAGS(6);
}

SECTIONS {
  . = 0x00100000;
  _kernel_start = .;

  .text ALIGN(4096) : {
    KEEP(*(.multiboot))
    *(.text.boot)
    *(.text .text.*)
  } :text

  .rodata ALIGN(64) : {
    *(.rodata .rodata.*)
  } :text

  .data ALIGN(4096) : {
    *(.data .data.*)
  } :data

  .bss ALIGN(4096) : {
    _bss_start = .;
    *(.bss .bss.*)
    *(COMMON)
    . = ALIGN(4096);
    _bss_end = .;
  } :data

  _kernel_end = .;

  /DISCARD/ : {
    *(.comment)
    *(.eh_frame*)
    *(.note*)
  }
}
