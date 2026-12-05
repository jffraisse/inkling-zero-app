/* Multiboot1 -> Long Mode. Identity-map 0..20 GiB (2 MiB pages) for SQ-15 NVDIMM. */
.set MB_MAGIC, 0x1BADB002
.set MB_FLAGS, 0x00000003
.set MB_CHECKSUM, -(MB_MAGIC + MB_FLAGS)
.set N_GIB, 20

.section .multiboot, "a", @progbits
.align 4
.long MB_MAGIC
.long MB_FLAGS
.long MB_CHECKSUM

.section .bss
.align 4096
pml4:
  .skip 4096
pdpt:
  .skip 4096
/* N_GIB page directories */
pds:
  .skip 4096 * N_GIB
.align 16
stack0:
  /* forward/attn_res + situ mid + attn scores need ≫64KiB; keep 1MiB headroom */
  .skip 1048576
stack0_top:

.section .data
.align 16
gdt64:
  .quad 0
  .quad 0x00af9a000000ffff
  .quad 0x00cf92000000ffff
gdt64_ptr:
  .word gdt64_end - gdt64 - 1
  .long gdt64
gdt64_end:

.global g_mb_magic
.global g_mb_info
g_mb_magic:
  .long 0
g_mb_info:
  .long 0

.section .text.boot, "ax", @progbits
.code32
.global _start
.extern kernel_main

/* edi=PD, ebx:eax = phys64 start with flags already in eax low */
fill_pd:
  push %ecx
  mov $512, %ecx
1:
  mov %eax, (%edi)
  mov %ebx, 4(%edi)
  add $0x200000, %eax
  adc $0, %ebx
  add $8, %edi
  dec %ecx
  jnz 1b
  pop %ecx
  ret

_start:
  cli
  cld
  mov %eax, g_mb_magic
  mov %ebx, g_mb_info
  mov $stack0_top, %esp

  /* clear pml4+pdpt+pds */
  mov $pml4, %edi
  xor %eax, %eax
  mov $(4096 * (2 + N_GIB)) / 4, %ecx
  rep stosl

  mov $pdpt, %eax
  or $0x03, %eax
  mov %eax, pml4

  /* pdpt[i] -> &pds[i]; fill each PD for GiB i */
  xor %esi, %esi /* i */
gib_loop:
  cmp $N_GIB, %esi
  jae gib_done

  /* pd = pds + i*4096 */
  mov %esi, %eax
  shl $12, %eax
  add $pds, %eax
  mov %eax, %edi
  or $0x03, %eax
  mov %eax, pdpt(, %esi, 8)

  /* phys = i << 30 ; flags 0x83 */
  mov %esi, %ebx
  shr $2, %ebx /* high = i>>2 for GiB>=4 */
  mov %esi, %eax
  and $3, %eax
  shl $30, %eax
  or $0x83, %eax
  /* When i<4, ebx should be 0; when i=4..7 ebx=1, etc. */
  mov %esi, %ebx
  shr $2, %ebx

  call fill_pd
  inc %esi
  jmp gib_loop
gib_done:

  mov $pml4, %eax
  mov %eax, %cr3

  mov %cr4, %eax
  or $(1 << 5), %eax
  mov %eax, %cr4

  mov $0xC0000080, %ecx
  rdmsr
  or $(1 << 8), %eax
  wrmsr

  mov %cr0, %eax
  or $(1 << 31), %eax
  mov %eax, %cr0

  lgdt gdt64_ptr
  ljmp $0x08, $long_mode

.code64
.align 16
long_mode:
  mov $0x10, %ax
  mov %ax, %ds
  mov %ax, %es
  mov %ax, %ss
  mov %ax, %fs
  mov %ax, %gs
  mov $stack0_top, %rsp

  mov %cr0, %rax
  and $~0x4, %rax
  or $0x2, %rax
  mov %rax, %cr0
  mov %cr4, %rax
  or $(3 << 9), %rax
  mov %rax, %cr4

  xor %ebp, %ebp
  call kernel_main
hang:
  hlt
  jmp hang
