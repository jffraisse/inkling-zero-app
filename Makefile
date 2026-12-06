CC ?= gcc
NASM ?= nasm
ROOT := $(abspath .)
SPIKE := /home/jeff/Work/inkling-abi-spike

INCLUDES := -Iinclude -Iboot
# Host harness: -O3/native for ablate speed (guest stays -O2 freestanding).
HOST_CFLAGS := -O3 -march=native -fopenmp -Wall -Wextra -std=c11 -D_POSIX_C_SOURCE=200809L $(INCLUDES)
HOST_LIBS := -lm -fopenmp
GUEST_CFLAGS := -O2 -Wall -Wextra -std=c11 -ffreestanding -fno-stack-protector \
	-fno-pic -mno-red-zone -m64 -DINK_FREESTANDING -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 \
	-fno-builtin $(INCLUDES)
GUEST_ASFLAGS := -O2 -ffreestanding -fno-pic -m64

LIBINK_SRC := \
	libink/ink_abi.c \
	libink/ink_kv.c \
	libink/ink_attn.c \
	libink/ink_pack.c \
	libink/ink_sk.c \
	libink/ink_trunk.c \
	libink/ink_trunk_codec.c \
	libink/ink_math.c \
	libink/ink_arena.c \
	libink/ink_fixture.c \
	libink/ink_layer.c \
	libink/ink_decode.c \
	libink/ink_decode_pack.c \
	libink/ink_tok.c \
	libink/ink_attn_extra.c \
	libink/ink_forward.c \
	libink/ink_logits.c

HOST_LIB := $(LIBINK_SRC)
# Guest: same pack decode stack (freestanding malloc/strtol in ink_mem).
GUEST_LIB := \
	libink/ink_abi.c \
	libink/ink_kv.c \
	libink/ink_attn.c \
	libink/ink_pack.c \
	libink/ink_sk.c \
	libink/ink_trunk.c \
	libink/ink_trunk_codec.c \
	libink/ink_math.c \
	libink/ink_arena.c \
	libink/ink_fixture.c \
	libink/ink_layer.c \
	libink/ink_decode.c \
	libink/ink_decode_pack.c \
	libink/ink_tok.c \
	libink/ink_attn_extra.c \
	libink/ink_forward.c \
	libink/ink_logits.c \
	libink/ink_shmup.c \
	libink/ink_mem.c

.PHONY: all fixture layer-fs decode visits48 draft parity-s6 decode-pack decode-pack-tok tok-export elf qemu play gateway gateway-play gateway-prove test validate validate-full ablate ablate-modes clean p0

all: fixture layer-fs decode visits48 draft parity-s6 elf

p0: README.md TESTS.md PROOF.md host/run-qemu.sh
	@test -d vendor/llm.asm/02-baremetal-os
	@echo "P0 scaffold OK"

fixture: nvdimm/inkling-fixture.bin

nvdimm/inkling-fixture.bin: host/pack_fixture.py
	python3 host/pack_fixture.py

build/layer_fs: tests/layer_fs.c $(HOST_LIB) include/*.h
	mkdir -p build
	$(CC) $(HOST_CFLAGS) -o $@ tests/layer_fs.c $(HOST_LIB)

build/decode_host: tests/decode_host.c $(HOST_LIB) include/*.h
	mkdir -p build
	$(CC) $(HOST_CFLAGS) -o $@ tests/decode_host.c $(HOST_LIB)

layer-fs: fixture build/layer_fs
	./build/layer_fs

decode: fixture build/decode_host
	./build/decode_host

build/visits48: tests/visits48.c $(HOST_LIB) include/*.h
	mkdir -p build
	$(CC) $(HOST_CFLAGS) -o $@ tests/visits48.c $(HOST_LIB)

visits48: build/visits48
	./build/visits48

build/decode_pack_prompt: tests/decode_pack_prompt.c boot/prompt_threejs.h $(HOST_LIB) include/*.h
	mkdir -p build
	$(CC) $(HOST_CFLAGS) -Iboot -o $@ tests/decode_pack_prompt.c $(HOST_LIB)

# libink SQ-15 pack decode (hôte) — même ABI que guest, pas Strata/:8080
decode-pack: build/decode_pack_prompt
	./build/decode_pack_prompt --n=4 --out=build/pack-threejs-artifact.txt

tok-export: fixtures/tokenizer/tokenizer.json
	./.venv/bin/python host/tok_export.py

fixtures/tokenizer/detok.bin fixtures/tokenizer/prompt_threejs.ids: host/tok_export.py fixtures/tokenizer/tokenizer.json
	./.venv/bin/python host/tok_export.py

build/decode_pack_tok: tests/decode_pack_tok.c $(HOST_LIB) include/*.h
	mkdir -p build
	$(CC) $(HOST_CFLAGS) -o $@ tests/decode_pack_tok.c $(HOST_LIB)

decode-pack-tok: fixtures/tokenizer/detok.bin fixtures/tokenizer/prompt_threejs.ids build/decode_pack_tok
	./build/decode_pack_tok --n=8 --out=build/pack-threejs-artifact.txt

build/draft_host: tests/draft_host.c $(HOST_LIB) include/*.h
	mkdir -p build
	$(CC) $(HOST_CFLAGS) -o $@ tests/draft_host.c $(HOST_LIB)

draft: build/draft_host
	./build/draft_host

build/parity_s6: tests/parity_s6.c $(HOST_LIB) include/*.h host/s6_codec.py
	mkdir -p build
	$(CC) $(HOST_CFLAGS) -o $@ tests/parity_s6.c $(HOST_LIB) -lm

parity-s6: build/parity_s6
	./build/parity_s6

build/boot.o: boot/boot.S
	mkdir -p build
	$(CC) $(GUEST_ASFLAGS) -c -o $@ boot/boot.S

build/manifest.o: boot/manifest.S fixtures/sq15_sections/manifest.json
	mkdir -p build
	$(CC) $(GUEST_ASFLAGS) -c -o $@ boot/manifest.S

build/tokdata.o: boot/tokdata.S fixtures/tokenizer/detok.bin fixtures/tokenizer/prompt_threejs.ids
	mkdir -p build
	$(CC) $(GUEST_ASFLAGS) -c -o $@ boot/tokdata.S

build/console.o: boot/console.c boot/console.h
	$(CC) $(GUEST_CFLAGS) -c -o $@ boot/console.c

build/kernel.o: boot/kernel.c boot/console.h include/*.h
	$(CC) $(GUEST_CFLAGS) -c -o $@ boot/kernel.c

GUEST_OBJS := $(patsubst libink/%.c,build/guest_%.o,$(GUEST_LIB))

build/guest_%.o: libink/%.c include/*.h
	mkdir -p build
	$(CC) $(GUEST_CFLAGS) -c -o $@ $<

os/inkling-zero.elf64: build/boot.o build/manifest.o build/tokdata.o build/console.o build/kernel.o $(GUEST_OBJS) boot/linker.ld
	mkdir -p os
	ld -m elf_x86_64 -T boot/linker.ld -nostdlib -z max-page-size=0x1000 \
	  -o $@ build/boot.o build/manifest.o build/tokdata.o build/console.o build/kernel.o $(GUEST_OBJS)

# QEMU -kernel wants Multiboot ELF32 wrapper (same trick as llm.asm).
os/inkling-zero.elf: os/inkling-zero.elf64
	objcopy -O elf32-i386 $< $@
	@echo "ELF $$(stat -c%s $@) bytes (from elf64 $$(stat -c%s os/inkling-zero.elf64))"

elf: os/inkling-zero.elf

qemu: elf fixture
	./host/run-qemu.sh --smoke

# Jeu VGA freestanding + noVNC (http://127.0.0.1:6082/…)
play: elf fixture
	./host/run-qemu.sh --play

# Bifurcation inkling-zero : guest prompt Three.js + verify hôte WebGL
gateway: elf
	./host/gateway-threejs.sh

# Même chose + Vite canvas hôte (pas noVNC VGA)
gateway-play: elf
	./host/gateway-play.sh

# Preuve stricte : guest obligatoire, pas de cube / pas de fallback hôte
gateway-prove: elf
	GATEWAY_PROOF=1 ./host/gateway-play.sh

build/ablate_host: tests/ablate_host.c $(HOST_LIB) include/*.h
	mkdir -p build
	$(CC) $(HOST_CFLAGS) -o $@ tests/ablate_host.c $(HOST_LIB) $(HOST_LIBS)

ablate: build/ablate_host
	./build/ablate_host --n=8 --ids=fixtures/refs/prompt_n8.ids

# Dyn-sconv modes on refs (SKIP_MOE). FULL_MOE=1 for real multi-n.
ablate-modes: build/ablate_host
	./host/ablate-modes.sh

# Banc validation (Alex) : decode_ok + match_ref si strata_top1 rempli
validate: build/ablate_host
	./host/validate.sh

validate-full: build/ablate_host
	VALIDATE_MODE=full ./host/validate.sh

test: layer-fs decode
	@echo "host tests PASS (fixture synth — SQ-15: make validate)"

clean:
	rm -rf build os/inkling-zero.elf
