#!/usr/bin/env python3
"""Build nvdimm/inkling-fixture.bin = STRATA 4KiB hdr + INKZ01 blobs."""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Prefer env, then sibling checkout, then in-tree fixtures copy.
SPIKE = Path(
    os.environ.get(
        "INKLING_SPIKE",
        str(ROOT.parent / "inkling-abi-spike"),
    )
)
OUT = ROOT / "nvdimm" / "inkling-fixture.bin"


def blob_paths(spike: Path) -> list[tuple[str, Path]]:
    local = ROOT / "fixtures" / "sq15_sections"
    base = spike / "fixtures" / "sq15_sections"
    if not (base / "layer0").is_dir() and (local / "layer0").is_dir():
        base = local
        hdr = ROOT / "fixtures" / "sq15_hdr_4k.bin"
        if not hdr.is_file():
            hdr = spike / "fixtures" / "sq15_hdr_4k.bin"
    else:
        hdr = spike / "fixtures" / "sq15_hdr_4k.bin"
    return [
        ("hdr4k", hdr),
        ("attn_norm", base / "layer0/attn_norm.f32"),
        ("mlp_norm", base / "layer0/mlp_norm.f32"),
        ("gate_w", base / "layer0/gate_w.f32"),
        ("gate_b", base / "layer0/gate_b.f32"),
        ("wq", base / "layer0/wq_du.q8row"),
        ("wo", base / "layer0/wo_ud.q8row"),
        ("wk", base / "layer0/wk_dv.bf16"),
        ("wv", base / "layer0/wv_dv.bf16"),
    ] + [(f"sf4_e{i}", base / f"sf4_top8/e{i}.body") for i in range(8)]


def main() -> int:
    blobs = blob_paths(SPIKE)
    hdr_path = blobs[0][1]
    if not hdr_path.is_file():
        print(
            f"missing strata header at {hdr_path} "
            f"(set INKLING_SPIKE or vendor fixtures)",
            file=sys.stderr,
        )
        return 1
    hdr = hdr_path.read_bytes()
    if len(hdr) != 4096 or hdr[:6] != b"STRATA":
        print("bad strata header", file=sys.stderr)
        return 1

    for name, path in blobs:
        if not path.is_file():
            print(f"missing blob {name}: {path}", file=sys.stderr)
            return 1
    payloads = [(name.encode("ascii"), path.read_bytes()) for name, path in blobs]
    n = len(payloads)
    # magic8 + ver4 + n4 + total8 + n * (name32+off8+size8)
    toc_hdr = 24
    ent_size = 48
    toc_bytes = toc_hdr + n * ent_size
    data_off = 4096 + toc_bytes
    data_off = (data_off + 63) & ~63

    ents = []
    cursor = data_off
    blob_concat = bytearray()
    for name, data in payloads:
        nm = name[:32].ljust(32, b"\0")
        ents.append((nm, cursor, len(data)))
        blob_concat += data
        cursor += len(data)
        pad = (64 - (cursor % 64)) % 64
        blob_concat += b"\0" * pad
        cursor += pad

    total = data_off + len(blob_concat)
    toc = bytearray()
    toc += b"INKZ01\0\0"
    toc += struct.pack("<IIQ", 1, n, total)
    for nm, off, sz in ents:
        toc += nm + struct.pack("<QQ", off, sz)
    assert len(toc) == toc_bytes

    image = bytearray()
    image += hdr
    image += toc
    while len(image) < data_off:
        image += b"\0"
    image += blob_concat
    assert len(image) == total

    # QEMU NVDIMM mem-path size must fit backend; pad to 2 MiB.
    align = 2 * 1024 * 1024
    pad = (align - (len(image) % align)) % align
    if pad:
        image += b"\0" * pad

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(image)
    print(f"wrote {OUT} size={len(image)} (payload total={total})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
