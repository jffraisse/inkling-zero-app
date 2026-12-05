#!/usr/bin/env python3
"""Minimal S6_K encode/decode (codecs.py-compatible) without numpy."""
from __future__ import annotations

import math
import struct
from typing import List, Sequence, Tuple

QK = 256
SUB = 64
SB = 198  # 6 hdr + 192 payload


def _f32_to_f16_bits(x: float) -> int:
    """Round-to-nearest even FP16 bits (IEEE)."""
    b = struct.pack("<f", float(x))
    f = struct.unpack("<I", b)[0]
    sign = (f >> 16) & 0x8000
    exp = (f >> 23) & 0xFF
    mant = f & 0x7FFFFF
    if exp == 255:
        return sign | 0x7C00 | (0x200 if mant else 0)
    if exp > 142:  # overflow
        return sign | 0x7C00
    if exp < 113:
        if exp < 103:
            return sign
        mant |= 0x800000
        shift = 126 - exp
        mant >>= shift
        if (mant & 0x1000) and ((mant & 0x2FFF) != 0x1000):
            mant += 0x1000
        return sign | (mant >> 13)
    new_exp = exp - 112
    if mant & 0x1000 and ((mant & 0x2FFF) != 0x1000):
        mant += 0x1000
        if mant & 0x800000:
            mant = 0
            new_exp += 1
            if new_exp >= 31:
                return sign | 0x7C00
    return sign | (new_exp << 10) | (mant >> 13)


def _f16_bits_to_f32(h: int) -> float:
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            bits = sign
        else:
            e = 127 - 14
            m = mant
            while (m & 0x400) == 0:
                m <<= 1
                e -= 1
            m &= 0x3FF
            bits = sign | (e << 23) | (m << 13)
    elif exp == 31:
        bits = sign | 0x7F800000 | (mant << 13)
    else:
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def encode_s6_blocks(weights: Sequence[float]) -> bytes:
    assert len(weights) % QK == 0
    half = 31.5
    out = bytearray()
    for s in range(len(weights) // QK):
        wb = weights[s * QK : (s + 1) * QK]
        amax_sub = []
        for g in range(4):
            grp = wb[g * SUB : (g + 1) * SUB]
            amax_sub.append(max(abs(v) for v in grp) if grp else 0.0)
        amax_sb = max(amax_sub) if amax_sub else 0.0
        D = amax_sb / half if amax_sb > 0 else 0.0
        Dbits = _f32_to_f16_bits(D)
        D_eff = _f16_bits_to_f32(Dbits)
        u = []
        for a in amax_sub:
            if amax_sb > 0:
                uu = int(round(a / amax_sb * 255.0))
                uu = max(0, min(255, uu))
                if a > 0 and uu == 0:
                    uu = 1
            else:
                uu = 0
            u.append(uu)
        eff = [D_eff * (uu / 255.0) for uu in u]
        q = []
        for g in range(4):
            e = eff[g]
            inv = (1.0 / e) if e > 0 else 0.0
            for j in range(SUB):
                v = wb[g * SUB + j]
                qq = int(math.floor(v * inv + half + 0.5))
                qq = max(0, min(63, qq))
                q.append(qq)
        out += struct.pack("<H", Dbits)
        out += bytes(u)
        # lo nibbles 128 B
        for i in range(128):
            lo0 = q[2 * i] & 0x0F
            lo1 = q[2 * i + 1] & 0x0F
            out.append(lo0 | (lo1 << 4))
        # hi 2-bit 64 B
        for i in range(64):
            h = 0
            for j in range(4):
                h |= ((q[4 * i + j] >> 4) & 0x03) << (2 * j)
            out.append(h)
    return bytes(out)


def decode_s6_blocks(raw: bytes) -> List[float]:
    assert len(raw) % SB == 0
    half = 31.5
    out: List[float] = []
    for s in range(len(raw) // SB):
        blk = raw[s * SB : (s + 1) * SB]
        Dbits = struct.unpack_from("<H", blk, 0)[0]
        D = _f16_bits_to_f32(Dbits)
        u = list(blk[2:6])
        eff = [D * (uu / 255.0) for uu in u]
        p_lo = blk[6:134]
        p_hi = blk[134:198]
        q = [0] * QK
        for i in range(128):
            v = p_lo[i]
            q[2 * i] = v & 0x0F
            q[2 * i + 1] = (v >> 4) & 0x0F
        for i in range(64):
            h = p_hi[i]
            for j in range(4):
                q[4 * i + j] |= ((h >> (2 * j)) & 0x03) << 4
        for g in range(4):
            for j in range(SUB):
                qf = float(q[g * SUB + j]) - half
                out.append(qf * eff[g])
    return out


def softcap(x: float, cap: float = 30.0) -> float:
    if cap <= 0:
        return x
    z = x / cap
    z2 = z * z
    t = z * (27.0 + z2) / (27.0 + 9.0 * z2)
    t = max(-1.0, min(1.0, t))
    return cap * t


if __name__ == "__main__":
    import random
    import sys

    rng = random.Random(0)
    w = [rng.uniform(-0.2, 0.2) for _ in range(QK * 4)]
    raw = encode_s6_blocks(w)
    dec = decode_s6_blocks(raw)
    assert len(raw) == SB * 4
    max_err = max(abs(a - b) for a, b in zip(dec, decode_s6_blocks(raw)))
    # self consistency
    assert max(abs(a - b) for a, b in zip(dec, decode_s6_blocks(encode_s6_blocks(dec)))) < 1e-5
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/s6_fixture.bin"
    open(out, "wb").write(raw)
    open(out + ".f32", "wb").write(struct.pack("<%df" % len(dec), *dec))
    print("wrote", out, "bytes", len(raw), "weights", len(dec))
