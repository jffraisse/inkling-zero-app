#!/usr/bin/env python3
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host.s6_codec import decode_s6_blocks  # noqa: E402


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: decode_s6_file.py in.s6 out.f32", file=sys.stderr)
        return 2
    raw = Path(sys.argv[1]).read_bytes()
    dec = decode_s6_blocks(raw)
    Path(sys.argv[2]).write_bytes(struct.pack("<%df" % len(dec), *dec))
    print(len(dec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
