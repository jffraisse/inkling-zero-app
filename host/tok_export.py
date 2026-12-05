#!/usr/bin/env python3
"""Export Inkling tokenizer tables for freestanding decode + prompt token ids."""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOK_JSON = ROOT / "fixtures/tokenizer/tokenizer.json"
OUT_DIR = ROOT / "fixtures/tokenizer"
PROMPT_COMPACT = ROOT / "fixtures/tokenizer/PROMPT-threejs-compact.md"
PROMPT_MD = ROOT.parent / "opencode-replay/threejs-shmup/PROMPT-short-filet.md"
PROMPT_H = ROOT / "boot/prompt_threejs.h"
VOCAB_PAD = 201024


def load_user_text() -> str:
    # Prefer compact prompt so freestanding prefill can cover the whole ask.
    # Keep trailing newline — it is a real token and matches Strata chat framing.
    if PROMPT_COMPACT.is_file():
        return PROMPT_COMPACT.read_text(encoding="utf-8").lstrip("\ufeff")
    if PROMPT_MD.is_file():
        return PROMPT_MD.read_text(encoding="utf-8").lstrip("\ufeff")
    text = PROMPT_H.read_text(encoding="utf-8", errors="replace")
    idx = text.find("ink_prompt_threejs")
    chunk = text[idx:] if idx >= 0 else text
    parts = re.findall(r'"((?:\\.|[^"\\])*)"', chunk)
    return "".join(bytes(p, "utf-8").decode("unicode_escape") for p in parts)


def load_prompt() -> str:
    """Apply Inkling2 chat framing (special tokens) + open assistant text turn."""
    user = load_user_text()
    # Minimal chat_template render: thinking effort + user + model text header.
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0"
        "<|end_message|>"
        "<|message_user|><|content_text|>"
        f"{user}"
        "<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def main() -> int:
    from tokenizers import Tokenizer

    if not TOK_JSON.is_file():
        print(f"missing {TOK_JSON} — docker cp from strata", file=sys.stderr)
        return 1
    tok = Tokenizer.from_file(str(TOK_JSON))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    blobs: list[bytes] = []
    max_piece = 0
    for i in range(VOCAB_PAD):
        try:
            s = tok.decode([i], skip_special_tokens=False)
        except Exception:
            s = ""
        b = s.encode("utf-8")
        if len(b) > 65535:
            b = b[:65535]
        blobs.append(b)
        max_piece = max(max_piece, len(b))

    detok_path = OUT_DIR / "detok.bin"
    with detok_path.open("wb") as f:
        f.write(b"INKT")
        f.write(struct.pack("<II", 1, VOCAB_PAD))
        for b in blobs:
            f.write(struct.pack("<H", len(b)))
            f.write(b)
    print(f"wrote {detok_path} n={VOCAB_PAD} max_piece={max_piece} "
          f"size={detok_path.stat().st_size}")

    prompt = load_prompt()
    ids = tok.encode(prompt).ids
    ids_path = OUT_DIR / "prompt_threejs.ids"
    with ids_path.open("wb") as f:
        f.write(b"INKP")
        f.write(struct.pack("<II", 1, len(ids)))
        f.write(struct.pack("<" + "I" * len(ids), *ids))
    print(f"wrote {ids_path} n_ids={len(ids)} prompt_bytes={len(prompt.encode())}")
    print(f"roundtrip_prefix={tok.decode(ids)[:60]!r}")
    return 0


if __name__ == "__main__":
    vpy = ROOT / ".venv/bin/python"
    if vpy.is_file() and Path(sys.executable).resolve() != vpy.resolve():
        import os

        os.execv(str(vpy), [str(vpy), str(Path(__file__).resolve()), *sys.argv[1:]])
    raise SystemExit(main())
