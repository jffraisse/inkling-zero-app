#!/usr/bin/env python3
"""Query Strata :8080 for top-1 on the compact Three.js prompt (n135)."""
from __future__ import annotations
import json, os, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY = Path(os.environ.get("STRATA_API_KEY_FILE", Path.home() / ".strata_api_key")).read_text().strip()
BASE = os.environ.get("STRATA_URL", "http://127.0.0.1:8080")

def main() -> int:
    user = (ROOT / "fixtures/tokenizer/PROMPT-threejs-compact.md").read_text(encoding="utf-8").lstrip("\ufeff")
    body = {
        "model": "inkling-2-mini-sq-15",
        "messages": [{"role": "user", "content": user}],
        "max_tokens": 1,
        "temperature": 0,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    content = d["choices"][0]["message"].get("content") or ""
    print(json.dumps({"prompt_tokens": d["usage"]["prompt_tokens"], "content": content[:80],
                      "expected_top1": 2140 if content.startswith("import") else None}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
